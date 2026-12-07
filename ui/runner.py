"""The adapter between the screens and backend/: the fields as backend queries, a run as a subprocess of
backend/main_react_extract.py, and its outputs as records the screens read.

The models run through OpenRouter or a local Ollama server (Settings.provider). The OpenRouter key lives in the session
and goes only into an OpenRouter run's subprocess environment; a printout is redacted before it is shown or kept.
"""

import ast
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import httpx

from .model import (
    LOW,
    Answer,
    Field,
    Method,
    PaperRef,
    PaperResult,
    Passage,
    Provider,
    Run,
    Settings,
    Usage,
)
from .store import (
    APP,
    Project,
    RunDir,
    Store,
    read_json,
    read_jsonl,
    write,
)

SCRIPTS: dict[Method, str] = {"react": "main_react_extract.py"}
CHAT, EMBED = "qwen/qwen3.5-9b", "qwen/qwen3-embedding-4b"
# Ollama: config/config.py's defaults, read from the same variables (config/ is not imported here)
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT = os.getenv("OLLAMA_EXECUTION_MODEL", "qwen2.5:7b-instruct-q8_0")
OLLAMA_EMBED = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:4b")
PAPERS_PARALLEL, CALLS_PARALLEL, MAX_PARALLEL = 3, 8, 64  # backend's defaults (CONCURRENCY, GLOBAL_MAX_WORKERS) and the top
SILENT = re.compile(  # a whole answer that says only that the paper is silent; "None of the models …" is a finding
    r"^\W*(not (reported|mentioned|specified|stated|provided|available|found|given|applicable|described|clear)"
    r"|none( (reported|stated|mentioned|found|specified|given|provided|described))?|n/?a|unknown|unclear"
    r"|no (answer|information|data|mention)( (reported|available|found|given|provided))?)\W*$", re.I)


def redact(text: str, key: str | None = None) -> str:
    text = text.replace(key, "[redacted]") if key else text
    return re.sub(r"sk-or-[A-Za-z0-9_\-]{8,}", "[redacted]", text)


# ---------- fields <-> backend queries ----------


def to_queries(fields: tuple[Field, ...] | list[Field]) -> list[dict]:
    """backend's QUERIES_PATH format: [{topic, possible_options}] ("None": an open question)."""
    return [{"topic": f.question, "possible_options": f.options} for f in fields]


# ---------- backend outputs -> records ----------


def _list(value) -> list:
    """A payload value as a list: the trace writes lists, or their repr when it was cut."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.startswith("["):
        with contextlib.suppress(ValueError, SyntaxError):
            out = ast.literal_eval(value)
            return out if isinstance(out, list) else []
    return []


def summarize_event(ev: dict) -> str:
    """One trace line, readable: step, query, sections/pages read, answer, confidence, chair issues, kept/dropped."""
    p = ev.get("payload") or {}
    parts = [f"**{ev.get('step') or ev.get('event')}** · `{ev.get('event')}`"]
    if p.get("round"):
        parts.append(f"round {p['round']}")
    if q := p.get("query") or p.get("search_term"):
        parts.append(f"query: _{str(q)[:160]}_")
    if res := _list(p.get("results")) or _list(p.get("evidence")):
        parts.append("read: " + "; ".join(f"{r.get('section', '?')} p{r.get('page', '?')}" for r in res[:6] if isinstance(r, dict)))
    if issues := p.get("issues"):
        parts.append(f"chair issues: {'; '.join(map(str, issues if isinstance(issues, list) else [issues]))[:300]}")
    if "kept" in p:
        parts.append("kept" if str(p["kept"]) in ("True", "true", "1") else "dropped")
    with contextlib.suppress(TypeError, ValueError):
        if p.get("confidence") not in (None, ""):
            parts.append(f"conf {float(p['confidence']):.2f}")
    result = p.get("result")
    if isinstance(result, str) and result.startswith("{"):
        with contextlib.suppress(ValueError, SyntaxError):
            result = ast.literal_eval(result)
    if a := p.get("answer") or (result.get("answer") if isinstance(result, dict) else ""):
        parts.append(f"answer: {str(a)[:240]}")
    return " — ".join(parts)


def topic_events(trace: list[dict], question: str) -> list[dict]:
    return [e for e in trace if e.get("topic") == question or question in _list((e.get("payload") or {}).get("group"))]


def pages_read(events: list[dict]) -> set[int]:
    pages = set()
    for e in events:
        p = e.get("payload") or {}
        for r in _list(p.get("results")) + _list(p.get("evidence")):
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                pages.add(int(r.get("page")))
    return pages


def issues_of(trace: list[dict]) -> list[str]:
    """The remarks of the validation meetings on a paper (each once)."""
    found = (i for e in trace for i in _list((e.get("payload") or {}).get("issues")))
    return list(dict.fromkeys(str(i) for i in found if str(i).strip()))


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def make_answer(field: Field, row: dict | None, confidence, trace: list[dict]) -> Answer:
    """One question's answer from backend's baseline_like row (question, answer, answer_concise, code, best_context)."""
    if not row:
        return Answer(field_id=field.id, status="error", error="The method left this question out (see the run log).")
    passages = []
    for b in row.get("best_context") or []:
        text = b.get("context") or b.get("text") or ""
        page = int(b["page"]) if str(b.get("page") or "").isdigit() else None
        passages.append(Passage(section=b.get("section") or "", page=page, score=_float(b.get("score")), text=text or "", node_id=b.get("node_id") or ""))  # fmt: skip
    events = topic_events(trace, field.question)
    read = pages_read(events) | {p.page for p in passages if p.page}
    full, concise = (row.get("answer") or "").strip(), (row.get("answer_concise") or "").strip()
    codes = tuple(c.strip() for c in str(row.get("code") or "").split(",") if c.strip())
    conf = _float(confidence)
    status = "not_reported" if (not concise and not full) or SILENT.match(concise or full) else "reported"
    flags = [*(["low_support"] if conf is not None and conf < LOW else []), *(["no_passages"] if not passages else [])]
    return Answer(field_id=field.id, status=status, answer=full, concise=concise or ("" if status == "reported" else "Not reported"),
                  codes=codes, passages=tuple(passages), context_pages=tuple(sorted(read)), confidence=conf,
                  steps=tuple(summarize_event(e) for e in events), flags=tuple(flags),
                  issues=tuple(issues_of(events)))  # fmt: skip


def outputs(folder: RunDir) -> Path | None:
    """The newest output/<time>_<tag>/ folder backend wrote for this run."""
    found = sorted(p for p in (folder.path / "output").glob("*") if p.is_dir())
    return found[-1] if found else None


# ---------- the shared parse cache ----------
# A PDF Docling has parsed is kept once, as <state>/parses/<sha256 of the PDF>.json, and linked into the next run that
# has the same PDF (any project, whatever its name), so Docling parses it only once.


@lru_cache(maxsize=256)
def _digest(path: str, inode: int, mtime_ns: int, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pdf_digest(pdf: Path) -> str:
    st = pdf.stat()
    return _digest(str(pdf.resolve()), st.st_ino, st.st_mtime_ns, st.st_size)


def cached_parse(pdf: Path, cache: Path) -> Path | None:
    """The kept parse of this very PDF, if there is one."""
    found = cache / f"{pdf_digest(pdf)}.json"
    return found if found.is_file() else None


def link_pdf(pdf: Path, to: Path) -> None:
    """The run's own handle on the PDF: a hard link (a PDF uploaded again under the same name is another file, so this run
    keeps the one it parsed), or a copy where links are not possible."""
    try:
        os.link(pdf, to)
    except OSError:
        shutil.copyfile(pdf, to)


def remember_parses(folder: RunDir) -> int:
    """Keep the parses Docling wrote in this run (real files in parsed/, next to their PDFs in input/): how many are new.
    A parse older than its PDF's last change is not kept: the file may have been replaced after Docling read it."""
    if len(folder.path.parents) < 4 or folder.path.parents[2].name != "projects":
        return 0
    cache, kept = folder.path.parents[3] / "parses", 0
    for p in folder.run.papers:
        parse, pdf = folder.path / "parsed" / f"{p.stem}.json", folder.path / "input" / f"{p.stem}.pdf"
        tmp = None
        try:
            if parse.is_symlink() or not parse.is_file() or not pdf.is_file() or pdf.stat().st_mtime_ns > parse.stat().st_mtime_ns:
                continue
            target = cache / f"{pdf_digest(pdf)}.json"
            if target.exists():
                continue
            raw = parse.read_bytes()  # read once: what is checked is what is kept
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("blocks"), list):
                continue
            cache.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(f".{uuid4().hex[:6]}.tmp")
            tmp.write_bytes(raw)
            os.link(tmp, target)  # write-once: a parse another run already links is never replaced
            kept += 1
        except (OSError, ValueError):  # incl. FileExistsError: another run kept it first
            pass
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return kept


def sync(folder: RunDir) -> int:
    """Turn every paper backend has finished (its <stem>_baseline_like.json is written last) into papers/<stem>.json.
    Returns how many papers are there now."""
    out, run = outputs(folder), folder.run
    if not run.source:
        remember_parses(folder)
    if not out or run.source:
        return len(folder.results())
    usage = read_json(out / "usage.json", {}) or {}
    for p in run.papers:
        rows_path = out / p.stem / f"{p.stem}_baseline_like.json"
        if (folder.path / "papers" / f"{p.stem}.json").exists() or not rows_path.exists():
            continue
        rows = {r.get("question", ""): r for r in read_json(rows_path, []) or [] if isinstance(r, dict)}
        result = read_json(out / p.stem / f"{p.stem}_result.json", {}) or {}
        extracted = result.get("extracted_data") if isinstance(result, dict) else None
        extracted = extracted if isinstance(extracted, dict) else {}
        trace = read_jsonl(out / p.stem / "_trace.jsonl")
        confidence = {q: v.get("confidence") for q, v in extracted.items() if isinstance(v, dict)}
        answers = tuple(make_answer(f, rows.get(f.question), confidence.get(f.question), trace) for f in run.fields)
        folder.save(PaperResult(stem=p.stem, answers=answers, notes={"issues": issues_of(trace)}))
    if usage and (results := folder.results()):
        first = sorted(results)[0]  # the run's usage, once (backend counts it for the whole run)
        u = Usage(llm_tokens=int(usage.get("total_llm_token_count") or 0), embedding_tokens=int(usage.get("total_embedding_token_count") or 0),
                  seconds=float(usage.get("duration_seconds") or 0))  # fmt: skip
        if results[first].usage != u:
            folder.save(results[first].model_copy(update={"usage": u}))
    return len(folder.results())


# ---------- running backend ----------


def commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=APP, capture_output=True, text=True, timeout=5)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def docling_ready() -> bool:
    import importlib.util

    return importlib.util.find_spec("docling") is not None


def ollama_url_error(base_url: str) -> str:
    """What is wrong with an Ollama URL ("" if nothing): it must be http(s), and without user:password@, since the
    URL is saved with the run and shown in the screens and the export."""
    base = (base_url or "").strip()
    if not re.match(r"https?://[^/\s]+", base, re.I):
        return "The Ollama URL must start with http:// or https:// (e.g. http://localhost:11434)."
    try:
        named = bool(httpx.URL(base).userinfo)
    except (httpx.InvalidURL, ValueError):
        return "The Ollama URL cannot be read (e.g. http://localhost:11434)."
    if named or "@" in re.split(r"[/?#]", base.split("://", 1)[1])[0]:
        return "The Ollama URL must not contain a user name or password (user:password@)."
    return ""


def ollama_status(base_url: str, timeout: float = 1.5, client: httpx.Client | None = None) -> tuple[bool, list[str], str]:  # fmt: skip
    """(reachable, the pulled models' names sorted, what went wrong): GET <base_url>/api/tags, the list of local
    models. It runs no model. Never raises."""
    base = (base_url or "").strip().rstrip("/")
    if why := ollama_url_error(base):
        return False, [], why
    try:
        r = client.get(f"{base}/api/tags", timeout=timeout) if client else httpx.get(f"{base}/api/tags", timeout=timeout)
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as e:
        return False, [], f"Ollama is not reachable at {base} ({type(e).__name__})."
    if r.status_code != 200:
        return False, [], f"Ollama at {base} answered HTTP {r.status_code}."
    try:
        found = r.json()["models"]
        if not isinstance(found, list):
            raise TypeError("models is not a list")
        names = {str(m.get("name") or m.get("model") or "").strip() for m in found if isinstance(m, dict)}
    except (ValueError, KeyError, TypeError):
        return False, [], f"{base} did not answer like an Ollama server (/api/tags)."
    return True, sorted(names - {""}), ""


def ollama_local(base_url: str) -> bool:
    """Whether an Ollama URL is this machine's: only then does no text leave it."""
    return (httpx.URL(base_url).host if "://" in base_url else "") in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def ollama_tag(model: str) -> str:
    """A model's name as /api/tags lists it: without a tag, Ollama means :latest."""
    name = model.strip()
    return name if ":" in name.rpartition("/")[2] else f"{name}:latest"


def ollama_has(model: str, pulled: list[str]) -> bool:
    return ollama_tag(model) in {ollama_tag(m) for m in pulled}


def environment(folder: RunDir, key: str) -> dict:
    """The subprocess's environment: the run's folders, its provider and models, and for OpenRouter the key (only
    here, never on disk). The provider is always set, so that an API or EMBEDDING_API of the shell cannot change it;
    an Ollama run gets no key."""
    run, p = folder.run, folder.path
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    env.update(QUERIES_PATH=str(p / "queries.json"), PARSE_PATH=str(p / "parsed"), INPUT_PATH=str(p / "input"),
               STORAGE_PATH=str(p / "storage"), OUTPUT_PATH=str(p / "output"), PYTHONUNBUFFERED="1")  # fmt: skip
    if run.settings.papers_parallel > 0:
        env["CONCURRENCY"] = str(run.settings.papers_parallel)
    if run.settings.calls_parallel > 0:
        env["GLOBAL_MAX_WORKERS"] = str(run.settings.calls_parallel)
    if run.settings.provider == "ollama":
        env.update(API="ollama", EMBEDDING_API="ollama", OLLAMA_BASE_URL=run.settings.ollama_url or OLLAMA_URL,
                   OLLAMA_EXECUTION_MODEL=run.settings.chat, OLLAMA_EMBEDDING_MODEL=run.settings.embed,
                   # also the OpenRouter names: the shell's must not reach what backend reports about the run
                   EXECUTION_MODEL=run.settings.chat, EMBEDDING_MODEL=run.settings.embed)  # fmt: skip
        return env
    env.update(API="openrouter", EMBEDDING_API="openrouter", EXECUTION_MODEL=run.settings.chat, EMBEDDING_MODEL=run.settings.embed)  # fmt: skip
    if key:
        env["OPENROUTER_API_KEY"] = key
    return env


class Runner:
    """The runs going on in this process: run id -> the backend subprocess. One at a time."""

    def __init__(self, store: Store):
        self.store, self.active, self.keys, self.ended = store, {}, {}, set()
        self._lock = threading.Lock()

    def prepare(self, project: Project, method: Method, stems: list[str], field_ids: list[str], chat: str, embed: str,
                provider: Provider = "openrouter", ollama_url: str = "", papers_parallel: int = 0,
                calls_parallel: int = 0) -> RunDir:  # fmt: skip
        if provider not in ("openrouter", "ollama"):
            raise ValueError(f"Unknown provider: {provider}")
        if not (0 <= papers_parallel <= MAX_PARALLEL and 0 <= calls_parallel <= MAX_PARALLEL):
            raise ValueError(f"Parallel papers and model calls: a whole number from 1 to {MAX_PARALLEL}")
        ollama_url = (ollama_url.strip().rstrip("/") or OLLAMA_URL) if provider == "ollama" else ""
        if ollama_url and (why := ollama_url_error(ollama_url)):
            raise ValueError(why)
        papers = [p for p in project.papers if p.stem in stems and p.state == "ready"]
        fields = tuple(f for f in project.fields if f.id in field_ids)
        if not papers or not fields:
            raise ValueError("Choose at least one paper that can be read and one field")
        rid = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:4]}"
        folder = self.store.run_dir(project.id, rid)
        for d in ("parsed", "input", "storage", "output"):
            (folder.path / d).mkdir(parents=True, exist_ok=True)
        write(folder.path / "queries.json", json.dumps(to_queries(fields), ensure_ascii=False, indent=1))
        for p in papers:
            pdf = self.store.pdf(p.stem)
            if pdf:
                pinned = folder.path / "input" / f"{p.stem}.pdf"
                link_pdf(pdf.resolve(), pinned)
                if hit := cached_parse(pinned, self.store.root / "parses"):  # the file this run holds, parsed before: no Docling
                    (folder.path / "parsed" / f"{p.stem}.json").symlink_to(hit.resolve())
        refs = tuple(PaperRef(stem=p.stem, filename=p.filename) for p in papers)
        run = Run(id=rid, created_at=datetime.now(UTC), method=method, papers=refs, fields=fields,
                  settings=Settings(chat=chat, embed=embed, commit=commit(), provider=provider, ollama_url=ollama_url,
                                    papers_parallel=papers_parallel, calls_parallel=calls_parallel))  # fmt: skip
        folder.create(run)
        return folder

    def start(self, folder: RunDir, key: str) -> subprocess.Popen:
        with self._lock:
            if any(p.poll() is None for p in self.active.values()):
                raise ValueError("Another extraction is running. Wait until it has finished.")
            script = APP / "backend" / SCRIPTS[folder.run.method]
            with open(folder.path / "run.log", "w", encoding="utf-8") as log:  # the child keeps its own descriptor
                proc = subprocess.Popen([sys.executable, str(script)], cwd=APP, env=environment(folder, key),
                                        stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
            self.active[folder.run.id], self.keys[folder.run.id] = proc, key
        return proc

    def running(self, rid: str) -> bool:
        proc = self.active.get(rid)
        if proc is None or proc.poll() is None:
            return proc is not None
        self.finish(rid)
        return False

    def finish(self, rid: str) -> None:
        """A run that has ended: its printout redacted on disk, the key forgotten."""
        proc, key = self.active.get(rid), self.keys.pop(rid, "")
        if proc is None or rid in self.ended:
            return
        self.ended.add(rid)
        for p in self.store.root.glob(f"projects/*/runs/{rid}/run.log"):
            p.write_text(redact(p.read_text(encoding="utf-8", errors="replace"), key), encoding="utf-8")

    def stop(self, rid: str) -> None:
        proc = self.active.get(rid)
        if proc and proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(5)
            if proc.poll() is None:
                proc.kill()
        self.finish(rid)

    def exit_code(self, rid: str) -> int | None:
        proc = self.active.get(rid)
        return proc.poll() if proc else None

    def log(self, folder: RunDir, lines: int = 14) -> str:
        path = folder.path / "run.log"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        return redact("\n".join(text.splitlines()[-lines:]), self.keys.get(folder.run.id, ""))


def elapsed(folder: RunDir) -> float:
    return max(0.0, time.time() - folder.run.created_at.timestamp())
