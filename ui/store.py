"""The UI's own folder (UI_STATE_DIR, default .runs/, git-ignored): projects, runs, decisions. No database.

projects/<id>/project.json        name, fields, papers
projects/<id>/runs/<id>/          one extraction (runner.py)
    run.json                      the frozen request
    queries.json, parsed/, input/ what backend/ is given (QUERIES_PATH, PARSE_PATH, INPUT_PATH)
    storage/, output/, run.log    what backend/ makes (STORAGE_PATH, OUTPUT_PATH, its printout, redacted)
    papers/<stem>.json            backend's outputs of one paper as the screens read them, written once
    decisions.jsonl               every reviewer decision, appended, never changed
pdfs/<stem>.pdf                   uploaded PDFs (the viewer also looks in input/ of the repository)
ui.json                           settings of the app (prefs.py)
"""

import contextlib
import json
import logging
import os
import re
import threading
from functools import cached_property
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from .model import Decision, Field, PaperResult, Record, Run, Usage

APP = Path(__file__).resolve().parent.parent  # the repository root: backend/, config/, utils/, ui/
STATE = Path(os.getenv("UI_STATE_DIR") or APP / ".runs")
INPUT = APP / "input"  # PDFs dropped here are shown in the viewer (git-ignored)

T = TypeVar("T", bound=BaseModel)
lock = threading.RLock()  # held around every read-change-write of a project or a decision history


def write(path: Path, data: bytes | str | BaseModel) -> None:
    """Atomic: a reader sees the old file or the new one, never half of it."""
    if isinstance(data, BaseModel):
        data = data.model_dump_json(indent=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def read(path: Path, kind: type[T]) -> T:
    return kind.model_validate_json(path.read_bytes())


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list[dict]:
    """The lines that parse (a torn last line is skipped); no file: []."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out


class Paper(Record):
    """A paper in a project: an uploaded PDF."""

    stem: str
    filename: str
    state: str = "ready"  # ready | error
    error: str = ""
    pages: int = 0
    title: str = ""


class Project(Record):
    id: str
    name: str
    fields: tuple[Field, ...] = ()
    papers: tuple[Paper, ...] = ()


class RunDir:
    def __init__(self, path: Path, store: "Store | None" = None):
        self.path, self.store = path, store

    def create(self, run: Run) -> None:
        write(self.path / "run.json", run)

    @cached_property
    def run(self) -> Run:
        return read(self.path / "run.json", Run)

    def result(self, stem: str) -> PaperResult | None:
        """The answers of a paper, once backend has written them (runner.sync). One that is not exactly this paper
        and these questions does not count."""
        path = self.path / "papers" / f"{stem}.json"
        with contextlib.suppress(ValidationError, OSError):
            found = read(path, PaperResult) if path.exists() else None
            ids = [f.id for f in self.run.fields]
            if not found or (found.stem, [a.field_id for a in found.answers]) == (stem, ids):
                return found
        logging.warning("%s is not a result of this run and is ignored", path)
        return None

    @property
    def readable(self) -> bool:
        try:
            return bool(self.run)
        except (FileNotFoundError, ValidationError, ValueError):
            return False

    def results(self) -> dict[str, PaperResult]:
        return {p.stem: r for p in self.run.papers if (r := self.result(p.stem))}

    def counts(self, results: dict[str, PaperResult] | None = None) -> dict[str, int]:
        """How every paper x question pair ended, over the frozen denominator of the run."""
        ended = [a.status for r in (results or self.results()).values() for a in r.answers]
        out = {status: ended.count(status) for status in ("reported", "not_reported", "error")}
        total = len(self.run.papers) * len(self.run.fields)
        return {"total": total, **out, "pending": total - len(ended)}

    def usage(self, results: dict[str, PaperResult] | None = None) -> Usage:
        found = [r.usage for r in (results or self.results()).values()]
        return Usage(**{k: sum(getattr(u, k) for u in found) for k in Usage.model_fields})

    def save(self, result: PaperResult) -> None:
        write(self.path / "papers" / f"{result.stem}.json", result)

    def decisions(self) -> dict[tuple[str, str], list[Decision]]:
        """(paper, field) -> decisions, oldest first."""
        out: dict[tuple[str, str], list[Decision]] = {}
        path = self.path / "decisions.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            with contextlib.suppress(ValidationError):
                d = Decision.model_validate_json(line)
                out.setdefault((d.paper, d.field_id), []).append(d)
        return out

    def decide(self, decision: Decision) -> None:
        with lock, (self.path / "decisions.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(decision.model_dump_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())


class Store:
    def __init__(self, root: Path = STATE):
        self.root = root

    def pdf(self, stem: str) -> Path | None:
        """The PDF of a paper, if there is one: uploaded, or dropped into input/."""
        for path in (self.root / "pdfs" / f"{stem}.pdf", INPUT / f"{stem}.pdf"):
            if path.is_file():
                return path
        return None

    def add_pdf(self, stem: str, data: bytes) -> Path:
        path = self.root / "pdfs" / f"{stem}.pdf"
        write(path, data)
        return path

    def _folder(self, pid: str, rid: str = "") -> Path:
        if not re.fullmatch(r"[0-9a-z][0-9a-z-]{2,40}", pid) or not re.fullmatch(r"[0-9a-z][0-9a-z-]{2,40}|", rid):
            raise KeyError(pid)
        return self.root / "projects" / pid / (f"runs/{rid}" if rid else "")

    def projects(self) -> list[Project]:
        paths = (self.root / "projects").glob("*/project.json")
        found = []
        for p in sorted(paths, key=lambda p: p.stat().st_ctime):
            with contextlib.suppress(ValidationError, OSError):
                found.append(read(p, Project))
        return found

    def project(self, pid: str) -> Project:
        try:
            return read(self._folder(pid) / "project.json", Project)
        except FileNotFoundError:
            raise KeyError(pid) from None

    def create_project(self, name: str, fields: tuple[Field, ...] = (), pid: str = "") -> Project:
        project = Project(id=pid or uuid4().hex[:12], name=name, fields=fields)
        write(self._folder(project.id) / "project.json", project)
        return project

    def update(self, pid: str, **changes: Any) -> Project:
        with lock:
            project = self.project(pid).model_copy(update=changes)
            write(self._folder(pid) / "project.json", Project.model_validate(project.model_dump()))
        return project

    def set_paper(self, pid: str, stem: str, filename: str = "", **changes: Any) -> None:
        """Add a paper to a project, or change one that is there."""
        with lock:
            papers = {p.stem: p for p in self.project(pid).papers}
            old = papers.get(stem) or Paper(stem=stem, filename=filename or f"{stem}.pdf")
            papers[stem] = Paper.model_validate(old.model_dump() | changes)
            self.update(pid, papers=tuple(papers.values()))

    def run_dir(self, pid: str, rid: str) -> RunDir:
        return RunDir(self._folder(pid, rid), self)

    def runs(self, pid: str) -> list[RunDir]:
        try:
            folders = [RunDir(p.parent, self) for p in self._folder(pid).glob("runs/*/run.json")]
        except KeyError:
            return []
        return sorted((d for d in folders if d.readable), key=lambda d: d.run.created_at)
