"""The setup on one screen: project and papers, extraction fields, run. While an extraction runs, its progress."""

import re
from html import escape

import streamlit as st
from pydantic import ValidationError

from . import look, prefs
from .auth import current_key
from .model import Code, Field
from .nav import go, here, link
from .progress import progress
from .runner import (
    CALLS_PARALLEL,
    CHAT,
    EMBED,
    MAX_PARALLEL,
    OLLAMA_CHAT,
    OLLAMA_EMBED,
    OLLAMA_URL,
    PAPERS_PARALLEL,
    docling_ready,
    ollama_has,
    ollama_local,
    ollama_status,
)
from .store import Paper, Project
from .work import Work

CHATS = (CHAT,)
EMBEDS = (EMBED,)
PROVIDERS = {"openrouter": "OpenRouter", "ollama": "Ollama"}


def show(w: Work, pid: str) -> None:
    if pid and here("rid") and here("show") == "progress":
        return progress(w, pid, here("rid"))
    project = w.store.project(pid) if pid else None
    st.html("<h1>New extraction</h1>")
    steps = (("Project and papers", papers), ("Extraction fields", fields), ("Run", run))
    for n, (column, (title, card)) in enumerate(zip(st.columns([1, 1.15, 1], gap="medium"), steps, strict=True), 1):
        with column, st.container(border=True, key=f"card-{n}", height="stretch"):
            st.html(f'<div class="step"><b>{n}</b><h2>{title}</h2></div>')
            card(w, project)


def rename(w: Work, pid: str) -> None:
    name = st.session_state.get(f"name-{pid}", "").strip()
    if name and name != w.store.project(pid).name:
        w.store.update(pid, name=name)


def papers(w: Work, p: Project | None) -> None:
    pid = p.id if p else ""
    hint = "e.g. my_research_project"
    extra = {"on_change": rename, "args": (w, pid)} if p else {}
    title = st.text_input("Project name", p.name if p else "", key=f"name-{pid}", placeholder=hint, **extra)
    turn = st.session_state.setdefault("uploads", 0)
    files = st.file_uploader("Drag and drop PDFs here, or browse", "pdf", True, key=f"files-{pid}-{turn}")
    if docling_ready():
        st.session_state["docling-on"] = prefs.get(w, "docling")
        said = "On: uploaded PDFs are parsed locally on this computer when the extraction runs. Off: newly uploaded PDFs will not be parsed."  # fmt: skip
        st.checkbox("Parse new PDFs with Docling", key="docling-on", help=said, on_change=switch, args=(w, "docling"))
    else:
        st.caption("Docling is not installed — to parse uploaded PDFs, run `bash setup.sh --with-docling`.")
    if not p:
        pressed = st.button("Create project", type="primary", width="stretch")
        if pressed and not title.strip():
            st.error("Give the project a name first.")
        elif pressed:
            p = w.store.create_project(title.strip(), ())
    if not p:
        return
    for file in files or []:
        try:
            w.add_pdf(p.id, file.name, file.getvalue())
        except ValueError as e:
            st.session_state.setdefault("refused", []).append(str(e))
    if files or not pid:
        st.session_state.uploads = turn + 1
        go("setup", p.id)
        st.rerun()
    for why in st.session_state.pop("refused", []):
        st.error(look.md(why))
    paper_list(w, p.id)


def paper_list(w: Work, pid: str) -> None:
    found = w.store.project(pid).papers
    ready = sum(x.state == "ready" for x in found)
    st.html(f'<p class="label">{ready} of {look.plural(len(found), "paper")} ready</p>')
    with st.container(height=300, border=False, key="paper-list"):
        st.html("".join(paper_row(w, x) for x in found) or '<p class="quiet">The papers you add are listed here.</p>')
    if found:
        with st.popover("Remove papers", type="tertiary"):
            gone = st.multiselect("Papers to remove", [x.stem for x in found], key=f"remove-{pid}")
            if st.button("Remove selected from project", key=f"remove-go-{pid}", disabled=not gone):
                drop = set(gone)
                w.store.update(pid, papers=tuple(x for x in found if x.stem not in drop))
                st.rerun()


def paper_row(w: Work, x: Paper) -> str:
    if x.state != "ready":
        sign, small = "bad", f"<i>{escape(x.error)}</i>"
    else:
        parts = [x.title[:80]] if x.title else []
        parts += [look.plural(x.pages, "page")] if x.pages else []
        parts += ["PDF"] if w.store.pdf(x.stem) and not x.pages else []
        sign, small = "ok", escape(" · ".join(parts or ["Ready"]))
    glyph = {"ok": "✓", "bad": "✕"}[sign]
    about = f"<div><b>{escape(x.stem)}</b><small>{small}</small></div>"
    return f'<div class="paper" title="{escape(x.filename)}"><span class="sign {sign}">{glyph}</span>{about}</div>'


def kind(f: Field) -> str:
    return look.plural(len(f.codebook), "code") if f.codebook else "open-ended"


def open_field(w: Work, pid: str, fid: str | None) -> None:
    for draft in [k for k in st.session_state if str(k).startswith("ef-draft-")]:
        st.session_state.pop(draft, None)
    st.session_state["field-dialog"] = st.session_state.get("field-dialog", 0) + 1
    edit_field(w, pid, fid)


def fields(w: Work, p: Project | None) -> None:
    if not p:
        return look.empty("First name the project", "Then define what to extract from its papers.")
    with st.container(height=330, border=False, key="field-list"):
        if not p.fields:
            look.empty("No fields yet", "Add the first extraction field below.")
        for f in p.fields:
            label = f"**{look.md(f.label)}** :gray[· {kind(f)}]  \n:small[{look.md(f.question)}]"
            if st.button(label, key=f"field-{f.id}", width="stretch"):
                open_field(w, p.id, f.id)
    if said := st.session_state.pop("fields-said", ""):
        st.html(f'<p class="said ok" role="status">{said}</p>')
    if st.button("Add a field", width="stretch", type="secondary", icon=":material/add:"):
        open_field(w, p.id, None)


@st.dialog("Extraction field", width="medium")
def edit_field(w: Work, pid: str, fid: str | None) -> None:
    known = list(w.store.project(pid).fields)
    old = next((f for f in known if f.id == fid), None)
    if fid and not old:
        st.info("This field was removed meanwhile.")
        return
    dlg = st.session_state.get("field-dialog", 0)
    tag = f"{pid}-{fid or 'new'}-{dlg}"
    label = st.text_input("Label", old.label if old else "", max_chars=60, placeholder="Study design", key=f"ef-label-{tag}")
    question = st.text_area("Question", old.question if old else "", placeholder="What study design was used?", key=f"ef-q-{tag}")
    kinds = ["Open-ended", "Code list"]
    sort = st.segmented_control("Answer", kinds, default=kinds[bool(old and old.codebook)], key=f"ef-sort-{tag}", required=True)
    codes_key, draft_key = f"ef-codes-{tag}", f"ef-draft-{tag}"
    if codes_key in st.session_state:
        st.session_state[draft_key] = st.session_state[codes_key]
    lines, had, shown = "", "", dict[str, Code]()
    if sort == "Code list":
        for c in old.codebook if old else ():
            shown[" ".join(f"{c.code} | {c.definition}".removesuffix(" | ").split())] = c
        had = "\n".join(shown)
        if codes_key not in st.session_state:
            st.session_state[codes_key] = st.session_state.get(draft_key, had)
        lines = st.text_area("Codes, one per line. Optionally: code | definition", height=220, key=codes_key,
                             placeholder="RCT | Randomised controlled trial\nCohort | Prospective or retrospective cohort\nCase-control | Case-control study\nCross-sectional")  # fmt: skip
        st.session_state[draft_key] = lines
    save, remove = st.columns([3, 1])
    if save.button("Save field", type="primary", width="stretch", key=f"ef-save-{tag}"):
        try:
            parts = ((line, *line.partition("|")[::2]) for line in lines.splitlines() if line.strip())
            codes = tuple(shown.get(line) or Code(code=a.strip(), definition=b.strip()) for line, a, b in parts)
            if old and sort == "Code list" and lines == had:
                codes = old.codebook
            if sort == "Code list" and not codes:
                raise ValueError("A code list needs at least one code.")
            if any("," in c.code or "," in c.definition for c in codes):
                raise ValueError("Codes and definitions cannot contain commas.")
            ident = old.id if old else slug(label, {f.id for f in known})
            new = Field(id=ident, label=label, question=question, codebook=codes)
            known = [new if f == old else f for f in known] if old else [*known, new]
            return store_fields(w, pid, known)
        except ValidationError as e:
            twice = "twice" in str(e)
            st.error("A code appears twice." if twice else "A field needs a label, a question and no empty codes.")
        except ValueError as e:
            st.error(look.md(str(e)))
    if old and remove.button("Remove", width="stretch", key=f"ef-rm-{tag}"):
        store_fields(w, pid, [f for f in known if f != old])


def store_fields(w: Work, pid: str, known: list[Field]) -> None:
    for draft in [k for k in st.session_state if str(k).startswith("ef-draft-")]:
        st.session_state.pop(draft, None)
    w.store.update(pid, fields=tuple(known))
    st.session_state["fields-said"] = "<b>Saved.</b>"
    st.rerun()


def switch(w: Work, name: str) -> None:
    """A setting's widget, `<name>-on`, was changed: saved."""
    prefs.put(w, name, bool(st.session_state[f"{name}-on"]))


def slug(label: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:48] or "field"
    return next(i for i in (base, *(f"{base}-{n}" for n in range(2, 999))) if i not in taken)


def run(w: Work, p: Project | None) -> None:
    if p and (active := next((r.run.id for r in w.store.runs(p.id) if r.run.id in w.active), "")):
        link("Show the running extraction", "setup", p.id, active, "", "", "progress", type="primary")
    pid = p.id if p else ""
    method = "react"
    provider = st.radio("Provider", PROVIDERS, 0, PROVIDERS.__getitem__, key=f"provider-{pid}", horizontal=True)
    url, reachable = "", True
    if provider == "ollama":
        url, reachable, chat, embed = ollama(pid)
    else:
        chat = st.selectbox("Chat model (OpenRouter)", CHATS, 0, key=f"model-{pid}", accept_new_options=True)
        embed = st.selectbox("Embedding model (OpenRouter)", EMBEDS, 0, key=f"embed-{pid}", accept_new_options=True)
    ready = [x for x in p.papers if x.state == "ready"] if p else []
    asked = list(p.fields) if p else []
    of = look.distinct({x.stem: x.stem for x in ready} | {f.id: f.label for f in asked})
    every_paper, every_field = [x.stem for x in ready], [f.id for f in asked]
    stems = (
        st.multiselect("Papers to extract", every_paper, every_paper, of.__getitem__, key=f"shas-{pid}-{len(ready)}")
        if every_paper
        else []
    )
    ids = (
        st.multiselect("Fields to extract", every_field, every_field, of.__getitem__, key=f"ids-{pid}-{len(asked)}")
        if every_field
        else []
    )
    with st.expander("Advanced run details", key="run-details"):
        papers_at_once = st.number_input("Papers in parallel", 1, MAX_PARALLEL, PAPERS_PARALLEL, key=f"par-papers-{pid}", help="How many papers are extracted at the same time. Raise it for OpenRouter or a strong local server.")  # fmt: skip
        calls_at_once = st.number_input("Model calls in parallel", 1, MAX_PARALLEL, CALLS_PARALLEL, key=f"par-calls-{pid}", help="The most model calls in flight at once in the whole run. Raise it together with Papers in parallel.")  # fmt: skip
    many = len(stems) * len(ids)
    if not many:
        st.html('<p class="say">Nothing to extract yet. Add a paper and a field.</p>')
        return
    size = f"{look.plural(len(stems), 'paper')} × {look.plural(len(ids), 'field')} = {look.plural(many, 'answer')}"
    st.caption(size)
    if provider == "ollama":
        if not reachable:
            return  # said under the URL: no start until Ollama answers
        chat, embed = (chat or OLLAMA_CHAT).strip(), (embed or OLLAMA_EMBED).strip()
        if ollama_local(url):
            st.caption(f"Runs locally on this computer via Ollama ({look.md(chat)}, {look.md(embed)}) — no paper text leaves your device.")  # fmt: skip
        else:  # an Ollama server elsewhere: say where the text goes
            st.caption(f"Paper text is sent to Ollama at {look.md(url)} ({look.md(chat)}, {look.md(embed)}).")
        key = ""  # an Ollama run never gets the OpenRouter key
    elif not current_key():
        st.html(
            '<p class="say"><b>Ready to open, not to run.</b> No OpenRouter key is set: add one in the sidebar '
            "(paste it, or Connect with OpenRouter), or switch the provider to Ollama. Everything saved opens as usual.</p>"
        )
        return
    else:
        chat, embed, key = (chat or CHAT).strip(), (embed or EMBED).strip(), current_key()
        st.caption(f"Paper text is sent to OpenRouter ({look.md(chat)}, {look.md(embed)}).")
    if st.button("Start the extraction", type="primary", width="stretch", disabled=bool(w.active)) and p:
        try:
            folder = w.runner.prepare(p, method, stems, ids, chat, embed, provider=provider, ollama_url=url,
                                      papers_parallel=int(papers_at_once), calls_parallel=int(calls_at_once))
            w.runner.start(folder, key)
        except (ValueError, OSError) as e:
            st.error(look.md(str(e)))
        else:
            go("setup", p.id, folder.run.id, show="progress")
            st.rerun()


def first(default: str, pulled: list[str]) -> list[str]:
    """The options of an Ollama model: the default first (as Ollama spells it when it is pulled), then the pulled."""
    head = next((m for m in pulled if ollama_has(default, [m])), default)
    return [head, *(m for m in pulled if m != head)]


def ollama(pid: str) -> tuple[str, bool, str, str]:
    """The Ollama part of the run card: (the URL, whether it answers, the chat model, the embedding model). /api/tags
    is asked once per URL and again on Check, not on every rerun: a dead port would stall every other widget."""
    with st.container(horizontal=True, vertical_alignment="bottom", key="ollama-url"):
        typed = st.text_input("Ollama URL", OLLAMA_URL, key=f"ollama-url-{pid}", width="stretch")
        again = st.button("Check", key=f"ollama-check-{pid}", icon=":material/refresh:", help="Ask Ollama again")
    url = typed.strip().rstrip("/") or OLLAMA_URL
    if again or st.session_state.get("ollama-probe", ("",))[0] != url:
        st.session_state["ollama-probe"] = (url, *ollama_status(url))
    _, ok, pulled, why = st.session_state["ollama-probe"]
    if not ok:
        st.html(
            f'<p class="say" role="status"><b>Ollama is not connected.</b> {escape(why)} '
            "Start Ollama (<code>ollama serve</code>) and click Check, or switch to OpenRouter.</p>"
        )
    elif pulled:
        st.caption(f"Ollama connected · {look.plural(len(pulled), 'local model')}")
    else:
        st.caption(f"Ollama connected · 0 local models — pull one with `ollama pull {OLLAMA_CHAT}`.")
    chat = st.selectbox("Chat model (Ollama)", first(OLLAMA_CHAT, pulled), 0, key=f"ollama-model-{pid}", accept_new_options=True)  # fmt: skip
    embed = st.selectbox("Embedding model (Ollama)", first(OLLAMA_EMBED, pulled), 0, key=f"ollama-embed-{pid}", accept_new_options=True)  # fmt: skip
    chosen = dict.fromkeys(m.strip() for m in (chat or OLLAMA_CHAT, embed or OLLAMA_EMBED))
    if ok and (missing := [m for m in chosen if not ollama_has(m, pulled)]):
        st.caption("Not pulled yet: " + " · ".join(f"`ollama pull {m.replace('`', '')}`" for m in missing))
    return url, ok, chat or OLLAMA_CHAT, embed or OLLAMA_EMBED
