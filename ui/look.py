"""How things are said and shown: names, marks, dates, and the small pieces of HTML and CSS that Streamlit lacks."""

import re
from collections.abc import Iterable
from datetime import datetime
from html import escape
from pathlib import Path
from typing import NamedTuple

import streamlit as st

from .model import Answer, Method, PaperRef, Passage, Run
from .review import Cell
from .runner import OLLAMA_URL, ollama_local

METHODS: dict[Method, tuple[str, str]] = {
    "react": ("ReAct-ExtrAct", "Plans, answers, widens the search, validates."),
}


class Mark(NamedTuple):
    kind: str  # gray | orange | red | green: the theme's colours
    text: str
    why: str = ""


ABSENT = Mark("gray", "Not reported", "No answer was found in the paper, though it may still be mentioned in the text.")
FAILED = Mark("red", "Could not extract", "This field couldn't be extracted automatically, so please check the paper and enter the value here.")
# The pipeline's own confidence (model.LOW) is not shown as a mark: it did not tell right answers from wrong ones.
FLAGS = {
    "no_passages": Mark("orange", "No source shown", "No supporting passage was saved for this answer, so you may want to verify it in the paper."),
}


def flag_marks(a: Answer | None) -> list[Mark]:
    return [mark for flag, mark in FLAGS.items() if a and flag in a.flags]


def marks(c: Cell) -> list[Mark]:
    """What the method's outcome and the reviewer's decision leave to say about an answer."""
    state = {"error": [FAILED], "not_reported": [ABSENT], "pending": [Mark("gray", "Waiting")]}.get(c.state, [])
    found = [] if c.edited else state if c.state == "error" else state + flag_marks(c.answer)
    if c.status == "unreviewed":
        return found
    said = "Edited, accepted" if c.status == "accepted" and c.edited else c.status.capitalize()
    return [*found, Mark("red" if c.status == "rejected" else "green", f"{said} by {c.history[-1].initials}")]


def verdict(c: Cell) -> str:
    """The line over the value: whose it is, and whether a person has looked at it."""
    if c.status == "unreviewed":
        return "Model's suggestion, not checked"
    who = c.history[-1].initials
    if c.status == "rejected":
        return f"Rejected by {who}"
    if c.status == "edited":
        return f"Edited by {who}: a person's value, not the model's"
    if c.edited:
        return f"A person's value, accepted by {who}"
    return f"Not reported, confirmed by {who}" if c.state == "not_reported" else f"Checked by {who}"


def spans(numbers: Iterable[int]) -> str:
    """1, 4 to 6, 9: page numbers as one reads them."""
    ns = sorted(set(numbers))
    ends = {a: next(b for b in ns[n:] if b + 1 not in ns) for n, a in enumerate(ns) if a - 1 not in ns}
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in ends.items())


def marks_html(marks: Iterable[Mark]) -> str:
    return " ".join(f'<span class="mark {m.kind}" title="{escape(m.why)}">{escape(m.text)}</span>' for m in marks)


def marks_md(marks: Iterable[Mark]) -> str:
    return " ".join(f":{m.kind}-badge[{md(m.text)}]" for m in marks)


def bullets(items: Iterable[str]) -> str:
    return f'<ul class="notes">{"".join(f"<li>{x}</li>" for x in items)}</ul>'


def md(text: str) -> str:
    """Text that Streamlit must show as it is, also where it reads Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$:&])", r"\\\1", " ".join(text.split()))


BULLET = re.compile(r"^\s*[-*]\s+(.*)$")
BOLD = re.compile(r"\*\*([^*\s](?:[^*]*[^*\s])?)\*\*")  # no "*" inside: linear on an unmatched "**"


def rich(text: str) -> str:
    """The model's text as HTML: escaped first, then only **bold** and "- " / "* " list lines are formatted. Nothing
    else is read: $, #, :directives:, backticks and HTML stay as typed (no LaTeX, no Markdown headings)."""
    out, items, para = [], [], []

    def flush_list() -> None:
        if items:
            out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>")
            items.clear()

    def flush_para() -> None:
        if para:
            out.append("<p>" + "<br>".join(para) + "</p>")
            para.clear()

    for line in (text or "").splitlines():
        shown = BOLD.sub(r"<strong>\1</strong>", escape(line.rstrip()))
        if bullet := BULLET.match(line):
            flush_para()
            items.append(BOLD.sub(r"<strong>\1</strong>", escape(bullet[1].rstrip())))
        elif not line.strip():
            flush_list()
            flush_para()
        else:
            flush_list()
            para.append(shown)
    flush_list()
    flush_para()
    return "".join(out)


def empty(title: str, line: str) -> None:
    st.html(f'<div class="empty"><h3>{escape(title)}</h3><p>{escape(line)}</p></div>')


def plural(n: int, one: str) -> str:
    return f"{n} {one if n == 1 else one + 's'}"


def name(paper: PaperRef) -> str:
    return re.sub(r"\.pdf$", "", paper.stem, flags=re.I)


def title(paper: PaperRef) -> str:
    return getattr(paper, "title", "") or ""


def when(at: datetime) -> str:
    at = at.astimezone()
    return f"{at.day} {at:%b %Y, %H:%M}"  # %-d is not portable (Windows)


def run_name(run: Run) -> str:
    return f"{METHODS[run.method][0]} · {run.label or when(run.created_at)} · {plural(len(run.papers), 'paper')}"


def run_facts(run: Run) -> str:
    """What an extraction is, in one line of Markdown: its name, papers, method and model."""
    name = md(run.label or when(run.created_at))
    model = f"{md(run.settings.chat)} via {md(provider(run))}"
    return f"**{name}** · {plural(len(run.papers), 'paper')} · Method: {md(METHODS[run.method][0])} · Model: {model}"


def provider(run: Run) -> str:
    """Where a run's models ran, as the screens say it."""
    if run.settings.provider != "ollama":
        return "OpenRouter"
    return "Ollama (local)" if ollama_local(run.settings.ollama_url or OLLAMA_URL) else "Ollama"


def distinct(names: dict[str, str]) -> dict[str, str]:
    """Names for a list to choose from. Streamlit takes two options that read the same for one."""
    out: dict[str, str] = {}
    for k, n in names.items():
        while n in out.values():
            n += "*" if n.endswith("*") else " *"
        out[k] = n
    return out


def page_of(p: Passage) -> str:
    return f"p. {p.page}" if p.page else "page not known"


def style() -> None:
    st.html(f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>")
