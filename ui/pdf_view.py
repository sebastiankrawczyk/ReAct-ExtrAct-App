"""The paper beside the answer. With its PDF (uploaded, or in input/): every page in one column that scrolls, opened
at the chosen best_context passage, whose lines are highlighted in yellow where they are (no box; the other passages
are not marked); pages are drawn nearest to it first and kept for later
(pdf_pages.py)."""

import importlib.util
import json
import threading
from collections import OrderedDict
from pathlib import Path

import streamlit as st

from . import look
from .model import Passage, digest
from .pdf_pages import SHORTEST, WIDTH, Drawn, Group, Pages, letters
from .review import Cell
from .work import Work

MARK = "**Highlighted:** the chosen passage's lines on this page, matched word for word."
NO_MARK = "The chosen passage cannot be placed on this page: read it in the evidence on the right."
KEEP = 240  # pages kept drawn, for all who use the app: about 120 MB
SCRIPT = (Path(__file__).parent / "viewer.js").read_text()


class Kept:
    """Pages drawn before, and the sizes of the pages of each PDF."""

    def __init__(self) -> None:
        self.lock, self.pages, self.sizes = threading.Lock(), OrderedDict[tuple, Drawn](), {}

    def get(self, key: tuple) -> Drawn | None:
        with self.lock:
            if key in self.pages:
                self.pages.move_to_end(key)
            return self.pages.get(key)

    def put(self, key: tuple, drawn: Drawn) -> None:
        with self.lock:
            self.pages[key] = drawn
            while len(self.pages) > KEEP:
                self.pages.popitem(last=False)


@st.cache_resource
def kept() -> Kept:
    return Kept()


def lines(p: Passage) -> Group:
    """The lines of a passage worth finding on its page."""
    return tuple(x.strip() for x in p.text.splitlines() if len(letters(x)) >= SHORTEST)


def groups(p: Passage | None) -> dict[int, tuple[Group, ...]]:
    """What the worker marks: the chosen passage's lines on its page, and nothing else (the switcher on the right
    lists the others). As the render cache key holds it, choosing another passage redraws only the two pages."""
    return {p.page: (lines(p),)} if p and p.page and lines(p) else {}


def place(cell: Cell, p: Passage | None, key: str) -> tuple[str, int]:
    """The key of the page number on screen, and the page it opens on."""
    looked = cell.answer.context_pages if cell.answer else ()
    read = st.session_state.get(f"read-{key}") or (looked[0] if looked else 1)
    first = p.page if p and p.page else read
    tag = ""
    if p:
        pos = next((i for i, q in enumerate(cell.answer.passages if cell.answer else ()) if q == p), None)
        tag = f"{pos}-{p.node_id or digest(p.model_dump(mode='json'))[:8]}"
    return f"page-{key}-{tag}-{first}", first


def tell(at, told: dict) -> None:
    said = json.dumps(told).replace("<", "\\u003c")  # nothing in it can close the script
    at.iframe(f"<script>const TOLD = {said};\n{SCRIPT}</script>", height=1)


def page(w: Work, cell: Cell, p: Passage | None, key: str) -> None:
    pdf = w.store.pdf(cell.paper.stem)
    if pdf and importlib.util.find_spec("pypdfium2"):
        return pdf_pages(pdf, cell, p, key)
    return reader(cell)


def head(spot: str, first: int, last: int, caption: str) -> tuple[int, bool]:
    with st.container(horizontal=True, vertical_alignment="center", key="page-head"):
        number = st.number_input("Page", 1, last, min(first, last), key=spot, width=190, label_visibility="collapsed")
        st.caption(f"of {last}", width="content")
        whole = st.toggle("Whole width", key="whole", help="Off: the pages are enlarged to the chosen passage.")
        st.caption(look.md(caption))
    return number, bool(whole)


def pdf_pages(path: Path, cell: Cell, p: Passage | None, key: str) -> None:
    spot, first = place(cell, p, key)
    store, on = kept(), groups(p)
    ident = lambda n: (str(path), path.stat().st_mtime, n, on.get(n, ()), WIDTH)  # noqa: E731
    sizes, drawing = store.sizes.get((str(path), path.stat().st_mtime)), None
    try:
        if sizes is None:  # a PDF not opened before: its sizes come first from the worker, then its pages
            drawing = Pages(path, on, first, set())
            sizes = store.sizes[(str(path), path.stat().st_mtime)] = drawing.sizes
    except (RuntimeError, OSError) as problem:
        return look.empty("The page cannot be shown", str(problem))
    if not sizes:
        return look.empty("The page cannot be shown", "This PDF has no pages.")
    first = min(max(first, 1), len(sizes))  # a passage's page beyond the end of this PDF (another edition): its last page
    last = len(sizes)
    number, whole = head(spot, first, last, look.title(cell.paper))
    meaning, script = st.container(key="meaning"), st.container(key="pdfjs")
    with st.container(key="sheet"):
        ratios = "".join(f".st-key-pdfp-{n}{{aspect-ratio:{x:.1f}/{y:.1f}}}" for n, (x, y) in enumerate(sizes, 1))
        st.html(f"<style>{ratios}</style>")
        slots = {}
        with st.container(key="pdfpages"):
            for n in range(1, len(sizes) + 1):
                with st.container(key=f"pdfp-{n}"):
                    slots[n] = st.empty()
    chosen = 0 if on.get(first) else None  # the one group on its page is the chosen passage (groups)
    told: dict = {"spot": spot, "page": number, "box": None, "boxPage": first, "whole": whole, "mark": None}

    def show(d: Drawn) -> None:
        if d.problem:
            slots[d.number].caption(f"Page {d.number}: {d.problem}")
        else:
            slots[d.number].image(d.png, width="stretch", output_format="PNG")  # "auto" makes a JPEG of it, each run
        if d.number == first and chosen is not None:
            said = MARK if d.marks and chosen < len(d.marks) and d.marks[chosen] else NO_MARK
            meaning.caption(said)
            spot_ = d.spots[chosen] if chosen < len(d.spots) else None
            told["mark"] = told["box"] = list(spot_) if spot_ else None
        if d.number == first:
            tell(script, told)

    done: set[int] = set()
    try:
        for n in sorted(range(1, len(sizes) + 1), key=lambda n: abs(n - first)):  # the passage first, as drawn
            if d := store.get(ident(n)):
                show(d)
                done.add(n)
        if not drawing and len(done) < len(sizes):  # only now: what is kept is on screen without waiting for it
            try:
                drawing = Pages(path, on, first, done)
            except (RuntimeError, OSError) as problem:
                meaning.caption(str(problem))
        for d in drawing or ():
            store.put(ident(d.number), d)
            show(d)
            done.add(d.number)
        if first not in done:
            tell(script, told)
        for n in sorted(set(range(1, len(sizes) + 1)) - done):  # the worker died: say so, do not leave them blank
            slots[n].caption(f"Page {n}: This page of the PDF cannot be drawn. Open the answer again to retry.")
    finally:  # also when a click stops this run: the drawing of the rest stops with it
        if drawing:
            drawing.close()


def reader(cell: Cell) -> None:
    """Fallback when the uploaded PDF is missing from disk."""
    look.empty("No PDF of this paper here", f"Upload {cell.paper.stem}.pdf in step 1, or put it into input/.")
