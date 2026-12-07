"""The results dashboard: papers by questions, what needs a look, and the way to the export."""

from collections.abc import Callable
from html import escape
from typing import Any

import streamlit as st

from . import look, review
from .export import export
from .nav import current_run, go, here, link
from .review import Cell
from .store import RunDir
from .work import Work

FILTERS: dict[str, tuple[str, Callable[[Cell], bool]]] = {
    "": ("answers", lambda c: True),
    "unreviewed": ("to check", lambda c: c.status == "unreviewed" and c.state != "pending"),
    "decided": ("checked", lambda c: c.status != "unreviewed"),
    "absent": ("not reported", lambda c: c.state == "not_reported" and not c.edited),
    "look": ("to check, with a warning", lambda c: c.status == "unreviewed" and bool(doubts(c))),
}
SHORT = 110  # characters of an answer in the grid


def doubts(c: Cell) -> list[look.Mark]:
    """What is wrong with an answer. That the paper does not report something is an answer like any other."""
    return [m for m in look.marks(c) if m.kind in ("orange", "red")]


def shown() -> tuple[str, Callable[[Cell], bool]]:
    """The filter in the address."""
    show = here("show") if here("show") in FILTERS else ""
    return show, FILTERS[show][1]


def show(w: Work, pid: str) -> None:
    w.sync(pid)
    folder = current_run(w, pid)
    if not folder:
        return look.empty("No such extraction here", "Set one up using the sidebar steps.")
    rid, (chosen_filter, test) = folder.run.id, shown()
    st.query_params["rid"] = rid  # what is on screen stays, also when a newer extraction ends
    cells = review.cells(folder)
    runs = look.distinct({r.run.id: look.run_name(r.run) for r in reversed(w.store.runs(pid))})
    # Row 1: the page's name, and every action of the screen but the filters. One primary button only.
    with st.container(key="results-head"):
        title, actions = st.columns([1, 2.4], vertical_alignment="center", gap="small")
        title.html("<h1>Results dashboard</h1>")
        with actions, st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="right"):
            how: dict[str, Any] = {"key": f"run-{rid}", "label_visibility": "collapsed", "width": 260}
            run = st.selectbox("Extraction", runs, [*runs].index(rid), runs.__getitem__, **how)
            if run != rid:
                go("results", pid, run, show=chosen_filter)
                st.rerun()
            st.button("Export", icon=":material/download:", on_click=st.session_state.update, args=({"export": True},))
            if c := next(filter(FILTERS["unreviewed"][1], cells), None):
                link("Check next answer", "inspect", pid, rid, c.paper.stem, c.field.id, "unreviewed", type="primary")
    st.caption(look.run_facts(folder.run))  # what this extraction is, in full: the list above cuts its name short
    if st.session_state.pop("export", False):
        export(folder)
    # Row 2: one recessed strip holds the filter chips, and the legend at its far end.
    with st.container(horizontal=True, key="results-filter", vertical_alignment="center"):
        st.caption("Show", width="content")
        with st.container(horizontal=True, key="tiles", vertical_alignment="center"):
            for key, (words, count) in FILTERS.items():
                label = f"**{sum(map(count, cells))}** {words}" + (" :material/filter_alt:" if key == chosen_filter else "")
                kind = "primary" if key == chosen_filter else "secondary"
                link(label, "results", pid, rid, "", "", key, key=f"tile-{key or 'all'}", type=kind)
        with st.popover("What the marks mean", type="tertiary"):
            legend = (look.ABSENT, *look.FLAGS.values(), look.FAILED)
            st.html("".join(f'<p class="key">{look.marks_html([m])} {escape(m.why)}</p>' for m in legend))
    if rid in w.active or any(map(unfinished, cells)):
        link("This extraction is not finished. Show its progress", "setup", pid, rid, "", "", "progress")
    keep = {(c.paper.stem, c.field.id): c for c in cells if test(c)}
    gaps = False
    if not keep:
        look.empty("No answer matches", "Choose another group above.")
    else:
        gaps = grid(folder, pid, cells, keep, chosen_filter)
    if chosen_filter and keep:  # only a filtered table needs a word under it
        with st.container(horizontal=True, key="under", vertical_alignment="center"):
            others = f"Only “{FILTERS[chosen_filter][0]}” is shown" + ("; “–” stands for the other answers." if gaps else ".")
            st.caption(others, width="stretch")


def unfinished(c: Cell) -> bool:
    return not c.answer


def grid(folder: RunDir, pid: str, cells: list[Cell], keep: dict[tuple[str, str], Cell], chosen_filter: str) -> bool:
    """Every answer is a button, so that opening one needs no reload of the page. Says whether a “–” was drawn."""
    fields = folder.run.fields
    widths = [1.45] + [1.6] * len(fields)
    gaps = False
    with st.container(key="grid"):
        with st.container(key="grid-head"):
            # With the headings, because a style alone is drawn anew beside every dialog, and the table loses its place.
            count = f"<style>.st-key-grid {{ --fields: {len(fields)} }}</style>"
            for column, text in zip(st.columns(widths, gap=None), ["Paper", *(f.label for f in fields)], strict=True):
                column.html(f'<div class="th">{escape(text)}</div>{count}')
        for p in folder.run.papers:
            if any((p.stem, f.id) in keep for f in fields):
                first, *rest = st.columns(widths, gap=None)
                title, done = escape(look.title(p)), checked(cells, p.stem)
                name = f'{escape(look.name(p))}<span class="done">{done}</span><small>{title}</small>'
                first.html(f'<div class="th row" title="{title}">{name}</div>')
                for f, column in zip(fields, rest, strict=True):
                    if c := keep.get((p.stem, f.id)):
                        where = ("inspect", pid, folder.run.id, p.stem, f.id, chosen_filter)
                        link(text_of(c), *where, at=column, key=f"cell-{p.stem}-{f.id}", width="stretch")
                    else:
                        column.html('<div class="th other">–</div>')
                        gaps = True
    return gaps


def checked(cells: list[Cell], stem: str) -> str:
    """How many answers of a paper a person has decided on."""
    mine = [c for c in cells if c.paper.stem == stem]
    n = sum(c.status != "unreviewed" for c in mine)
    return f"{n} of {len(mine)} checked" + (" ✓" if n == len(mine) else "")


def text_of(c: Cell) -> str:
    value = "" if c.status == "rejected" or (c.state == "not_reported" and not c.edited) else c.value
    value = value if len(value) <= SHORT else value[:SHORT].rsplit(" ", 1)[0] + " …"
    return "  \n".join(filter(None, [look.md(value), look.marks_md(look.marks(c))]))
