"""The inspector: the answer with the passages it rests on, the paper beside it, and the decision."""

from collections.abc import Iterable
from html import escape
from typing import Any

import streamlit as st

from . import look, review
from .decide import decide, last_saved
from .evidence import card
from .model import Passage, digest
from .nav import current_run, go, here, link
from .pdf_view import page, place
from .results import FILTERS, shown
from .review import Cell
from .store import RunDir
from .work import Work


def show(w: Work, pid: str) -> None:
    folder = current_run(w, pid)
    cells = review.cells(folder) if folder else []
    cell = next((c for c in cells if (c.paper.stem, c.field.id) == (here("sha"), here("fid"))), None)
    if not folder or not cell:
        return look.empty("No such answer", "Open one from the results dashboard.")
    # What the widgets of this screen remember belongs to this answer, and to its state before the next decision.
    version = digest(cell.model_dump(mode="json", include={"answer", "history"}))[:12]
    key = f"{folder.run.id}-{cell.paper.stem}-{cell.field.id}-{version}"
    state, spot = st.session_state, key.removesuffix(version)
    before, then = state.get("seen", ("", ""))
    if before == spot and then != version:  # not by a decision of this tab: that one forgets what was seen
        state.said = "<b>Changed elsewhere meanwhile.</b> What you just pressed was not saved. Look at it again."
    state.seen = (spot, version)
    header(pid, folder, cells, cell, busy=bool(st.session_state.get(f"editing-{key}")))
    left, right = st.columns([11, 10], gap="medium")
    # Right: one white workspace, the answer scrolling above a dock that never moves.
    with right:
        with st.container(key="answer"):
            chosen = answer(w, pid, cell, key)
        if cell.answer:
            spot, first = place(cell, chosen, key)
            decide(folder, pid, cells, cell, key, (spot, first), unread(w, pid, cell))
        else:
            with st.container(key="decide"):
                last_saved(folder, pid, cell)
    with left:
        page(w, cell, chosen, key)


def header(pid: str, folder: RunDir, cells: list[Cell], cell: Cell, busy: bool) -> None:
    rid, (keep, test) = folder.run.id, shown()
    listed = [c for c in cells if c is cell or test(c)]  # from here one goes on in the list, also from outside it
    at, inside = next(n for n, c in enumerate(listed) if c is cell), test(cell)
    with st.container(horizontal=True, vertical_alignment="center", key="inspector-head"):
        why = "Save or cancel the edit first." if busy else None
        link("← Results", "results", pid, rid, "", "", keep, type="tertiary", disabled=busy, help=why)
        names = look.distinct({str(n): about(c) for n, c in enumerate(cells)})
        here_at = next(n for n, c in enumerate(cells) if c is cell)
        how: dict[str, Any] = {"key": f"jump-{rid}-{here_at}", "label_visibility": "collapsed", "disabled": busy}
        to = cells[int(st.selectbox("Go to another answer", names, here_at, names.__getitem__, **how))]
        if to is not cell:
            go("inspect", pid, rid, to.paper.stem, to.field.id, keep)
            st.rerun()
        place_ = f"{at + 1} of {len(listed)}" if inside else f"outside the {len(listed) - 1}"
        st.caption(f"{place_} {FILTERS[keep][0]}", width="content")
        for label, n, shortcut in (("Previous", at - 1, "K"), ("Next", at + 1, "J")):
            c = listed[n] if 0 <= n < len(listed) else cell
            where = ("inspect", pid, rid, c.paper.stem, c.field.id, keep)
            end = why or (f"There is no {label.lower()} one in this list." if c is cell else None)
            link(label, *where, key=label, shortcut=shortcut, disabled=bool(end), help=end)


def about(c: Cell) -> str:
    return f"{look.name(c.paper)} · {c.field.label}" + ("" if c.status == "unreviewed" else " ✓")


def answer(w: Work, pid: str, cell: Cell, key: str) -> Passage | None:
    a = cell.answer
    st.html(f'<p class="label">{escape(cell.field.label)}</p><p class="ask">{escape(cell.field.question)}</p>')
    if not a:
        st.info("This answer is not there yet.")
        return None
    if a.error:
        st.error(look.md(f"{a.error} This does not mean that the paper is silent."))
    said = not a.error or cell.edited
    if said:
        absent = a.status == "not_reported" and not cell.edited and cell.status != "rejected"
        value = "Not reported" if absent else cell.value or a.concise or "No value"
        size = " long xlong" if len(value) > 200 else " long" if len(value) > 60 else ""  # whole, never cut: it is what Accept saves
        gone = " gone" if cell.status == "rejected" else ""
        chips = "".join(f'<span class="chip">{escape(c)}</span>' for c in cell.codes)
        whose = f'<p class="whose {cell.status}">{escape(look.verdict(cell))}</p>'
        st.html(f'{whose}<p class="concise{size}{gone}">{escape(value)}</p>{chips}')
    n = len(a.passages)
    # plain words, not a green badge: green means that a person confirmed something, and nobody has checked these
    whether = "Whether it answers" if n == 1 else "Whether they answer"
    found = f"{look.plural(n, 'passage')} retrieved. {whether} the question is for you to judge." if n and not cell.edited else ""
    decided = look.marks(cell)[: -1 if said and cell.status != "unreviewed" else None]  # the line above says who
    marks = [m for m in decided if m != look.ABSENT]
    if marks:
        st.html("".join(f'<p class="key">{look.marks_html([m])} <span>{escape(m.why)}</span></p>' for m in marks))
    if a.status == "not_reported" and not cell.edited:
        total = pages(w, pid, cell)
        st.html(f'<p class="full">{coverage(a.context_pages, total)}</p>')
        best = a.context_pages[0] if a.context_pages else 1
        how: dict[str, Any] = {"label_visibility": "collapsed", "key": f"read-{key}", "required": True}
        every = [*a.context_pages, *(n for n in range(1, total + 1) if n not in a.context_pages)]
        named = {n: f"p. {n}" + ("" if n in a.context_pages else " · not read") for n in every}
        if every:
            st.segmented_control("Pages", every, default=best, format_func=named.__getitem__, **how)
    if a.answer:
        own = '<p class="label" title="In the model\'s own words, not a quote">Full answer</p>'
        st.html(own + full_answer(a.answer))
    chosen = evidence(cell, key, found)  # the model's own words first, then the source they rest on (the PDF opens at it)
    if cell.edited and a.concise:
        st.caption(look.md(f"The model's answer was: {a.concise}" + (f" [{'; '.join(a.codes)}]" if a.codes else "")))
    if cell.history:
        rows = []
        for d in reversed(cell.history):
            codes = f" [{'; '.join(d.codes)}]" if d.codes else ""
            change = escape(f"{d.action}, “{d.old}” → “{d.new}”{codes}")
            rows.append(f"{look.when(d.at)}, <b>{escape(d.initials)}</b>: {change} <i>{escape(d.note)}</i>")
        st.html(f'<p class="label">Decisions</p>{look.bullets(rows)}')
    return chosen


CLAMP_CHARS, CLAMP_LINES = 450, 6


def full_answer(text: str) -> str:
    """The model's full answer, formatted (look.rich); past about six lines, clamped with a "Show all" toggle, so that
    the evidence under it stays in view. Only this prose is clamped, never the concise value above it."""
    body = look.rich(text)
    if len(text) <= CLAMP_CHARS and len(text.splitlines()) <= CLAMP_LINES:
        return f'<div class="full rich">{body}</div>'
    return (
        f'<details class="clamp"><summary><div class="full rich clamped">{body}</div>'
        f'<span class="more"></span></summary><div class="full rich">{body}</div></details>'
    )


def pages(w: Work, pid: str, cell: Cell) -> int:
    """How many pages the paper has, as far as is known."""
    known = max((p.pages for p in w.store.project(pid).papers if p.stem == cell.paper.stem), default=0)
    return known


def coverage(read: Iterable[int], total: int) -> str:
    """Which pages the model saw something of, and which not at all. Nobody else will look there."""
    read = sorted(set(read))
    if not read:
        return "Which pages the model read is not recorded. Look through the paper before you confirm."
    if not total:
        return f"The model read passages on {look.plural(len(read), 'page')}; how many the paper has is not known here."
    unread = [n for n in range(1, total + 1) if n not in read]
    said = look.spans(unread)
    rest = (
        f" Nothing was read on <b>{look.plural(len(unread), 'page').split()[1]} {said}</b>: look there too."
        if unread
        else " It did not read every word of them."
    )
    return (
        f"The model read passages on {len(read)} of {max(total, len(read))} pages. Check them before you confirm.{rest}"
    )


def unread(w: Work, pid: str, cell: Cell) -> str:
    """The pages that one confirming "not reported" vouches for having looked at; empty if the model read them all."""
    a = cell.answer
    if not a or a.status != "not_reported" or cell.edited:
        return ""
    total = pages(w, pid, cell)
    left = [n for n in range(1, total + 1) if n not in a.context_pages]
    if not total:
        return "the pages the model did not read"
    return f"{look.plural(len(left), 'page').split()[1]} {look.spans(left)}" if left else ""


def evidence(cell: Cell, key: str, said: str) -> Passage | None:
    """The passages, under the full answer: the switcher above the card. The chosen one, at first the best, is
    returned to the viewer, which opens the paper at it and marks it (and only it)."""
    found = cell.answer.passages if cell.answer else ()
    if not found:
        return None
    n = 0
    head = st.empty()  # the label, then the switcher, then the card: passages 2 to 5 are never under a long card
    if len(found) > 1:
        names = [f"{k} · {look.page_of(p)}" for k, p in enumerate(found, 1)]
        how: dict[str, Any] = {"default": 0, "key": f"quote-{key}", "label_visibility": "collapsed"}
        n = st.segmented_control("Evidence", range(len(found)), format_func=names.__getitem__, required=True, **how)
    which = f"<span>{n + 1} of {len(found)} passages</span>" if len(found) > 1 else ""
    note = escape(said or "")  # who judges whether a passage answers: said in words, not only in a tooltip
    head.html(f'<p class="label evidence">Evidence{which} <span>{note}</span></p>')
    p = found[n]
    st.html(card(p, cell.answer.concise if cell.answer else ""))
    return p
