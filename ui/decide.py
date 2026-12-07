"""The decision on one answer: accept, edit or reject, what was saved, and the way back to it."""

from html import escape
from typing import Any
from unicodedata import category

import streamlit as st
from pydantic import ValidationError

from . import look, review
from .nav import go, link
from .results import shown
from .review import Cell, DecisionInput
from .store import RunDir, lock

DONE = {"accept": "accepted", "edit": "edited", "reject": "rejected"}
# Unicode files some characters that show nothing under letters, marks or symbols, and some that print under formats.
BLANK = {*"\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u2800\u3164\uffa0"}
BLANK |= {chr(n) for n in (*range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0))}  # variation selectors
PICKS = ("Unclear", "Not applicable")  # stored as a person's value, like any other
PRINTS = {*"\u0600\u0601\u0602\u0603\u0604\u0605\u06dd\u070f\u0890\u0891\u08e2\U000110bd\U000110cd"}


def decide(
    folder: RunDir, pid: str, cells: list[Cell], cell: Cell, key: str, page: tuple[str, int], unread: str
) -> None:
    """`page`: the key of the page field, and the page it opens on. `unread`: the pages the model never read, if it
    says the paper is silent."""
    state, edit, do = st.session_state, f"editing-{key}", ""
    absent = cell.state == "not_reported" and not cell.edited
    with st.container(key="decide"):
        if not state.get(edit):
            last_saved(folder, pid, cell)
        room = 2000 - (len(unread) + 250 if absent and unread else 0)  # what a tick adds to the note must fit too
        asked = editor(cell, key, absent, page, room) if state.get(edit) else {}
        who, why = st.columns([1, 4])
        asked["initials"] = who.text_input("Your initials", key="initials", max_chars=8)
        hint = "Optional. For a correction: the page it is on"
        asked["note"] = why.text_input("Note", key=f"note-{key}", max_chars=room, placeholder=hint)
        marks = [] if cell.edited else look.flag_marks(cell.answer)
        off, unchecked, said = "", False, state.pop("said", "")
        failed = cell.state == "error" and not cell.edited
        if failed and not state.get(edit):
            off = "There is no answer to accept. Enter the value instead."
        names = " and ".join(f"“{m.text}”" for m in marks)
        sure = [f"I have checked the source for {names}"] if marks else []
        looked = f"I have looked at {unread}, which the model did not read" if absent and unread else ""
        sure += [looked] if looked else []
        if not off and sure and (not state.get(edit) or state.get(f"ask-{key}")):  # nobody accepts these by reflex
            need = ("save it as not reported" if absent else "save it unchanged") if state.get(edit) else "confirm"
            need = need if absent or state.get(edit) else "accept"
            unchecked = not st.checkbox(look.md("; ".join(sure)) + f" (needed to {need})", key=f"sure-{key}")
        ticked = bool(state.get(f"sure-{key}"))
        asked["unchecked"] = unchecked or bool(sure and state.get(edit) and not ticked)
        asked["looked"] = "; ".join(sure) + "." if looked and ticked else ""
        if said or off:
            st.html(f'<p class="said" role="alert">{said or off}</p>')
        with st.container(horizontal=True, vertical_alignment="center"):
            if state.get(edit):
                do = "edit" if st.button("Save the edit", type="primary", key=f"save-{key}") else ""
                st.button("Cancel", key="cancel", on_click=forget, args=(key,))
            else:
                label = "Confirm: not reported" if absent else "Accept"
                label = "Accept the model's answer" if cell.status == "rejected" and not absent else label
                how: dict[str, Any] = {"type": "primary", "key": f"accept-{key}", "disabled": bool(off) or unchecked}
                do = "accept" if st.button(label, **how) else ""
                label = "Enter a value" if absent or failed else "Edit"
                st.button(label, key=f"edit-{key}", type="secondary", shortcut="E", on_click=state.update, args=({edit: True},))
                do = "reject" if st.button("Reject", key=f"reject-{key}", type="tertiary") else do
        if do:
            save(folder, pid, cells, cell, key, do, asked)
            st.rerun()


def editor(cell: Cell, key: str, absent: bool, page: tuple[str, int], room: int) -> dict[str, Any]:
    state = st.session_state
    edits = [d for d in cell.history if d.action == "edit"]
    last = edits[-1] if edits and cell.status == "rejected" else None  # what a person had put there before
    state.setdefault(f"value-{key}", last.new if last else "" if absent else cell.value)
    state.setdefault(f"codes-{key}", list(last.codes if last else cell.codes))
    value = st.text_area("Correct value", key=f"value-{key}", height=68, max_chars=8000)
    with st.container(horizontal=True, vertical_alignment="center", key="picks"):
        for pick in PICKS:
            st.button(pick, key=f"pick-{pick}", type="tertiary", on_click=state.update, args=({f"value-{key}": pick},))
        found = f"Found on page {state.get(page[0], page[1])}"
        st.button(found, key="found", type="tertiary", on_click=found_on, args=(key, page, room))
    known = list(dict.fromkeys([*(c.code for c in cell.field.codebook), *cell.added, *cell.codes]))
    how: dict[str, Any] = {"accept_new_options": True, "key": f"codes-{key}", "placeholder": "Choose or add codes"}
    chosen = st.multiselect("Codes, optional (type a new one to add it)", known, **how)
    new = tuple(c for c in chosen if c not in known)
    return {"value": value, "codes": tuple(c for c in chosen if c in known), "new_codes": new}


def found_on(key: str, page: tuple[str, int], room: int) -> None:
    """The page in the page field when the button is pressed: the page in view, not the one when it was drawn."""
    note(key, f"Found on page {st.session_state.get(page[0], page[1])} of the PDF.", room)


def note(key: str, words: str, room: int) -> None:
    """Add words to the note of this answer, once, if they fit."""
    now = st.session_state.get(f"note-{key}", "")
    if words not in now and len(now) + len(words) < room:
        st.session_state[f"note-{key}"] = f"{now} {words}".strip()


def last_saved(folder: RunDir, pid: str, cell: Cell) -> None:
    """What the last click did, where the next one will be made, and the way back to it."""
    state = st.session_state
    run, sha, fid, text, length = state.get("saved", ("", "", "", "", 0))
    if run != folder.run.id or len(folder.decisions().get((sha, fid), ())) != length:  # superseded in another tab
        return
    with st.container(horizontal=True, vertical_alignment="center", key="saved"):
        st.markdown(f":green-badge[:material/check: Saved] {look.md(text)}", width="stretch")
        if (cell.paper.stem, cell.field.id) != (sha, fid):
            where = ("inspect", pid, run, sha, fid, shown()[0])
            # it opens the answer again, to decide anew; it does not undo (the history is append-only)
            link("Go back to it", *where, key="change", type="tertiary", shortcut="Z", icon=":material/arrow_back:")


def unflagged(c: Cell) -> Any:
    return c.answer and c.answer.model_copy(update={"flags": ()})


def visible(text: str) -> str:
    """What is left of a value without spaces, line breaks and characters that have no width: the rest is a change."""
    return "".join(c for c in text if c in PRINTS or not (c.isspace() or c in BLANK or category(c) in ("Cc", "Cf")))


def forget(key: str) -> None:
    for what in ("editing", "value", "codes", "note", "sure", "ask"):
        st.session_state.pop(f"{what}-{key}", None)


def save(folder: RunDir, pid: str, cells: list[Cell], cell: Cell, key: str, do: str, asked: dict[str, Any]) -> None:
    """Store a decision and go on to the next answer of the list."""
    state = st.session_state
    if not asked["initials"].strip():
        state.said = "<b>Not saved.</b> Enter your initials first. They are stored with every decision."
        return
    looked, value = asked.pop("looked"), visible(asked.get("value", cell.value))
    silent = cell.state == "not_reported" and not cell.edited and value.casefold() == "notreported"
    if asked.pop("unchecked") and do != "reject" and (value == visible(cell.value) or silent):
        state[f"ask-{key}"] = True
        state.said = "<b>Not saved.</b> Change the value, or tick that you have checked the source."
        return
    asked["note"] = f"{looked} {asked['note']}".strip()  # what was ticked is on record
    try:
        change = {"paper": cell.paper.stem, "field": cell.field.id, "action": do, **asked}
        with lock:  # the decision is about what was on screen, also if it was changed in another tab
            now = next(c for c in review.cells(folder) if (c.paper, c.field) == (cell.paper, cell.field))
            if now.history != cell.history or unflagged(now) != unflagged(cell):
                raise review.NotAllowed("Someone has changed this answer meanwhile. Look at it again.")
            review.decide(folder, DecisionInput.model_validate(change))
    except (review.NotAllowed, ValidationError) as e:
        why = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
        state.said = f"<b>Not saved.</b> {escape(why)}"
        return
    forget(key)
    state.pop("seen", None)
    keep, test = shown()
    after = next(filter(test, cells[cells.index(cell) + 1 :]), None)
    end = "" if after else " That was the last one in this list."
    state.saved = (
        folder.run.id,
        *(cell.paper.stem, cell.field.id),
        f"{look.name(cell.paper)}, {cell.field.label}: {DONE[do]}.{end}",
        len(cell.history) + 1,
    )
    if after:
        go("inspect", pid, folder.run.id, after.paper.stem, after.field.id, keep)
