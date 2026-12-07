"""The reviewer's view of a run, shared by the screens and the exports: one cell per paper and question."""

import csv
import io
import json
import re
import unicodedata
from collections.abc import Sequence
from itertools import product
from typing import Annotated, Any, Literal

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from pydantic import StringConstraints, field_validator

from .model import (
    Answer,
    Decision,
    Field,
    PaperRef,
    PaperResult,
    Record,
    now,
    plain_code,
)
from .store import RunDir, lock

ILLEGAL = re.compile(ILLEGAL_CHARACTERS_RE.pattern + "|[￾￿]")  # what a spreadsheet's XML cannot hold
XLSX_CELL = 32_767  # characters; Excel cuts off what is longer
Status = Literal["unreviewed", "accepted", "edited", "rejected"]
DECISION = (  # the columns of the decision history, also when it is empty
    *("paper", "question", "at", "initials", "action", "old_value", "new_value"),
    *("codes", "note", "field_id"),
)
STATUS: dict[str, Status] = {"accept": "accepted", "edit": "edited", "reject": "rejected"}


class Cell(Record):
    paper: PaperRef
    field: Field
    state: Literal["pending", "reported", "not_reported", "error"]
    answer: Answer | None  # what the method produced; never changed
    value: str  # what counts now: the model's answer until a reviewer decides
    codes: tuple[str, ...]
    status: Status
    edited: bool  # the value is a reviewer's, also when someone later accepted it
    history: tuple[Decision, ...]
    added: tuple[str, ...] = ()  # codes that reviewers of this run added to this question (inductive coding)


class NotAllowed(ValueError):
    pass


def cells(folder: RunDir, results: dict[str, PaperResult] | None = None) -> list[Cell]:
    """Every paper x question of the frozen run, in order, whether or not there is a result yet."""
    answers = {(r.stem, a.field_id): a for r in (results or folder.results()).values() for a in r.answers}
    decisions = folder.decisions()
    added = {
        f.id: _added(f, [d for (_, i), ds in decisions.items() if i == f.id for d in ds]) for f in folder.run.fields
    }
    keys = [(p, f, (p.stem, f.id)) for p, f in product(folder.run.papers, folder.run.fields)]
    return [_cell(p, f, answers.get(key), decisions.get(key, ()), added[f.id]) for p, f, key in keys]


def _added(field: Field, history: Sequence[Decision]) -> tuple[str, ...]:
    """The codes in these decisions that the question's own list does not have, in the order they were made."""
    made = sorted(history, key=lambda d: d.at)
    return tuple(dict.fromkeys(c for d in made for c in d.codes if not field.code(c)))


def _cell(paper: PaperRef, field: Field, answer: Answer | None, history: Sequence[Decision], added: tuple[str, ...]):
    last, edited = history[-1] if history else None, False
    for d in history:
        edited = d.action == "edit" or (d.action == "accept" and edited)
    value = last.new if last else answer.concise if answer else ""
    codes = last.codes if last else answer.codes if answer else ()
    status = STATUS[last.action] if last else "unreviewed"
    about = {"state": answer.status if answer else "pending", "status": status, "edited": edited, "added": added}
    return Cell(paper=paper, field=field, answer=answer, value=value, codes=codes, history=tuple(history), **about)


class DecisionInput(Record):
    paper: str
    field: str
    action: Literal["accept", "edit", "reject"]
    initials: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8)]
    value: Annotated[str, StringConstraints(strip_whitespace=True, max_length=8000)] = ""
    codes: tuple[str, ...] = ()
    new_codes: tuple[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)], ...] = ()
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""

    @field_validator("initials", "value", "note", "new_codes")
    @classmethod
    def _printable(cls, text: str | tuple[str, ...]) -> str | tuple[str, ...]:
        if any(ILLEGAL.search(x) for x in ([text] if isinstance(text, str) else text)):
            raise ValueError("contains a control character, which a spreadsheet cannot hold")
        return text


def decide(folder: RunDir, change: DecisionInput) -> Cell:
    """Append one decision. Accept takes what is shown; after a rejection it restores the model's answer."""
    with lock:  # so that `old` is what the decision before this one left, whoever made it
        old = {(c.paper.stem, c.field.id): c for c in cells(folder)}[change.paper, change.field]
        new, codes = _outcome(old, change)
        asked = change.model_dump(include={"paper", "initials", "action", "note"})
        decision = Decision(field_id=change.field, at=now(), old=old.value, new=new, codes=codes, **asked)
        folder.decide(decision)
    added = tuple(dict.fromkeys((*old.added, *_added(old.field, [decision]))))
    return _cell(old.paper, old.field, old.answer, (*old.history, decision), added)


def _outcome(cell: Cell, change: DecisionInput) -> tuple[str, tuple[str, ...]]:
    """The value and codes after the decision."""
    if cell.answer is None:
        raise NotAllowed("There is no answer to decide on yet")
    if change.action == "reject":
        return "", ()
    if change.action == "accept":
        if cell.state == "error" and not cell.edited:
            raise NotAllowed("An extraction error cannot be accepted. Enter the value instead.")
        restored = cell.answer if cell.status == "rejected" else None
        return (restored.concise, restored.codes) if restored else (cell.value, cell.codes)
    if not change.value:
        raise NotAllowed("Enter a value, or reject the answer")
    known = {plain_code(c): c for c in cell.added}
    codes = [cell.field.code(c) or known.get(plain_code(c)) for c in change.codes]
    if None in codes:
        raise NotAllowed("One of the codes is not in the list of allowed answers")
    for c in change.new_codes:
        if ";" in c or "," in c:
            raise NotAllowed("A code cannot contain a comma or a semicolon, because codes are separated by them")
        codes.append(cell.field.code(c) or known.setdefault(plain_code(c), c))
    return change.value, tuple(dict.fromkeys(c for c in codes if c))


def table_csv(rows: Sequence[tuple[str, str]]) -> bytes:
    """Item and value rows (the extraction details) as a CSV file."""
    return _csv([{"item": k, "value": v} for k, v in rows], ("item", "value"))


def export(folder: RunDir, kind: Literal["csv", "xlsx", "audit"], about: Sequence[tuple[str, str]] = ()) -> bytes:
    snapshot = cells(folder)
    results = [] if kind == "audit" else [_result_row(folder, c) for c in snapshot]
    decisions = [] if kind == "csv" else [_decision_row(c, d) for c in snapshot for d in c.history]
    columns = list(results[0]) if results else []
    if kind == "csv":
        return _csv(results, columns)
    if kind == "audit":
        return _csv(decisions, DECISION)
    notes = {"paper": progress(snapshot)}
    sheets = {"Results": (columns, results), "Decisions": (DECISION, decisions)}
    if about:
        sheets["Details"] = (("item", "value"), [{"item": k, "value": v} for k, v in about])
    return _xlsx(sheets, notes)


def progress(snapshot: Sequence[Cell]) -> str:
    """How far the review is."""
    reviewed = sum(c.status != "unreviewed" for c in snapshot)
    return f"Reviewed {reviewed} of {len(snapshot)}."


def _result_row(folder: RunDir, c: Cell) -> dict[str, Any]:
    run, a, last = folder.run, c.answer, c.history[-1] if c.history else None
    passages = a.passages if a else ()
    return {
        "paper": c.paper.stem,
        "field": c.field.id,
        "question": c.field.question,
        "value": clean(c.value),
        "final_value": "" if c.status == "unreviewed" else clean(c.value),  # empty after a rejection
        "codes": "; ".join(c.codes),
        "review_status": c.status + (" (edited earlier)" if c.edited and c.status == "accepted" else ""),
        "reviewed_by": last.initials if last else "",
        "reviewed_at": last.at.isoformat(timespec="seconds") if last else "",
        "note": last.note if last else "",
        "model_status": c.state,
        "model_answer": clean(a.answer) if a else "",
        "model_value": clean(a.concise) if a else "",
        "model_codes": "; ".join(a.codes) if a else "",
        "flags": "; ".join(a.flags) if a else "",
        "best_context": clean(json.dumps([{"section": p.section, "page": p.page, "text": p.text[:1500]} for p in passages], ensure_ascii=False)),
        "pages": "; ".join(dict.fromkeys(str(p.page) for p in passages if p.page)),
        "error": a.error if a else "",
        "method": run.method,
        "model": run.settings.chat,
        "embedding": run.settings.embed,
        "run_id": run.id,
        "exported_at": now().isoformat(timespec="seconds"),
    }


def clean(text: str) -> str:
    """What the model or the parse wrote, without the characters a spreadsheet cannot hold."""
    return ILLEGAL.sub("", text)


def _decision_row(c: Cell, d: Decision) -> dict[str, Any]:
    what = (d.at.isoformat(timespec="seconds"), d.initials, d.action, d.old, d.new, "; ".join(d.codes), d.note)
    row = (c.paper.stem, c.field.question, *what, c.field.id)
    return dict(zip(DECISION, row, strict=True))


def _csv(rows: list[dict[str, Any]], columns: Sequence[str]) -> bytes:
    """With a BOM so that Excel reads UTF-8, and with formula-like text made harmless."""

    def safe(v: Any) -> Any:
        risky = isinstance(v, str) and (v[:1] in "\t\r\n" or unicodedata.normalize("NFKC", v.lstrip())[:1] in "=+-@")
        return f"'{v}" if v and risky else v

    out = io.StringIO()
    writer = csv.DictWriter(out, columns)
    writer.writeheader()
    writer.writerows({k: safe(v) for k, v in row.items()} for row in rows)
    return out.getvalue().encode("utf-8-sig")


def _xlsx(sheets: dict[str, tuple[Sequence[str], list[dict[str, Any]]]], notes: dict[str, str]) -> bytes:
    """Sheet name -> columns and rows. The notes are a row above the header of the first sheet."""
    book, out = Workbook(), io.BytesIO()
    book.remove(book.worksheets[0])
    for name, (columns, rows) in sheets.items():
        sheet, above = book.create_sheet(name), [] if book.worksheets[1:] else [notes]
        table = [*above, dict(zip(columns, columns, strict=True)), *rows]
        for r, row in enumerate(table, 1):
            for n, column in enumerate(columns, 1):
                v = row.get(column)
                if isinstance(v, str) and (len(v) > XLSX_CELL or ILLEGAL.search(v)):
                    where = f"{name}, row {r}, column {column}"
                    raise NotAllowed(f"Excel cannot hold this text without changing it ({where}). Export CSV instead.")
                cell = sheet.cell(r, n, v)
                if isinstance(v, str):
                    cell.data_type = "s"  # never a formula
        sheet.freeze_panes = f"A{len(above) + 2}"
    book.save(out)
    return out.getvalue()
