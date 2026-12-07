"""The export: live counts of one moment, the extraction details, and the Excel workbook and the CSV files."""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from html import escape
from typing import Any, Literal

import streamlit as st

from . import look, review
from .model import Run
from .review import Cell
from .runner import OLLAMA_URL, ollama_local
from .store import RunDir, lock

Kind = Literal["xlsx", "csv", "audit", "details"]
EXPORTS: dict[Kind, tuple[str, str]] = {
    "xlsx": ("Excel workbook with the decision history", "results.xlsx"),
    "csv": ("Results (CSV)", "results.csv"),
    "audit": ("Decision history (CSV)", "decisions.csv"),
    "details": ("Extraction details (CSV)", "details.csv"),
}


def long_date(at: datetime) -> str:
    """3 December 2026, without %-d (not portable)."""
    return f"{at.day} {at:%B %Y}"


def details(run: Run, snapshot: Sequence[Cell], at: datetime) -> list[tuple[str, str]]:
    """What the extraction and its review were: item and value, in the order shown. It says only what the run and its
    decisions show."""
    n = Counter("edited" if c.edited and c.status == "accepted" else c.status for c in snapshot)
    silent = sum(c.status == "accepted" and not c.edited and c.state == "not_reported" for c in snapshot)
    waiting = sum(c.state == "pending" for c in snapshot)
    who = sorted({d.initials for c in snapshot for d in c.history})
    s = run.settings
    rows = [("Method", look.METHODS[run.method][0]), ("Model", s.chat), ("Provider", look.provider(run))]
    if s.provider == "ollama":
        url = s.ollama_url or OLLAMA_URL
        rows.append(("Server", f"{url} (this computer; no text left the machine)" if ollama_local(url) else url))
    rows += [
        ("Scope", f"{look.plural(len(run.papers), 'paper')} · {look.plural(len(run.fields), 'question')} · {look.plural(len(snapshot), 'answer')}"),  # fmt: skip
        ("Review status",
         f"{n['accepted']} accepted" + (f" ({silent} as not reported)" if silent else "")
         + f" · {n['edited']} edited · {n['rejected']} rejected · {n['unreviewed']} not checked"
         + (f" ({waiting} with no answer yet)" if waiting else "")),  # fmt: skip
        ("Reviewers", ", ".join(who) if who else "no decision recorded"),
        ("Exported", f"{long_date(at)}, {at:%H:%M}"),
    ]
    return rows


def files(folder: RunDir) -> tuple[list[Cell], datetime, list[tuple[str, str]], dict[Kind, tuple[bytes, str]]]:
    """The snapshot, its moment, the extraction details and the files, all of one moment."""
    out: dict[Kind, tuple[bytes, str]] = {}
    with lock:
        snapshot, at = review.cells(folder), datetime.now().astimezone()
        about = details(folder.run, snapshot, at)
        for kind in EXPORTS:
            try:
                out[kind] = (review.table_csv(about) if kind == "details" else review.export(folder, kind, about), "")
            except review.NotAllowed as e:
                out[kind] = (b"", str(e))
    return snapshot, at, about, out


@st.dialog("Export the results", width="medium", on_dismiss="rerun")  # so that its step is not marked any more
def export(folder: RunDir) -> None:
    snapshot, _, about, made = files(folder)
    n = Counter(c.status for c in snapshot)
    st.caption(look.md(look.run_name(folder.run)))
    rows = [
        f"<b>{n['accepted'] + n['edited']} confirmed</b> by a person (accepted or edited): in the column final_value.",
        f"<b>{n['rejected']} rejected</b> and <b>{n['unreviewed']} not checked yet</b>: final_value stays empty.",
    ]
    st.html(look.bullets(rows))
    st.markdown("**Extraction details**")
    st.html("<table class=\"details\">" + "".join(f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in about) + "</table>")  # fmt: skip
    for kind, (label, name) in EXPORTS.items():
        data, why = made[kind]
        if why:
            st.warning(look.md(why))
            continue
        how: dict[str, Any] = {"on_click": "ignore", "width": "stretch", "icon": ":material/download:"}
        st.download_button(label, data, f"{folder.run.id}-{name}", key=f"dl-{kind}", **how)
