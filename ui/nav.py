"""Where the app is: the address holds the screen, project, extraction, paper, question and filter."""

from typing import Any

import streamlit as st

from .store import RunDir
from .work import Work


def here(key: str) -> str:
    return st.query_params.get(key, "")


def go(view: str, pid: str = "", rid: str = "", sha: str = "", fid: str = "", show: str = "") -> None:
    """`sha`: the paper (its stem); the name of the address's key is UI v3's, so that its links stay the same."""
    where = {"view": view, "pid": pid, "rid": rid, "sha": sha, "fid": fid, "show": show}
    st.query_params.from_dict({k: v for k, v in where.items() if v})


def link(label: str, *where: str, at: Any = st, **look: Any) -> None:
    """A button that leads to another place in the app."""
    at.button(label, on_click=go, args=where, **look)


def current_run(w: Work, pid: str) -> RunDir | None:
    """The extraction in the address, or the newest one that has answers for the most papers."""
    runs = w.store.runs(pid)
    if here("rid"):
        return next((r for r in runs if r.run.id == here("rid")), None)
    return max(runs, key=lambda r: (len(r.run.papers), r.run.created_at), default=None)
