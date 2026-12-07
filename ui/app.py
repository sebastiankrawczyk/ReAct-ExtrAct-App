"""The app: the sidebar (the five steps, the OpenRouter key), and which screen is open.

Where we are is in the address (project, run, paper, question, filter), so that a screen can be reloaded or bookmarked.
"""

from pathlib import Path

import streamlit as st

from . import inspector, look, results, setup
from .auth import key_block, oauth_callback
from .nav import current_run, go, here
from .work import Work, from_env

SCREENS = {"setup": setup.show, "results": results.show, "inspect": inspector.show}
STEPS = ("Upload PDFs", "Define extraction fields", "Run", "Inspect extraction", "Export")


@st.cache_resource(show_spinner=False)
def work() -> Work:
    return from_env()


def sidebar(w: Work, pid: str) -> None:
    st.image(Path(__file__).with_name("logo.png"), width=176)
    projects = {p.id: p for p in w.store.projects()}
    names = look.distinct({"": "New project", **{i: p.name for i, p in projects.items()}})
    if pid not in names:
        pid = ""
    chosen = st.selectbox("Project", names, [*names].index(pid), names.__getitem__, key=f"project-{pid}")
    if chosen != pid:
        look_at = "results" if chosen and w.store.runs(chosen) else "setup"
        go(look_at, chosen)
        st.rerun()
    path(w, pid)
    key_block()


def path(w: Work, pid: str) -> None:
    """The way through the work: what is done, where we are, what comes next. Every step opens; none has to be taken."""
    p = w.store.project(pid) if pid else None
    run = current_run(w, pid) if pid else None
    made = [ds[-1].action for ds in run.decisions().values() if ds] if run else []
    every = len(run.run.papers) * len(run.run.fields) if run else 0
    active = next((r.run.id for r in (w.store.runs(pid) if p else []) if r.run.id in w.active), "")
    ended = bool(run) and (not active or len(w.store.runs(pid)) > 1)
    done = [bool(p and p.papers), bool(p and p.fields), ended, bool(every) and len(made) >= every, False]
    was, asked = st.session_state.get("step", ("", 0))
    first = min(done.index(False), 2)
    at = 2 if here("show") == "progress" else asked if was == pid and asked < 3 else first
    if here("view") not in ("", "setup"):
        at = 4 if st.session_state.get("export") else 3
    with st.container(key="steps"):
        for n, (text, ok) in enumerate(zip(STEPS, done, strict=True)):
            off = n > 2 and not run
            sign = "✓" if ok else n + 1
            label = f"**{sign}** {text}"
            to = ("setup", pid) if n < 3 else ("results", pid, run.run.id if run else "")
            if n == 4 and here("view") == "results":
                to = (*to, "", "", here("show"))  # the export opens over the list one is in
            if n == 2 and active:
                to = ("setup", pid, active, "", "", "progress")
            how = {"type": "primary" if n == at else "secondary", "disabled": off, "width": "stretch"}
            st.button(label, key=f"step-{n}", on_click=step, args=(n, pid, to), **how)


def step(n: int, pid: str, to: tuple[str, ...]) -> None:
    st.session_state.update(step=(pid, n), export=n == 4)
    go(*to)


def main() -> None:
    st.set_page_config("ReAct-ExtrAct", Path(__file__).with_name("logo.png"), "wide")
    look.style()
    oauth_callback()  # before the address is read: it takes ?code and ?state out of it
    st.session_state.initials = st.session_state.get("initials", "")  # Streamlit drops what is not on screen
    for draft in [k for k in st.session_state if str(k).startswith(("value-", "codes-", "note-"))]:
        st.session_state[draft] = st.session_state[draft]  # an answer that is being edited, when another screen is open
    w = work()
    projects = w.store.projects()
    pid, view = here("pid"), here("view")
    if not any(p.id == pid for p in projects):
        pid, view = "", "setup"
    elif view not in SCREENS:
        view = "results"
    with st.sidebar:
        sidebar(w, pid)
    SCREENS[view](w, pid)
