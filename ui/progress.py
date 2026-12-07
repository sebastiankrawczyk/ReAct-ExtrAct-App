"""An extraction while it runs: which papers have finished, the run log (redacted), and what is there."""

from html import escape

import streamlit as st

from . import look
from .nav import current_run, link
from .runner import elapsed, sync
from .work import Work


def progress(w: Work, pid: str, rid: str) -> None:
    folder = current_run(w, pid)
    if not folder:
        return look.empty("No such extraction here", "Choose one on the results dashboard.")
    running = w.runner.running(rid)

    @st.fragment(run_every=1.0 if running else None)
    def watched() -> None:
        if running and not w.runner.running(rid):
            st.rerun()
        if not folder.run.source:
            sync(folder)
        made, r = folder.results(), folder.run
        counts, usage = folder.counts(made), folder.usage(made)
        done = counts["total"] - counts["pending"]
        state = "in progress" if running else "interrupted" if counts["pending"] else "finished"
        st.title(f"Extraction {state}", anchor=False)
        st.caption(look.md(look.run_name(r)) + f" · {look.md(look.provider(r))} · {look.md(r.settings.chat)} · {look.md(r.settings.embed)}")
        st.html(f'<div class="bar"><div style="width:{100 * done / max(1, counts["total"]):.0f}%"></div></div>')
        ended = ", ".join(f"{counts[k]} {k.replace('_', ' ')}" for k in ("reported", "not_reported", "error"))
        st.markdown(f"**{done} of {counts['total']}** answers: {ended}")
        took = f"{elapsed(folder):.0f} s" if running else f"{usage.seconds:.0f} s" if usage.seconds else ""
        if took:
            st.caption(took)
        head = "".join(f"<th>{escape(f.label)}</th>" for f in r.fields)
        rows = []
        for x in r.papers:
            ended_ = {a.field_id: a.status.replace("_", " ") for a in made[x.stem].answers} if x.stem in made else {}
            cells = "".join(
                f'<td class="{"ok" if ended_ else "on" if running else ""}">{escape(ended_.get(f.id) or ("Working" if running else "Waiting"))}</td>'  # fmt: skip
                for f in r.fields
            )
            rows.append(f"<tr><th>{escape(look.name(x))}</th>{cells}</tr>")
        st.html(f'<table class="progress"><thead><tr><th>Paper</th>{head}</tr></thead>{"".join(rows)}</table>')
        log = w.runner.log(folder)
        if log:
            with st.expander("Run log", expanded=running):
                st.code(log, language=None)

    watched()
    code = w.runner.exit_code(rid)
    if not running and code not in (None, 0):
        st.warning(f"The extraction stopped unexpectedly (exit code {code}). See the run log above.")
    with st.container(horizontal=True):
        if running:
            if st.button("Stop the extraction"):
                w.runner.stop(rid)
                st.rerun()
            return
        link("Open the results", "results", pid, rid, type="primary")
