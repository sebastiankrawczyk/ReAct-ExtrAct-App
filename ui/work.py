"""What the screens ask for, one `Work` per process: the store, and the runner of backend/ subprocesses."""

import re

from .runner import Runner, sync
from .store import STATE, Store


class Work:
    def __init__(self, store: Store):
        self.store, self.runner = store, Runner(store)

    @property
    def active(self) -> set[str]:
        """The runs whose subprocess is going on now."""
        return {rid for rid in list(self.runner.active) if self.runner.running(rid)}

    def sync(self, pid: str) -> None:
        """backend's new outputs of this project's live runs, turned into what the screens read."""
        for folder in self.store.runs(pid):
            if not folder.run.source:
                sync(folder)

    def add_pdf(self, pid: str, filename: str, data: bytes) -> str:
        """An uploaded PDF, parsed locally with Docling (cached by PDF hash across runs)."""
        from . import prefs  # here: prefs imports this module
        from .runner import docling_ready

        if b"%PDF-" not in data[:1024]:
            raise ValueError(f"{filename} is not a PDF")
        base = re.split(r"[/\\]", filename)[-1]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", re.sub(r"\.pdf$", "", base, flags=re.I)).strip("._-")[:80] or "paper"
        self.store.add_pdf(stem, data)
        if docling_ready() and prefs.get(self, "docling"):
            self.store.set_paper(pid, stem, base, state="ready", error="", pages=0, title="")
        else:
            why = "PDF parsing requires Docling, which is not installed (run: bash setup.sh --with-docling)."
            if docling_ready():
                why = "PDF parsing with Docling is switched off: tick “Parse new PDFs with Docling” and upload the PDF again."
            self.store.set_paper(pid, stem, base, state="error", error=why)
        return stem


def from_env() -> Work:
    return Work(Store(STATE))
