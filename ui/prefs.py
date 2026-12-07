"""Settings of the app that outlast a restart, for every project alike: ui.json beside the projects.

`docling`: whether newly uploaded PDFs are parsed with Docling on this computer when the extraction runs. On
unless unticked."""

import json
from typing import Any

from .store import lock, write
from .work import Work

FILE = "ui.json"
DEFAULTS: dict[str, bool] = {"docling": True}


def _saved(w: Work) -> dict[str, Any]:
    try:
        saved = json.loads((w.store.root / FILE).read_text())
    except (OSError, ValueError):  # none yet, or damaged: the defaults
        return {}
    return saved if isinstance(saved, dict) else {}


def get(w: Work, name: str) -> bool:
    value = _saved(w).get(name, DEFAULTS[name])
    return value if isinstance(value, bool) else DEFAULTS[name]


def put(w: Work, name: str, value: bool) -> None:
    with lock:
        write(w.store.root / FILE, json.dumps({**_saved(w), name: value}, indent=1))
