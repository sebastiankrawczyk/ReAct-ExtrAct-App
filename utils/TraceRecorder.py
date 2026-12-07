import json
import os
import threading
import time
from typing import Any, Dict, Optional


class TraceRecorder:
    """Thread-safe JSONL trace, one file per paper: <run_output_dir>/<file_stem>/_trace.jsonl. Each line:
    {ts, event, file_stem, topic, step, payload}. `TraceRecorder(dir).for_file(stem)` records; a recorder without a
    directory or a paper (`TraceRecorder()`: the agent's functions called without a trace) records nothing. Tracing
    never raises."""

    def __init__(self, run_output_dir: Optional[str] = None, file_stem: Optional[str] = None, lock: Optional[Any] = None):  # fmt: skip
        self._base_dir = os.path.abspath(run_output_dir) if run_output_dir else None
        self._file, self._lock = file_stem, lock or threading.Lock()  # one lock per run, shared by its papers

    def for_file(self, file_stem: str) -> "TraceRecorder":
        return TraceRecorder(self._base_dir, file_stem, self._lock)

    def record(self, event: str, payload: Dict[str, Any], topic: Optional[str] = None, step: Optional[str] = None) -> None:  # fmt: skip
        if self._base_dir is None or self._file is None:
            return
        try:
            record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), "event": str(event), "file_stem": str(self._file),
                      "topic": None if topic is None else str(topic), "step": None if step is None else str(step), "payload": payload or {}}  # fmt: skip
            out_dir = os.path.join(self._base_dir, self._file)
            os.makedirs(out_dir, exist_ok=True)
            with self._lock, open(os.path.join(out_dir, "_trace.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass
