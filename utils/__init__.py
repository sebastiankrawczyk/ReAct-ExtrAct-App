import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Hashable, Iterable, List

# ReAct-ExtrAct's LLM calls in flight in the whole process; at least one
llm_slot = threading.BoundedSemaphore(max(1, int(os.getenv("GLOBAL_MAX_WORKERS", "8"))))
_MEMO_LOCK = threading.Lock()
_MEMOS: Dict[int, Dict[Hashable, Any]] = {}  # id(owner) -> {key: value}; an entry goes when its owner is collected


def log_error(where: str, exc: BaseException) -> None:
    """Print an error the 2025 code swallowed (B12); it is still not raised."""
    print(f"[error] {where}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)


def ordered_map(fn: Callable[[Any], Any], items: Iterable[Any], workers: int) -> List[Any]:
    """[fn(x) for x in items], in the items' order. More than one worker and item: in a thread pool; else inline,
    in the calling thread, call for call as a plain loop (so a serial run is unchanged). The first error is raised."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def memo_get(owner: Any, key: Hashable) -> Any:
    """What memo_put(owner, key, ...) stored, else None. E.g. one LLM reply per (llm, prompt): the caller still makes
    the call itself, so the calling functions a trace records stay the same."""
    with _MEMO_LOCK:
        return _MEMOS.get(id(owner), {}).get(key)


def memo_put(owner: Any, key: Hashable, value: Any) -> Any:
    """Remember `value` for (owner, key) and return it. The memo is dropped when `owner` is collected, before its id
    can be reused (CPython runs weakref callbacks before freeing the object), so a later object never sees it.
    Unbounded per owner: fine for a batch run, not for a long-lived service. Check-then-act: two threads asking at once
    may both call (the parallel stages of ReAct-ExtrAct can); the later reply is kept."""
    with _MEMO_LOCK:
        if id(owner) not in _MEMOS:
            try:
                weakref.finalize(owner, _MEMOS.pop, id(owner), None)
            except TypeError:  # not weak-referenceable: no memo
                return value
            _MEMOS[id(owner)] = {}
        _MEMOS[id(owner)][key] = value
    return value
