"""Shared helpers for ReAct-ExtrAct: concise-answer call, code-reply parser, parallel runner, and output writer."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterable, List, Tuple

from config.config import INPUT_PATH, PARSE_PATH
from utils import log_error

BASELINE_KEYS = ("query", "question", "answer", "answer_concise", "code", "best_context")


def concise_answer(llm: Any, topic: str, text: str, fallback: str = "") -> str:
    """The 2025 concise-answer call (a list for an enumeration, else one short phrase); `fallback` on an error."""
    prompt = f"""
                Provide a concise answer to the topic using the provided text.

                Topic: {topic}
                Text: {text}

                Requirements:
                - If the topic implies an enumeration (e.g., "list/which/name/keywords/methods/algorithms/etc."), output ONLY a comma-separated list of the items (short words or phrases), no extra words.
                - Otherwise, output ONLY a single short sentence or phrase directly answering the topic.
                - Do not add any prefixes, labels, or explanations.
                - Return just the answer as plain text.
                """.strip()
    try:
        return f"{llm.complete(prompt)!s}".strip()
    except Exception:
        return fallback


def codes_from_reply(raw: str, possible_options: str) -> str:
    """The option codes named in the code call's reply, in reply order, each once. An option is CODE or
    "CODE | DEFINITION"; the reply may name either."""
    alias_to_code: Dict[str, str] = {}
    for part in (p.strip() for p in str(possible_options).split(",")):
        code, _, definition = (x.strip() for x in part.partition("|"))
        if code:
            alias_to_code[code.lower()] = code
        if definition:
            alias_to_code[definition.lower()] = code
    chosen: List[str] = []
    for token in raw.split(","):
        code = alias_to_code.get(token.strip().lower())
        if code and code not in chosen:
            chosen.append(code)
    return ", ".join(chosen)


def has_options(possible_options: str) -> bool:
    return str(possible_options).lower() != "none"


def write_baseline_like(out_dir: str, file: str, results: List[Dict[str, Any]]) -> str:
    """<file>_baseline_like.json: the flat per-question list read by the UI."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{file}_baseline_like.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{k: r.get(k) for k in BASELINE_KEYS} for r in results], f, ensure_ascii=False, indent=2)
    return path


def paper_stems(input_path: str = INPUT_PATH, parse_path: str = PARSE_PATH) -> list[str]:
    """The papers to run, sorted: the PDFs in `input_path`; without any, the cached parses (<stem>.json) in
    `parse_path`. A folder that does not exist has none."""

    def stems(folder: str, ext: str) -> list[str]:
        names = os.listdir(folder) if os.path.isdir(folder) else []
        return sorted(os.path.splitext(f)[0] for f in names if f.lower().endswith(ext))

    return stems(input_path, ".pdf") or stems(parse_path, ".json")


def run_all(fn: Callable[[Any], Any], items: Iterable[Any], workers: int, what: Callable[[Any], str]) -> List[Tuple[Any, Any]]:  # fmt: skip
    """fn(item) for every item, `workers` threads at a time: (item, result) pairs in the order they finish. A failure is
    printed (log_error, `what(item)` naming it) and left out."""
    done: List[Tuple[Any, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fn, x): x for x in items}
        for fut in as_completed(futures):
            try:
                done.append((futures[fut], fut.result()))
            except Exception as e:
                log_error(what(futures[fut]), e)
    return done

