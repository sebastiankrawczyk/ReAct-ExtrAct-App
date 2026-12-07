import hashlib
import re
from typing import Dict, Optional

from llama_index.core import Settings

from utils import llm_slot, log_error, memo_get, memo_put, ordered_map

TREE_HEADER = "# Section Tree"  # the first line of section_tree.md (utils/docling_index.py), not a heading
_PAGE = re.compile(r"\s*\(page \d+\)$")
_HEADER, _BULLET, _SPACES, _NON_WORD = re.compile(r"^\s*#+\s*"), re.compile(r"^\s*[-*•]\s*"), re.compile(r"\s+"), re.compile(r"[^a-z ]+")  # fmt: skip
# keyword (part of the heading) -> category, the first match in this order wins
ALIASES = {"method": "methods", "methodology": "methods", "materials and methods": "methods", "experimental": "experiments",
           "experiment": "experiments", "evaluation": "evaluation", "result": "results", "approach": "approach",
           "dataset": "dataset", "data set": "dataset", "data": "data", "introduction": "introduction",
           "background": "background", "conclusion": "conclusion", "discussion": "discussion", "analysis": "analysis",
           "related work": "related work", "reference": "references", "bibliograph": "references",
           "acknowledg": "acknowledgments", "appendix": "appendix"}  # fmt: skip
CATEGORIES = frozenset(ALIASES.values())


def _strip_heading_markers(line: str) -> str:
    text = _BULLET.sub("", _HEADER.sub("", str(line or "").strip()))  # markdown header, then bullet
    return text.strip(" #\t\r\n")


def _normalize_name(name: str) -> str:
    return _SPACES.sub(" ", (name or "").strip().lower())


def heading_key(heading: str) -> str:
    """A heading as a lookup key: without markers, without section_tree.md's trailing " (page N)", lower case."""
    return _PAGE.sub("", _normalize_name(_strip_heading_markers(heading)))


class SectionClassifier:
    """Section heading → canonical category (CATEGORIES). A keyword rule (ALIASES) first; a heading no keyword matches
    is classified by the execution model (Settings.llm, F10)."""

    def __init__(self, use_llm_fallback: bool = True):
        self.use_llm_fallback = use_llm_fallback

    @staticmethod
    def _rule_category(heading_norm: str) -> Optional[str]:
        return next((cat for key, cat in ALIASES.items() if key in heading_norm), None)

    def _llm_category(self, heading: str) -> Optional[str]:
        if not self.use_llm_fallback or getattr(Settings, "llm", None) is None:
            return None
        prompt = f"""
        You map a section heading to one canonical category from this set:
        [methods, experiments, results, evaluation, approach, dataset, data, introduction, background, conclusion,
         discussion, analysis, related work, references, acknowledgments, appendix].

        Heading: {heading}

        Respond with ONLY the category word from the set. If unsure, choose the closest.
        """.strip()
        try:  # a heading is asked once per model (the same headings recur across papers)
            key, llm = ("section-category", hashlib.sha256(prompt.encode("utf-8")).digest()), Settings.llm
            raw = memo_get(llm, key)
            if raw is None:
                with llm_slot:
                    raw = memo_put(llm, key, f"{llm.complete(prompt)!s}")
            raw = _NON_WORD.split(raw.strip().lower().strip("` "))[0].strip()  # the first word-like part
            return raw if raw in CATEGORIES else None
        except Exception as e:
            log_error(f"section category {heading[:60]!r}", e)
            return None

    def _classify(self, h: str) -> Dict[str, str]:
        """h: a heading without its markers."""
        return {"raw": h, "category": self._rule_category(_normalize_name(h)) or self._llm_category(h) or "analysis"}

    def classify_tree_file(self, path: str, workers: int = 1) -> Dict[str, Dict[str, str]]:
        """section_tree.md → {normalized heading line: {raw, category}}; one entry per non-empty line but the header,
        in the file's order. Each distinct heading is classified once, `workers` at a time (the model calls under
        llm_slot)."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                heads = [_strip_heading_markers(line) for line in f if line.strip() and line.strip() != TREE_HEADER]
        except Exception:
            return {}
        distinct = list(dict.fromkeys(heads))  # first-seen order: a serial run asks the model in the 2025 order
        items = dict(zip(distinct, ordered_map(self._classify, distinct, workers)))
        out: Dict[str, Dict[str, str]] = {}
        for h in heads:
            out[_normalize_name(h) or h] = items[h]
        return out
