"""ReAct-ExtrAct: a plan (paper gist, section hints, topic groups, sub-queries); per field a ReAct pass scored by a
deterministic confidence (one expansion below 0.75); per group up to two meetings that ask for follow-up searches; up
to two rounds of a global consistency check between fields; then the concise answer, the option codes, and
best_context. One paper:

    INPUT_PATH=./input python backend/main_react_extract.py --file paper1
"""

import argparse
import functools
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_index.core import Settings

from backend.common import codes_from_reply, concise_answer, has_options, paper_stems, run_all, write_baseline_like
from config.config import CONCURRENCY, EMBEDDING_MODEL, INPUT_PATH, OUTPUT_PATH, PARSE_PATH, STORAGE_PATH
from config.queries import QUERIES
from utils import llm_slot, log_error, models, ordered_map
from utils.docling_index import DoclingQueryEngineCreator
from utils.react_agent_utils import PLANNER_HEURISTICS, ToolLibrary, _synthesize_answer
from utils.SectionClassifier import SectionClassifier, heading_key
from utils.TokenTracker import TokenTracker
from utils.TraceRecorder import TraceRecorder

GROUP_MAX_WORKERS = int(os.getenv("GROUP_MAX_WORKERS", "2"))  # groups of one paper in parallel
# fields of one group in parallel; also the headings, the follow-ups of a meeting or a consistency round, and
# the final per-field calls. 1 runs every stage serially.
TOPIC_MAX_WORKERS = int(os.getenv("TOPIC_MAX_WORKERS", "4"))
# llm_slot (utils): at most GLOBAL_MAX_WORKERS (8) LLM calls in flight in the whole process
LLM_KWARGS = {"temperature": 0.0, "additional_kwargs": {"seed": 7}}  # B12 (2025 set neither)
THRESHOLD = 0.75  # confidence below it: one expansion; below it in a meeting: a follow-up is enforced
POOL = 10  # the answer prompt shows at most ten chunks (_synthesize_answer); B9: a field keeps all ten as evidence
NO_TRACE = TraceRecorder()  # records nothing


# ---------------------------------------------
# A. Sections: heading -> category, references filtered out
# ---------------------------------------------

def _index_file(file_stem: str, name: str) -> str:
    """raw_markdown.md or section_tree.md of the paper's index (utils/docling_index.py)."""
    try:
        with open(os.path.join(STORAGE_PATH, f"{file_stem}_vector_index", name), "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _normalize(s: str) -> str:
    return (s or "").strip().lower()


def _normalize_category_name(name: str) -> str:
    """Singular -> the classifier's plural (method -> methods)."""
    n = _normalize(name)
    return {"method": "methods", "experiment": "experiments", "result": "results"}.get(n, n)


REFERENCE_LIKE = ["related work", "reference", "references", "bibliograph", "acknowledg", "appendix", "keyword", "index term", "subject descriptor"]  # fmt: skip


def _is_reference_like(section_text: str, section_category: Optional[str], section_path: str = "") -> bool:
    """Fix 3: the whole heading path is checked, so a subsection of Related Work is reference-like too."""
    return any(k in _normalize(s) for s in (section_text, section_category or "", section_path) for k in REFERENCE_LIKE)


def _filter_non_reference(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in results or [] if not _is_reference_like(r.get("section") or "", r.get("section_category"), r.get("section_path") or "")]  # fmt: skip


def _build_section_category_map(file_stem: str) -> Dict[str, Dict[str, str]]:
    """Normalized heading -> {raw, category}, from section_tree.md (TOPIC_MAX_WORKERS headings at a time)."""
    path = os.path.join(STORAGE_PATH, f"{file_stem}_vector_index", "section_tree.md")
    return SectionClassifier(use_llm_fallback=True).classify_tree_file(path, workers=TOPIC_MAX_WORKERS)


KEYWORD_CATEGORIES = [("method", "methods"), ("experiment", "experiments"), ("result", "results"), ("evaluation", "evaluation"),
                      ("dataset", "dataset"), ("data set", "dataset"), ("data", "data"), ("related work", "related work"),
                      ("reference", "references"), ("bibliograph", "references"), ("acknowledg", "acknowledgments"), ("appendix", "appendix")]  # fmt: skip


def _keyed(heading_map: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    """The heading map keyed by heading_key (made once per paper, not per chunk)."""
    return {heading_key(k): v for k, v in heading_map.items()}


def _map_section_to_category(section_text: str, heading_map: Dict[str, Dict[str, str]], keyed: Optional[Dict[str, Dict[str, str]]] = None) -> Optional[str]:  # fmt: skip
    """The exact heading first, then a heading containing it (or contained), then keywords. Fix 2: both sides are
    compared as heading_key (markers and section_tree.md's " (page N)" removed); 2025 compared "posts" with
    "posts (page 2)", so no heading ever matched exactly. `keyed`: _keyed(heading_map), if made already."""
    sec = heading_key(section_text)
    if not sec:
        return None
    keyed = _keyed(heading_map) if keyed is None else keyed
    if sec in keyed:
        return keyed[sec].get("category")
    for k, v in keyed.items():
        if k and (k in sec or sec in k):
            return v.get("category")
    return next((cat for kw, cat in KEYWORD_CATEGORIES if kw in sec), None)


def _json_object(raw: str) -> Dict[str, Any]:
    """The JSON object in a model reply (from its first '{' to its last '}')."""
    s, e = raw.find("{"), raw.rfind("}")
    data = json.loads(raw[s : e + 1] if s != -1 and e > s else raw)
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


# ---------------------------------------------
# B. Planner (priority, section hints, groups, sub-queries)
# ---------------------------------------------

def _extract_gist(llm, raw_md_text: str) -> str:
    sample = raw_md_text[:18000]
    prompt = f"""
        You are given a research paper's markdown content (may be partial).
        Write a concise, high-level summary (3-6 sentences) covering problem, approach, and key findings.
        Output only a single paragraph, no headings.

        Paper (subset):
        {sample}
    """.strip()
    try:
        with llm_slot:
            return f"{llm.complete(prompt)!s}".strip()
    except Exception as e:
        print(f"[llm-error] gist failed: {e}")
        return " ".join((sample or "").splitlines()[:5])[:600]  # the first lines of the paper


def _plan_topics_enhanced(llm, file_stem: str, topics: List[str]) -> Dict[str, Any]:
    section_tree = _index_file(file_stem, "section_tree.md")
    gist = _extract_gist(llm, _index_file(file_stem, "raw_markdown.md"))

    prompt = f"""
    {PLANNER_HEURISTICS}

    You must plan the extraction with an explicit strategy:
    - Choose a priority order of topics to look into first based on likely availability in Methods/Experiments/Results.
    - Choose topics to avoid (e.g., vague, redundant, or likely only in Related Work/References).
    - Group topics that are tightly interdependent so they can run concurrently. Groups should be disjoint.
    - Keep groups small (2-5 topics) and logical

    Paper gist:
    {gist}

    Section tree (subset):
    {section_tree[:2000]}

    Target fields (topics):
    {json.dumps(topics, ensure_ascii=False)}

    Return ONLY strict JSON with keys:
    {{
      "order": [string],
      "prefer": [lowercase section hints],
      "avoid_sections": [lowercase section hints],
      "avoid_topics": [string],
      "groups": [[string]],
      "queries_by_topic": {{ topic: [subquery strings] }}
    }}
    """.strip()

    raw = None
    try:
        with llm_slot:
            raw = f"{llm.complete(prompt)!s}".strip()
        data = _json_object(raw)
    except Exception as e:
        if raw is None:  # the call failed (a reply that is not JSON is no error: an empty plan)
            print(f"[llm-error] planner failed: {e}")
        data = {}

    qbt = data.get("queries_by_topic") if isinstance(data.get("queries_by_topic"), dict) else {}
    queries_by_topic: Dict[str, List[str]] = {}
    for t in topics:  # the sub-queries of every field (at least the field itself), each once
        arr = qbt.get(t) if isinstance(qbt.get(t), list) else []
        queries_by_topic[t] = list(dict.fromkeys(str(q) for q in arr or [t]))
    return {
        "gist": gist,
        "guide": {
            "prefer": data.get("prefer") or ["method", "approach", "experiment", "result", "evaluation", "dataset", "conclusion"],
            "avoid": data.get("avoid_sections") or ["related work", "references", "acknowledgment", "appendix", "bibliograph"],
        },
        "order": data.get("order") if isinstance(data.get("order"), list) else list(topics),
        "groups": data.get("groups") if isinstance(data.get("groups"), list) else [],
        "queries_by_topic": queries_by_topic,
    }


def _field_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _match_field(item: Any, topics: List[str]) -> Optional[str]:
    """The field a planner string stands for: the same text, the same words, or (unambiguously) most of its words."""
    if not isinstance(item, str):
        return None
    if item in topics:
        return item
    key = _field_key(item)
    same = next((t for t in topics if _field_key(t) == key), None)
    if same is not None:
        return same
    words = set(key.split())
    scored = sorted(((len(words & tw) / len(words | tw), t) for t in topics if words and (tw := set(_field_key(t).split()))), reverse=True)  # fmt: skip
    if scored and scored[0][0] >= 0.5 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1]
    return None


def _map_plan_to_fields(plan: Dict[str, Any], topics: List[str]) -> List[str]:
    """B3: the plan's order and groups with reworded fields mapped back; every field the plan left out is appended to
    the order (in the fields' own order). Returns the fields to run. (queries_by_topic is keyed by the fields already.)"""
    order: List[str] = []
    for item in plan.get("order") or []:
        t = _match_field(item, topics)
        if t and t not in order:
            order.append(t)
    order += [t for t in topics if t not in order]
    groups = [list(dict.fromkeys(m for m in (_match_field(x, topics) for x in g) if m)) for g in plan.get("groups") or [] if isinstance(g, list)]  # fmt: skip
    plan["order"], plan["groups"] = order, [g for g in groups if g]
    return order


# ---------------------------------------------
# C. Grouped agent execution
# ---------------------------------------------

def _chunk_key(r: Dict[str, Any]) -> Tuple[str, Any]:
    """A chunk's identity: its node id, else its first 200 characters."""
    nid = r.get("node_id")
    return ("id", nid) if nid is not None else ("text", (r.get("text") or "")[:200].strip().lower())


def _uniq_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each chunk once (the first)."""
    seen, out = set(), []
    for r in results:
        if (k := _chunk_key(r)) not in seen:
            seen.add(k)
            out.append(r)
    return out


def _pool(prev: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A follow-up's chunks: the field's evidence, then the new ones. B9: the evidence is cut from its end (its
    lowest-ranked chunks) so that every new chunk still fits in the ten the prompt shows."""
    seen = {_chunk_key(r) for r in prev}
    fresh = [r for r in _uniq_results(new) if _chunk_key(r) not in seen]
    return _uniq_results(prev[: max(0, POOL - len(fresh))] + fresh)


def _deterministic_confidence(answer: str, evidence: List[Dict[str, Any]], prefer_hints: List[str], avoid_hints: List[str]) -> Tuple[float, str]:  # fmt: skip
    """0.5 + 0.4 x (strong share) - 0.1 x (weak share), at most 0.95; an empty answer 0.2. Per chunk (the first eight,
    each weighted by its word count, at most 120): signal = 0.5 x section (+1 preferred, -1 avoided) + 0.35 x retrieval
    score (relative to the best) + 0.15 x share of the answer's words in it; a signal >= 0 is strong, else weak."""
    if not (answer or "").strip():
        return 0.2, "empty answer → 0.2"
    prefer_cats = [_normalize_category_name(h) for h in (prefer_hints or [])]
    avoid_cats = [_normalize_category_name(h) for h in (avoid_hints or [])]
    ans_tokens = {t for t in str(answer).lower().split() if len(t) > 2}
    max_score = max((float(r.get("score") or 0.0) for r in evidence or []), default=0.0)

    total_cap_tokens = strong_weight = weak_weight = 0.0
    for r in (evidence or [])[:8]:
        txt = str(r.get("text") or "")
        tokens = min(120, max(1, len(txt.split())))
        total_cap_tokens += tokens
        sec_cat = _normalize_category_name(r.get("section_category") or "")
        sec_txt = _normalize(r.get("section") or "")
        is_preferred = bool(sec_cat and any(pc in sec_cat for pc in prefer_cats)) or any(ph in sec_txt for ph in prefer_cats)
        is_avoided = bool(sec_cat and any(ac in sec_cat for ac in avoid_cats)) or any(ah in sec_txt for ah in avoid_cats)
        rnorm = (float(r.get("score") or 0.0) / max_score) if max_score > 0 else 0.0
        ev_tokens = {t for t in txt.lower().split() if len(t) > 2}
        overlap_ans = len(ans_tokens & ev_tokens) / max(1.0, float(len(ans_tokens))) if ans_tokens else 0.0
        signal = 0.50 * ((1.0 if is_preferred else 0.0) - (1.0 if is_avoided else 0.0)) + 0.35 * rnorm + 0.15 * overlap_ans
        if signal >= 0:
            strong_weight += tokens * signal
        else:
            weak_weight += tokens * (-signal)

    denom = max(1.0, strong_weight + weak_weight)
    frac_strong = min(1.0, strong_weight / denom)
    frac_weak = min(1.0, weak_weight / denom)
    score = max(0.0, min(0.95, 0.5 + 0.4 * frac_strong - 0.1 * frac_weak))
    log = (
        f"conf=0.5+0.4*{frac_strong:.2f}-0.1*{frac_weak:.2f}→{score:.2f} "
        f"[cap_tokens={int(total_cap_tokens)}, strong_w={strong_weight:.1f}, weak_w={weak_weight:.1f}]"
    )
    return score, log


def _excerpts(results: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Trace only: each chunk's node id (full text: the index's docstore.json), page, section and a 300-char excerpt."""
    keys = ("node_id", "page", "score", "section", "section_path", "section_category")
    return [{**{k: r.get(k) for k in keys}, "excerpt": (r.get("text") or "")[:300]} for r in results[:n]]


def _shown(merged_all: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Trace only: the chunks an answer prompt showed."""
    return _excerpts(_filter_non_reference(merged_all), POOL)


def _trace_ans(result: Dict[str, Any]) -> Dict[str, Any]:
    return {"answer": result["answer"], "confidence": result["confidence"], "confidence_log": result["confidence_log"]}


def _answer(topic: str, merged_all: List[Dict[str, Any]], prefer: List[str], avoid: List[str]) -> Dict[str, Any]:
    """One answer from the chunks (references filtered out), and its confidence over the unfiltered ones (so that a
    reference-heavy pool scores low). B9: the evidence kept is every chunk the answer saw (up to ten)."""
    merged = _filter_non_reference(merged_all)
    with llm_slot:
        answer = _synthesize_answer(Settings.llm, topic, [r.get("text", "") for r in merged])
    conf, clog = _deterministic_confidence(answer, merged_all[:8], prefer, avoid)
    return {"answer": answer, "confidence": conf, "confidence_log": clog, "evidence": merged[:POOL], "validated": conf >= THRESHOLD}  # fmt: skip


def _process_topic_with_tools(tools: ToolLibrary, topic: str, qlist: List[str], prefer: List[str], avoid: List[str], trace=NO_TRACE) -> Tuple[str, Dict[str, Any]]:  # fmt: skip
    search_term = qlist[0] if qlist else topic
    # B5: the first search is restricted to the planner's preferred sections, the second is the whole paper (2025 set
    # the hint to None, so both were the same search and the answer saw five chunks, not up to ten)
    hint = [p for p in (prefer or []) if isinstance(p, str) and p.strip()] or None
    first = tools.query_document(search_term, section=hint, first_pass=True, top_k=5)["results"]
    second = tools.query_document(search_term, section=None, first_pass=True, top_k=5)["results"]
    merged_all = _uniq_results(first + second)
    result = _answer(topic, merged_all, prefer, avoid)
    trace.record("initial_answer", {"topic": topic, "query": search_term, "section_hint": hint, "results": _shown(merged_all), **_trace_ans(result)},  # fmt: skip
                 topic=topic, step="initial")

    if result["confidence"] < THRESHOLD:  # one expansion: 12 more chunks of the whole paper
        merged_all = _uniq_results(merged_all + tools.query_document(search_term, section=None, top_k=12, first_pass=False)["results"])  # fmt: skip
        result = _answer(topic, merged_all, prefer, avoid)
        trace.record("expansion_update", {"topic": topic, "query": search_term, "results": _shown(merged_all), **_trace_ans(result)}, topic=topic, step="expand")  # fmt: skip

    trace.record("topic_result", {"topic": topic, "result": {"answer": result["answer"], "confidence": result["confidence"], "validated": result["validated"]}},  # fmt: skip
                 topic=topic, step="topic_final")
    return topic, result


def _kept(new: Dict[str, Any], prev: Dict[str, Any]) -> bool:
    """A follow-up's answer replaces the field's unless its confidence is lower (or the field had no answer)."""
    return new["confidence"] >= (prev.get("confidence") or 0.0) or (not prev.get("answer") and bool(new["answer"]))


def _follow_up(tools: ToolLibrary, step: str, topic: str, search_term: str, asked: str, note: Dict[str, Any], prev: Dict[str, Any], prefer: List[str], avoid: List[str], trace) -> Optional[Dict[str, Any]]:  # fmt: skip
    """One follow-up search for a field: a group meeting's (step "followup") or the global consistency check's
    ("consistency"). Six chunks are added to the field's evidence and the field answered again; the new result is
    returned if kept, else None. B6: the confidence is traced either way."""
    merged_all = _pool(prev.get("evidence") or [], tools.query_document(search_term, section=None, top_k=6, first_pass=False)["results"])  # fmt: skip
    new = _answer(topic, merged_all, prefer, avoid)
    kept = _kept(new, prev)
    shown = _shown(merged_all)
    trace.record("confidence", {"topic": topic, "step": step, "query": str(asked)[:300], "search_term": search_term, "confidence": new["confidence"], "confidence_log": new["confidence_log"],
                                "previous": prev.get("confidence"), "kept": kept, "answer": new["answer"], "results": shown}, topic=topic, step=step)  # fmt: skip
    if not kept:
        return None
    trace.record(f"{step}_update", {"topic": topic, **note, "search_term": search_term, "results": shown, **_trace_ans(new)}, topic=topic, step=step)  # fmt: skip
    return new


def _to_claim(text: str) -> str:
    """The first sentence (up to 200 characters) of an answer, as the meeting's claim card."""
    tx = (text or "").strip().replace("\n", " ")
    sep_idx = tx.find(".")
    return tx[: sep_idx + 1] if 0 < sep_idx <= 200 else tx[:200]


def _meeting_and_followups(round_idx: int, grp: List[str], group_results: Dict[str, Dict[str, Any]], avoid: List[str], trace) -> Dict[str, str]:  # fmt: skip
    """A group meeting: the chair (the model) sees each field's claim, confidence and evidence categories and proposes
    at most one follow-up query per field. None proposed: a follow-up is enforced for every field with a low confidence
    or evidence only from avoided sections."""
    topics_desc: List[str] = []
    needs_check: Dict[str, bool] = {}
    avoid_hints = [_normalize_category_name(a) or "" for a in (avoid or [])]
    for t in grp:
        res = group_results.get(t) or {}
        ev_secs = [_normalize_category_name(e["section_category"]) for e in (res.get("evidence") or [])[:3] if e.get("section_category")]
        conf_val = float(res.get("confidence") or 0.0)
        all_avoid = bool(ev_secs) and all(any(a in (sec or "") for a in avoid_hints) for sec in ev_secs)
        needs_check[t] = conf_val < THRESHOLD or all_avoid
        topics_desc.append(
            f"Topic: {t}\nClaim: {_to_claim(res.get('answer',''))}\nConfidence: {conf_val:.2f}\nEvidenceAnchors: {', '.join([s for s in ev_secs if s])}"
        )
    topics_block = "\n\n".join(topics_desc)
    prompt = f"""
            You are chairing a fast reconciliation meeting (round {round_idx+1}).
            Compare concise claim cards, confidence, and evidence anchors (section categories).

            Guidelines (be strict and practical):
            - Prefer Methods/Results/Dataset anchors; avoid using Related Work/References/Keywords to justify claims.
            - Ensure measurements are comparable (same definition/unit/threshold/procedure/stage).
            - Clarify entity/denominator (items/participants/documents) and whether subsets/filters/dedup changed totals.
            - Distinguish broad approaches from configured instances; don’t conflate auxiliary steps with main method.
            - Prefer later concrete sections over early intentions; resolve table vs narrative conflicts.
            - Retain caveats (no improvement/only under X/except Y); don’t upgrade qualified findings.
            - Be cautious of parsing/formatting artifacts; check units and magnitudes.

            Task:
            - Identify concrete issues (contradictions, gaps, missing anchors).
            - Propose at most ONE targeted follow-up query per topic to resolve issues.
            - If a topic needs no follow-up, set it to null.

            Return ONLY JSON with keys: {{ "issues": [string], "followups": {{ topic: string|null }} }}

            Items:
            {topics_block}
            """.strip()
    try:
        with llm_slot:
            raw = f"{Settings.llm.complete(prompt)!s}".strip()
        data = _json_object(raw)
    except Exception as e:
        log_error(f"meeting chair round {round_idx+1}", e)
        data = {}
    fups = data.get("followups") if isinstance(data.get("followups"), dict) else {}
    out = {t: fups[t].strip() for t in grp if isinstance(fups.get(t), str) and fups[t].strip()}
    chair_proposed = bool(out)
    if not out:
        out = {t: f"verify {t} exact details in Methods/Results (units, thresholds, scope)" for t in grp if needs_check[t]}
    trace.record("meeting_round", {"round": round_idx + 1, "group": list(grp), "issues": data.get("issues"), "chair_proposed": chair_proposed,
                                   "proposed_followups": out}, step="meeting")  # fmt: skip
    return out


SEPARATORS = ("\n- ", "\n* ", "\n• ", "\n", ";", ",")  # the first one found splits the answer


def _split_list_items(text: str) -> List[str]:
    """An answer as its list items (each once, ignoring case)."""
    raw = (text or "").strip()
    sep = next((s for s in SEPARATORS if s in raw), None)
    first: Dict[str, str] = {}
    for c in ([p.strip(" -•*\t ") for p in raw.split(sep) if p.strip()] if sep else []) or [raw]:
        if c:
            first.setdefault(c.lower(), c)
    return list(first.values())


def _has_inconsistency(a: str, b: str) -> bool:
    """Two answers disagree: different single answers, or different lists (length or items, ignoring case)."""
    la, lb = _split_list_items(a), _split_list_items(b)
    if len(la) <= 1 and len(lb) <= 1:
        sa, sb = (a or "").strip(), (b or "").strip()
        return bool(sa and sb and sa != sb)
    return len(la) != len(lb) or {x.lower() for x in la} != {y.lower() for y in lb}


def _context(r: Dict[str, Any]) -> Dict[str, Any]:
    return {"context": r.get("text", ""), "score": r.get("score"), "page": r.get("page"), "section": r.get("section")}


def _answer_guided_context(tools: ToolLibrary, topic: str, v: Dict[str, Any]) -> None:
    """best_context, as in 2025 (B10 off): the field's evidence plus six chunks retrieved with its concise answer,
    ranked by 0.6 x word overlap with the concise answer + 0.4 x retrieval score; the top five are shown to a human
    reviewer as the passage to check the answer against. A chunk whose section names references scores 0."""
    ca = v.get("concise_answer") or ""
    found = tools.query_document(ca or topic, section=None, top_k=6, first_pass=False)["results"]
    union_all = _uniq_results(list(v.get("evidence") or []) + found)
    v["_union_evidence"] = union_all[:50]
    ca_tokens = {tok for tok in ca.lower().split() if len(tok) > 2}

    def score(r: Dict[str, Any]) -> float:
        txt = str(r.get("text") or "").lower()
        if not txt or "reference" in (r.get("section") or "").lower():
            return 0.0
        overlap = len(ca_tokens & {tok for tok in txt.split() if len(tok) > 2}) / max(1.0, float(len(ca_tokens))) if ca_tokens else 0.0
        return 0.6 * overlap + 0.4 * float(r.get("score") or 0.0)

    v["best_context"] = [_context(r) for r in sorted(union_all, key=score, reverse=True)[:5]]
    v["all_context"] = [{**_context(r), "context": (r.get("text") or "")[:500]} for r in union_all[:20]]


def run_agent_grouped(file_stem: str, query_engine, topics: List[str], plan: Dict[str, Any], out_dir: Optional[str] = None, trace=NO_TRACE, heading_map: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:  # fmt: skip
    """`plan` as _map_plan_to_fields left it (its groups: non-empty lists of the fields). `heading_map`: the paper's
    _build_section_category_map, if made already (process_file makes it while the planner runs). Every parallel stage
    takes its inputs before it starts and its results are applied in the fields' order, so its outcome does not
    depend on which call finishes first."""
    heading_map = _build_section_category_map(file_stem) if heading_map is None else heading_map
    keyed = _keyed(heading_map)
    tools = ToolLibrary(query_engine, category_of=lambda sec: _map_section_to_category(sec, heading_map, keyed))
    prefer, avoid = plan.get("guide", {}).get("prefer", []), plan.get("guide", {}).get("avoid", [])
    qbt = plan.get("queries_by_topic", {})

    # the planner's groups, then every other field alone
    groups: List[List[str]] = [list(g) for g in plan.get("groups") or []]
    covered = {t for g in groups for t in g}
    groups += [[t] for t in topics if t not in covered]

    def _run_group(grp: List[str]) -> Dict[str, Dict[str, Any]]:
        first = dict(run_all(lambda t: _process_topic_with_tools(tools, t, qbt.get(t, [t]), prefer, avoid, trace)[1], grp,
                             min(TOPIC_MAX_WORKERS, len(grp)), lambda t: f"first answer {t[:60]!r}"))  # fmt: skip
        group_results = {t: first[t] if t in first else {"answer": "", "confidence": 0.0, "evidence": [], "validated": False} for t in grp}  # fmt: skip

        def _meeting_follow_up(item: Tuple[str, str]) -> Optional[Dict[str, Any]]:
            t, q = item
            try:
                return _follow_up(tools, "followup", t, f"{t} {q}", q, {"followup_query": q}, group_results.get(t, {}), prefer, avoid, trace)  # fmt: skip
            except Exception as e:
                log_error(f"meeting follow-up {t[:60]!r}", e)
                return None

        for ridx in range(2):  # at most two meetings; a meeting's follow-ups each touch only their own field
            followups = _meeting_and_followups(ridx, grp, group_results, avoid, trace)
            if not followups:
                break
            for t, new in zip(followups, ordered_map(_meeting_follow_up, followups.items(), TOPIC_MAX_WORKERS)):
                if new:
                    group_results[t] = new
        return group_results

    results_map: Dict[str, Dict[str, Any]] = {}
    for _, group_results in run_all(_run_group, groups, min(GROUP_MAX_WORKERS, max(1, len(groups))), lambda g: f"group {list(g)}"):  # fmt: skip
        results_map.update(group_results)
    if out_dir:
        for t, v in results_map.items():
            if t in topics:
                with open(os.path.join(out_dir, f"topic_{topics.index(t):02d}.json"), "w", encoding="utf-8") as f:
                    json.dump({"topic": t, "result": v}, f, ensure_ascii=False, indent=2)

    # global consistency check: two fields whose answers disagree are each searched again with the other's answer
    payload = {t: results_map.get(t, {}) for t in topics}

    def _consistency_follow_up(item: Tuple[str, str]) -> Optional[Dict[str, Any]]:
        t, counterpart = item
        try:
            note = {"counterpart_answer_preview": (counterpart or "")[:300]}
            return _follow_up(tools, "consistency", t, f"{t} reconcile {counterpart}", counterpart, note, payload.get(t, {}), prefer, avoid, trace)  # fmt: skip
        except Exception as e:
            log_error(f"global validation {t[:60]!r}", e)
            return None

    for _ in range(2):
        to_refine: Dict[str, str] = {}
        answered = [t for t, v in payload.items() if (v or {}).get("answer")]
        for i, ki in enumerate(answered):
            for kj in answered[i + 1 :]:
                if _has_inconsistency(payload[ki]["answer"], payload[kj]["answer"]):
                    to_refine.setdefault(ki, payload[kj]["answer"])
                    to_refine.setdefault(kj, payload[ki]["answer"])
        if not to_refine:
            break
        # a round's follow-ups read only their own field and the counterparts taken above; applied after all of them
        for t, new in zip(to_refine, ordered_map(_consistency_follow_up, to_refine.items(), TOPIC_MAX_WORKERS)):
            if new:
                payload[t] = new

    def _final(t: str) -> None:  # each field's own entry only
        v = payload[t]
        answer = v.get("answer", "")
        if (answer or "").strip():
            with llm_slot:
                v["concise_answer"] = concise_answer(Settings.llm, t, answer, fallback=answer)
        else:
            v["concise_answer"] = ""
        trace.record("final", {"topic": t, "answer": answer, "concise": v["concise_answer"], "confidence": v.get("confidence"),
                               "validated": v.get("validated"), "evidence": _excerpts(v.get("evidence") or [], POOL)}, topic=t, step="final")  # fmt: skip
        try:
            _answer_guided_context(tools, t, v)
        except Exception as e:
            log_error(f"best_context {t[:60]!r}", e)

    ordered_map(_final, list(payload), TOPIC_MAX_WORKERS)
    return {"extracted_data": payload, "gist": plan.get("gist", "")}


# ---------------------------------------------
# D. Output and entrypoint
# ---------------------------------------------

def _assign_code_llm(topic: str, full_answer: str, concise_answer: str, possible_options: str) -> str:
    if not has_options(possible_options):
        return ""
    prompt = f"""
        Your task is to extract and return only the CODES from the provided options that appear in the given answer.

        Topic: {topic}
        Answer (full):
        {full_answer}

        Answer (concise):
        {concise_answer}

        Options (each may be CODE or "CODE | DEFINITION"):
        {possible_options}

        Requirements:
        - Match by either code or definition, but output ONLY the codes.
        - Return a comma-separated string of matching codes (e.g., "RF, LR").
        - Do not add any extra text.
        """.strip()
    try:
        with llm_slot:
            raw = f"{Settings.llm.complete(prompt)!s}"
    except Exception as e:
        log_error(f"codes {topic[:60]!r}", e)
        return ""
    return codes_from_reply(raw, possible_options)


def _to_baseline_compatible_results(topics: List[str], payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    options = {q.get("topic", ""): q.get("possible_options", "None") for q in QUERIES}

    def _codes(t: str) -> str:
        ent = payload.get(t) or {}
        return _assign_code_llm(t, ent.get("answer", ""), ent.get("concise_answer", ""), options.get(t, "None"))

    out = []
    for t, code in zip(topics, ordered_map(_codes, topics, TOPIC_MAX_WORKERS)):  # the fields' code calls in parallel
        ent = payload.get(t) or {}
        best = ent.get("best_context") or [_context(r) for r in (ent.get("evidence") or [])[:5]]
        out.append({
            "query": {"topic": t, "possible_options": options.get(t, "None")},
            "question": t,
            "answer": ent.get("answer", ""),
            "answer_concise": ent.get("concise_answer", ""),
            "code": code,
            "best_context": best[:5],
        })
    return out


def _select_topics(spec: Optional[str]) -> List[str]:
    """--topics: comma-separated indices or substrings; none matched: all."""
    all_topics = [q.get("topic", "") for q in QUERIES]
    selected: List[str] = []
    for tok in (t.strip() for t in str(spec or "").split(",") if t.strip()):
        if tok.isdigit():
            selected += all_topics[int(tok) : int(tok) + 1]
        else:
            selected += [t for t in all_topics if tok.lower() in t.lower()]
    return list(dict.fromkeys(selected)) or all_topics


def process_file(file_stem: str, topics: List[str], output_path: str, recorder: TraceRecorder) -> None:
    print(f"\nProcessing file: {file_stem}")
    query_engine = DoclingQueryEngineCreator(INPUT_PATH, STORAGE_PATH, PARSE_PATH, EMBEDDING_MODEL, response_mode="compact").get_query_engine(file_stem)  # fmt: skip
    trace = recorder.for_file(file_stem)
    headings = None
    if TOPIC_MAX_WORKERS > 1:  # F10 while the gist and the planner run (section_tree.md is written with the index)
        bg = ThreadPoolExecutor(max_workers=1)
        headings = bg.submit(_build_section_category_map, file_stem)
        bg.shutdown(wait=False)
    print(f"[plan] {file_stem}: planning extraction strategy")
    plan = _plan_topics_enhanced(Settings.llm, file_stem, topics)
    print(f"[plan] {file_stem}: groups={len(plan['groups'])} order_len={len(plan['order'])}")
    trace.record("plan", {"order": plan["order"], "groups": plan["groups"], "queries_by_topic": plan["queries_by_topic"],
                          "prefer": plan["guide"]["prefer"], "avoid": plan["guide"]["avoid"], "gist": plan["gist"] or ""}, step="plan")  # fmt: skip
    out_dir = os.path.join(output_path, file_stem)
    os.makedirs(out_dir, exist_ok=True)
    ordered = _map_plan_to_fields(plan, topics)
    print(f"[execute] {file_stem}: executing queries — please wait…")
    result = run_agent_grouped(file_stem, query_engine, ordered, plan, out_dir=out_dir, trace=trace, heading_map=headings.result() if headings else None)  # fmt: skip
    payload = result["extracted_data"]
    print(f"[result] {file_stem}: answered_topics={sum(1 for v in payload.values() if (v or {}).get('answer'))}/{len(ordered)}")
    res_path = os.path.join(out_dir, f"{file_stem}_result.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[save] wrote {res_path}")
    print(f"[save] wrote {write_baseline_like(out_dir, file_stem, _to_baseline_compatible_results(ordered, payload))}")


def main():
    parser = argparse.ArgumentParser(description="ReAct Extract Pipeline")
    parser.add_argument("--file", dest="file_stem", type=str, default=None, help="One paper: a PDF stem in INPUT_PATH or a parse in PARSE_PATH (e.g. paper1)")
    parser.add_argument("--topics", dest="topics", type=str, default=None, help="Comma-separated topic indices or substrings to filter")
    parser.add_argument("--concurrency", dest="concurrency", type=int, default=None, help="Max PDFs to process concurrently")
    args = parser.parse_args()
    start = time.time()

    models.configure("REACT_EXTRACT", **LLM_KWARGS)
    tracker = TokenTracker()
    tracker.install()
    available = paper_stems()
    if args.file_stem:  # a PDF in INPUT_PATH or a parse in PARSE_PATH
        known = args.file_stem in available or os.path.exists(os.path.join(PARSE_PATH, f"{args.file_stem}.json"))
        files = [args.file_stem] if known else []
    else:
        files = available
    if not files:
        print(f"No paper matched (--file={args.file_stem}, INPUT_PATH={INPUT_PATH}, PARSE_PATH={PARSE_PATH}). Available examples: {', '.join(available[:5])}")  # fmt: skip
        return
    output_path = os.path.join(OUTPUT_PATH, f"{time.strftime('%Y.%m.%d_%H.%M.%S')}_react_extract")
    os.makedirs(output_path, exist_ok=True)
    recorder = TraceRecorder(output_path)
    print(f"[check] files={len(files)} input_path={INPUT_PATH} parse_path={PARSE_PATH}")
    topics = _select_topics(args.topics)
    max_conc = args.concurrency if args.concurrency is not None else CONCURRENCY
    print(f"[check] topics={len(topics)} concurrency={max_conc}")

    tracker.start()
    run_all(functools.partial(process_file, topics=topics, output_path=output_path, recorder=recorder), files, max_conc, lambda f: f"paper {f}")  # fmt: skip
    print("END [REACT_EXTRACT]")
    print(f"Execution time: {time.time() - start} seconds")
    tracker.write_report(output_path)


if __name__ == "__main__":
    main()
