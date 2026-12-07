"""The ReAct agent's search tool (`ToolLibrary.query_document`), its answer prompt and the planner heuristics."""

import hashlib
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import QueryBundle

from utils import log_error, memo_get, memo_put

# Lightweight planner guidance reused by ReAct-Extract
PLANNER_HEURISTICS = (
    "You are a meticulous research assistant using ReAct. Plan how to extract the target fields.\n"
    "Heuristics: (1) Methods/Experiments are ground truth for what was done.\n"
    "(2) Results contain performance metrics close to the model/dataset.\n"
    "(3) Related Work/References should not be primary evidence.\n"
    "(4) If ML paper, expect metrics, dataset details, model/algorithm, features, platform.\n"
    "(5) Use living-canvas facts already found as anchors for sub-queries.\n"
    "(6) Prefer sections: Methods/Experiments/Results/Dataset/Conclusion; avoid: Related Work/References/Acknowledgments/Appendix.\n"
    "(7) Generate sub-queries that chain previously found entities (algorithm ↔ metrics, dataset ↔ metrics).\n"
)


def _synthesize_answer(llm: Any, topic: str, contexts: List[str]) -> str:
    ctx_text = "\n\n---\n\n".join(contexts[:10])
    prompt = f"""
        Using only the provided contexts, answer the topic concisely and directly.
        If the answer is not fully specified in the contexts, provide your best supported answer
        and briefly note uncertainty (one short clause). Do not invent facts not grounded in contexts.are 

        Topic: {topic}
        Contexts:
        {ctx_text}
    """.strip()
    try:  # a byte-identical prompt to the same model is asked once (the same topic and chunks recur across steps)
        key = ("synthesis", hashlib.sha256(prompt.encode("utf-8")).digest())
        hit = memo_get(llm, key)
        return hit if hit is not None else memo_put(llm, key, f"{llm.complete(prompt)!s}".strip())
    except Exception as e:
        print(f"[llm-error] synthesis failed: {e}")
        return ""


PREFER = ["method", "approach", "experiment", "result", "evaluation", "dataset", "conclusion"]  # boosted x1.2
AVOID = ["related work", "references", "bibliograph", "acknowledg"]  # dropped unless the query asks for them
ASKS_FOR_REFS = ["related work", "reference", "references", "citation", "bibliograph", "acknowledg"]
SINGULAR = {"methods": "method", "experiments": "experiment", "results": "result"}


class ToolLibrary:
    """`query_document`: the agent's search. `category_of(section)` (heading -> methods, results, ...) lets a section
    hint match a chunk by its category and adds `section_category` to every result."""

    def __init__(self, query_engine: Any, category_of: Optional[Callable[[str], Optional[str]]] = None) -> None:
        self.query_engine = query_engine
        self.category_of = category_of
        self._cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self._node_visits: Dict[str, int] = {}
        self._vectors: Dict[str, Any] = {}  # search term -> its query embedding (one /embeddings call per term)
        self._lock = threading.Lock()

    @staticmethod
    def _section_of(n: Any) -> str:
        return str(n.node.metadata.get("section") or "")

    @staticmethod
    def _page_of(n: Any) -> Optional[int]:
        return n.node.metadata.get("page_label")  # an int on every Docling node (docling_index.build_nodes)

    def _retrieve(self, search_term: str, k: int) -> List[Any]:
        """The k nearest chunks. B7: k as asked (2025: always the engine's five). B11: retrieval only (2025 called
        query_engine.query(), which also wrote an answer that was thrown away). The engine is the vector-index one of
        docling_index.get_query_engine."""
        index = self.query_engine.retriever._index
        return list(VectorIndexRetriever(index=index, similarity_top_k=int(k)).retrieve(self._query_bundle(index, search_term)))

    def _query_bundle(self, index: Any, search_term: str) -> QueryBundle:
        """The search term with its embedding, computed once per term (as VectorIndexRetriever would compute it)."""
        embed_model = index._embed_model
        with self._lock:
            vec = self._vectors.get(search_term)
        if vec is None:
            vec = embed_model.get_agg_embedding_from_queries(QueryBundle(search_term).embedding_strs)
            with self._lock:
                self._vectors[search_term] = vec
        return QueryBundle(query_str=search_term, embedding=vec)

    def _in_section(self, n: Any, section: Any) -> bool:
        """`section`: one hint or a list (B5: the planner's preferred sections). A chunk matches when a hint is part of
        its heading or (B4/B5) its category is the hint, its singular, or starts with it."""
        hints = [section] if isinstance(section, str) else [h for h in (section or []) if isinstance(h, str) and h]
        sec = self._section_of(n)
        if any(h.lower() in sec.lower() for h in hints):
            return True
        cat = ((self.category_of(sec) if self.category_of else None) or "").lower()
        return bool(cat) and any(h.lower() in (cat, SINGULAR.get(cat, cat)) or cat.startswith(h.lower()) for h in hints)

    def query_document(self, search_term: str, section: Any = None, top_k: int = 5, first_pass: bool = False) -> Dict[str, Any]:
        ck = (str(search_term or ""), f"{section}|fp={first_pass}", int(top_k))
        with self._lock:
            if ck in self._cache:
                return self._cache[ck]
        in_section: List[Any] = []
        if section:  # B4: search the section (deeper, then filter); 2025 only filtered the chunks already retrieved
            try:
                in_section = [n for n in self._retrieve(search_term, max(20, 4 * int(top_k))) if self._in_section(n, section)]
            except Exception as e:
                log_error("section search", e)
        if in_section:
            nodes = in_section
        else:  # no section, or nothing in it: the k nearest chunks (only these are needed, so only now retrieved)
            try:
                nodes = self._retrieve(search_term, top_k)
            except Exception as e:
                log_error(f"retrieval {search_term[:80]!r}", e)
                return {"results": [], "error": str(e)}
            if not first_pass and not any(k in (search_term or "").lower() for k in ASKS_FOR_REFS):
                nodes = [n for n in nodes if not any(a in self._section_of(n).lower() for a in AVOID)] or nodes
        if not first_pass:
            for n in nodes:
                if any(p in self._section_of(n).lower() for p in PREFER):
                    n.score = (n.score or 0.0) * 1.2
        nodes.sort(key=lambda x: x.score or 0.0, reverse=True)

        results: List[Dict[str, Any]] = []
        for n in nodes[:top_k]:
            txt = (n.node.get_content() or "").strip()
            if not txt:
                continue
            nid, sec = n.node.node_id, self._section_of(n)
            with self._lock:
                visits = self._node_visits[nid] = self._node_visits.get(nid, 0) + 1
            r = {"text": txt, "score": n.score, "section": sec, "section_path": str(n.node.metadata.get("section_path") or sec),
                 "page": self._page_of(n), "node_id": nid, "visits": visits}  # fmt: skip
            if self.category_of is not None:
                r["section_category"] = self.category_of(sec)
            results.append(r)
        out = {"results": results}
        with self._lock:
            self._cache[ck] = out
        return out
