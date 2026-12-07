"""One paper's vector index from Docling's parse: every chunk carries its own section and page.

A node is one section on one page, with section heading path and page number attached by Docling to every paragraph.

A parse is cached as JSON in PARSE_PATH, one file per paper (`<stem>.json`):
    {"stem": ..., "source": ..., "blocks": [{"page": 3, "section": "2. Data > 2.1. Sample", "text": "..."}]}
`section` is the heading path, outermost first. Any PDF without a cached parse is parsed with Docling
(`uv pip install --python .venv/bin/python docling`) and saved.

Each index folder also gets `raw_markdown.md` (the gist reads it) and `section_tree.md` (the section classifier reads
it).
"""

import hashlib
import json
import os
import re
from itertools import groupby
from typing import Dict, List

from llama_index.core import Settings, StorageContext, VectorStoreIndex, get_response_synthesizer, load_index_from_storage
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import TextNode

FORMAT = 1  # raise when the nodes change: a persisted index of another format is rebuilt
FRONT_MATTER = "Front matter"
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s")


def _path(section: str) -> List[str]:
    return [p.strip() for p in (section or FRONT_MATTER).split(" > ") if p.strip()] or [FRONT_MATTER]


def parse_pdf(pdf_path: str) -> List[Dict]:
    """Docling, locally: text, headings and tables in reading order, each with its page and heading path. Docling
    rarely knows a heading's depth in a PDF, so a numbered heading ("2.1. ...") takes its depth from the number."""
    try:
        from docling.document_converter import DocumentConverter
        from docling_core.types.doc import SectionHeaderItem, TableItem, TitleItem
    except ImportError as e:
        raise ImportError(f"{os.path.basename(pdf_path)} has no cached parse and Docling is not installed: "
                          "uv pip install --python .venv/bin/python docling (from the repository root), or point PARSE_PATH at the parses") from e  # fmt: skip

    doc = DocumentConverter().convert(pdf_path).document
    heads: List[tuple] = []  # (depth, title)
    blocks: List[Dict] = []
    for item, _ in doc.iterate_items():
        if isinstance(item, TableItem):
            text = item.export_to_markdown(doc)
        else:
            text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        if isinstance(item, (TitleItem, SectionHeaderItem)):
            m = _NUMBERED.match(text)
            depth = m.group(1).count(".") + 1 if m else (1 if isinstance(item, TitleItem) else int(getattr(item, "level", 1) or 1))
            heads = [h for h in heads if h[0] < depth] + [(depth, " ".join(text.split()))]
        page = item.prov[0].page_no if getattr(item, "prov", None) else (blocks[-1]["page"] if blocks else 1)
        blocks.append({"page": int(page), "section": " > ".join(t for _, t in heads) or FRONT_MATTER, "text": text})
    return blocks


def load_blocks(stem: str, input_path: str, parse_path: str) -> List[Dict]:
    cached = os.path.join(parse_path, f"{stem}.json")
    if os.path.exists(cached):
        with open(cached, encoding="utf-8") as f:
            return json.load(f)["blocks"]
    pdf = os.path.join(input_path, f"{stem}.pdf")
    print(f"[parse] {stem}: Docling")
    blocks = parse_pdf(pdf)
    os.makedirs(parse_path, exist_ok=True)
    with open(cached, "w", encoding="utf-8") as f:
        json.dump({"stem": stem, "source": f"docling, {os.path.basename(pdf)}", "blocks": blocks}, f, ensure_ascii=False)
    return blocks


def build_nodes(blocks: List[Dict], stem: str) -> List[TextNode]:
    """Consecutive blocks of the same section and page are one node. Only the heading path is embedded with the text;
    the LLM sees the text alone (as in 2025: the tools read `get_content()`, without metadata)."""
    nodes = []
    for (section, page), group in groupby(blocks, key=lambda b: (b["section"], int(b["page"]))):
        text = "\n\n".join(b["text"] for b in group).strip()
        if not text:
            continue
        path = _path(section)
        meta = {"section": path[-1], "top_section": path[0], "section_path": " > ".join(path),
                "page_label": page, "doc_id": stem, "source_file": f"{stem}.pdf"}  # fmt: skip
        hidden = ["section", "top_section", "page_label", "doc_id", "source_file"]
        nodes.append(TextNode(text=text, metadata=meta, excluded_embed_metadata_keys=hidden,
                              excluded_llm_metadata_keys=hidden + ["section_path"]))  # fmt: skip
    return nodes


def _new_headings(path: List[str], seen: List[str]) -> List[tuple]:
    """(depth, title) of the headings of `path` not already open in `seen` (the previous block's path)."""
    common = next((i for i, (a, c) in enumerate(zip(path, seen)) if a != c), min(len(path), len(seen)))
    return [(d + 1, path[d]) for d in range(common, len(path)) if path[d] != FRONT_MATTER]


def headings(blocks: List[Dict]) -> List[tuple]:
    """(depth, title, page) of every heading, in order, each once."""
    out, seen = [], []
    for b in blocks:
        path = _path(b["section"])
        if path != seen:
            out.extend((d, title, int(b["page"])) for d, title in _new_headings(path, seen))
            seen = path
    return out


def markdown(blocks: List[Dict]) -> str:
    """The paper as Markdown: '#' headings by depth and the page markers the 2025 parser was told to write."""
    out, page, seen = [], None, []
    for b in blocks:
        if b["page"] != page:
            page = b["page"]
            out.append(f"\n<!--PAGE:{page}-->\n")
        text, path = b["text"], _path(b["section"])
        if path != seen:
            out.extend("#" * min(6, d) + " " + title for d, title in _new_headings(path, seen))
            first, _, rest = text.partition("\n")
            if " ".join(first.split()) == path[-1]:
                text = rest
            seen = path
        if text.strip():
            out.append(text)
    return "\n".join(out)


def section_tree(blocks: List[Dict]) -> str:
    lines = ["# Section Tree", ""]
    lines += ["  " * (d - 1) + "#" * min(6, d) + f" {title} (page {page})" for d, title, page in headings(blocks)]
    return "\n".join(lines) + "\n"


class DoclingQueryEngineCreator:
    """`get_query_engine(stem)`: the 2025 engine (vector retriever, five chunks, the given response mode) over the
    paper's Docling nodes, persisted in `<storage_path>/<stem>_vector_index/` and rebuilt when the parse, the embedding
    model in use or the node format changes."""

    def __init__(self, input_path: str, storage_path: str, parse_path: str, embedding_model_name: str, response_mode: str = "compact"):  # fmt: skip
        self.input_path, self.storage_path, self.parse_path = input_path, storage_path, parse_path
        self.embedding_model_name, self.response_mode = embedding_model_name, response_mode

    def _meta(self, blocks: List[Dict]) -> Dict:
        model = getattr(Settings.embed_model, "model_name", None) or self.embedding_model_name  # the model in use
        parse = hashlib.sha256(json.dumps(blocks, sort_keys=True).encode()).hexdigest()
        return {"format": FORMAT, "embedding_model": model, "parse_sha256": parse}

    def get_index(self, stem: str) -> VectorStoreIndex:
        folder = os.path.join(self.storage_path, f"{stem}_vector_index")
        meta_path = os.path.join(folder, "index_meta.json")
        blocks = load_blocks(stem, self.input_path, self.parse_path)
        meta = self._meta(blocks)
        if os.path.exists(meta_path) and os.path.exists(os.path.join(folder, "docstore.json")):
            with open(meta_path, encoding="utf-8") as f:
                if json.load(f) == meta:
                    print(f"[index] {stem}: loading {folder}")
                    return load_index_from_storage(StorageContext.from_defaults(persist_dir=folder))
        nodes = build_nodes(blocks, stem)
        print(f"[index] {stem}: {len(blocks)} blocks -> {len(nodes)} nodes")
        index = VectorStoreIndex(nodes)
        os.makedirs(folder, exist_ok=True)
        index.storage_context.persist(folder)
        for name, text in (("raw_markdown.md", markdown(blocks)), ("section_tree.md", section_tree(blocks))):
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        return index

    def get_query_engine(self, stem: str) -> RetrieverQueryEngine:
        return RetrieverQueryEngine.from_args(
            retriever=VectorIndexRetriever(index=self.get_index(stem), similarity_top_k=5),
            response_synthesizer=get_response_synthesizer(response_mode=self.response_mode),
        )
