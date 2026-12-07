"""LLM (OpenRouter or Ollama) and embedding (Qwen3-Embedding-4B via OpenRouter or Ollama) clients.

Embeddings: `qwen/qwen3-embedding-4b` via OpenRouter (DeepInfra) or local Ollama, without a query instruction prefix.
"""

import threading
import time
from array import array
from typing import Any, Dict, List

import httpx
from llama_index.core import Settings
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import PrivateAttr

from utils import memo_get, memo_put
from config.config import API, EMBEDDING_API, EMBEDDING_MODEL, EXECUTION_MODEL, OLLAMA_BASE_URL, OLLAMA_EMBEDDING_MODEL, OLLAMA_EXECUTION_MODEL, OPENROUTER_API_KEY, REQUEST_TIMEOUT  # fmt: skip

OPENROUTER = "https://openrouter.ai/api/v1"
_LOCK = threading.Lock()


class _DeadlineStream(httpx.SyncByteStream):
    """A reply's bytes, until `end` (time.monotonic()); a later chunk raises httpx.ReadTimeout."""

    def __init__(self, stream: httpx.SyncByteStream, end: float, request: httpx.Request):
        self._stream, self._end, self._request = stream, end, request

    def __iter__(self):
        for chunk in self._stream:
            if time.monotonic() > self._end:
                raise httpx.ReadTimeout("no whole reply within REQUEST_TIMEOUT", request=self._request)
            yield chunk

    def close(self) -> None:
        self._stream.close()


class DeadlineTransport(httpx.BaseTransport):
    """Every request, its reply read whole, within `seconds` of wall-clock time: httpx's own timeouts are per read,
    so a server that keeps sending a few bytes (OpenRouter's keep-alive while it waits) never trips them. A server
    that sends nothing at all is still stopped by the client's read timeout."""

    def __init__(self, seconds: float = REQUEST_TIMEOUT, inner: httpx.BaseTransport | None = None):
        self.seconds, self.inner = seconds, inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        end = time.monotonic() + self.seconds
        response = self.inner.handle_request(request)
        stream = _DeadlineStream(response.stream, end, request)  # type: ignore[arg-type]
        return httpx.Response(response.status_code, headers=response.headers, stream=stream, extensions=response.extensions)  # fmt: skip

    def close(self) -> None:
        self.inner.close()


def http_client(**kw) -> httpx.Client:
    """An httpx.Client whose every request ends within REQUEST_TIMEOUT seconds (DeadlineTransport)."""
    return httpx.Client(transport=DeadlineTransport(), **kw)


class OpenRouterEmbedding(BaseEmbedding):
    """OpenRouter's /embeddings. `spent` adds up the cost OpenRouter reports, in USD."""

    api_key: str = ""
    provider: str = "deepinfra"
    spent: float = 0.0
    _client: Any = PrivateAttr()

    def __init__(self, **kw):
        kw.setdefault("embed_batch_size", 128)
        super().__init__(**kw)
        self._client = http_client(base_url=OPENROUTER, timeout=120, headers={"Authorization": f"Bearer {self.api_key}"})

    @classmethod
    def class_name(cls) -> str:
        return "OpenRouterEmbedding"

    def _post(self, texts: List[str]) -> Dict:
        body = {"model": self.model_name, "input": texts, "provider": {"order": [self.provider], "allow_fallbacks": False}}  # fmt: skip
        for attempt in range(5):
            try:
                r = self._client.post("/embeddings", json=body)
                if r.status_code < 500 and r.status_code != 429:
                    r.raise_for_status()
                    return r.json()
                error: Exception = RuntimeError(f"HTTP {r.status_code}")
            except httpx.TransportError as e:
                error = e
            if attempt == 4:
                raise error
            time.sleep(2 * 2**attempt)
        raise AssertionError("unreachable")

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return self.embed_with_cost(texts)[0]

    def embed_with_cost(self, texts: List[str]):
        """(vectors in input order, the cost OpenRouter reports for this call)."""
        data = self._post(texts)
        vectors = [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        if len(vectors) != len(texts):
            raise RuntimeError(f"{len(vectors)} embeddings for {len(texts)} texts")
        cost = float((data.get("usage") or {}).get("cost") or 0.0)
        with _LOCK:
            self.spent += cost
        return vectors, cost

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(list(texts))

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        """One /embeddings call per (model, query) and instance: queries recur across steps and papers. Kept as
        doubles (array "d": exact, a quarter of a list's memory)."""
        key = ("query", self.model_name, query)
        vec = memo_get(self, key)
        return list(vec if vec is not None else memo_put(self, key, array("d", self._embed([query])[0])))

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)


def embedding_model() -> BaseEmbedding:
    if EMBEDDING_API == "openrouter":
        return OpenRouterEmbedding(model_name=EMBEDDING_MODEL, api_key=OPENROUTER_API_KEY)
    if EMBEDDING_API == "ollama":
        from llama_index.embeddings.ollama import OllamaEmbedding

        return OllamaEmbedding(model_name=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    raise ValueError("Unsupported EMBEDDING_API. Choose 'openrouter' or 'ollama'.")


def configure(tag: str, **llm_kwargs) -> None:
    """Configure Settings.llm and Settings.embed_model for ReAct-ExtrAct."""
    if "openrouter" in (API, EMBEDDING_API) and not OPENROUTER_API_KEY.strip():
        raise RuntimeError("OPENROUTER_API_KEY is not set: API or EMBEDDING_API is 'openrouter' (export the key, or use 'ollama')")  # fmt: skip
    if API == "openrouter":
        from llama_index.llms.openai_like import OpenAILike

        print(f"Using OpenRouter execution model: {EXECUTION_MODEL} [{tag}]")
        Settings.llm = OpenAILike(model=EXECUTION_MODEL, api_base=OPENROUTER, api_key=OPENROUTER_API_KEY, is_chat_model=True, http_client=http_client(), **llm_kwargs)  # fmt: skip
    elif API == "ollama":
        from llama_index.llms.ollama import Ollama

        print(f"Using Ollama execution model: {OLLAMA_EXECUTION_MODEL} @ {OLLAMA_BASE_URL} [{tag}]")
        Settings.llm = Ollama(model=OLLAMA_EXECUTION_MODEL, base_url=OLLAMA_BASE_URL, **llm_kwargs)
    else:
        raise ValueError("Unsupported API. Choose 'openrouter' or 'ollama'.")
    Settings.embed_model = embedding_model()
    model = EMBEDDING_MODEL if EMBEDDING_API == "openrouter" else OLLAMA_EMBEDDING_MODEL
    exec_model = EXECUTION_MODEL if API == "openrouter" else OLLAMA_EXECUTION_MODEL
    print(f"[check] api={API} exec_model={exec_model} embedding={EMBEDDING_API}:{model} key={bool(OPENROUTER_API_KEY)}")
