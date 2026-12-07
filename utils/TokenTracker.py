import json
import os
import time

from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler


class TokenTracker:
    """LLM and embedding tokens counted by LlamaIndex's callbacks, and the run time, written to usage.json."""

    def __init__(self) -> None:
        self._handler = TokenCountingHandler()
        self._start = time.time()

    def install(self) -> None:
        Settings.callback_manager = CallbackManager([self._handler])

    def start(self) -> None:
        self._start = time.time()

    def report(self) -> dict:
        h = self._handler
        return {
            "duration_seconds": time.time() - self._start,
            "total_llm_token_count": h.total_llm_token_count,
            "total_embedding_token_count": h.total_embedding_token_count,
            "total_prompt_tokens": h.prompt_llm_token_count,
            "total_completion_tokens": h.completion_llm_token_count,
            "total_token_count": h.total_llm_token_count + h.total_embedding_token_count,
        }

    def write_report(self, output_dir: str) -> dict:
        rep = self.report()
        with open(os.path.join(output_dir, "usage.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print(f"Token usage → LLM: {rep['total_llm_token_count']} | Embed: {rep['total_embedding_token_count']} | Total: {rep['total_token_count']}")  # fmt: skip
        print(f"Usage report: {os.path.join(output_dir, 'usage.json')}")
        return rep
