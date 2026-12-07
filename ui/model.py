"""The records the screens pass around, filled from what backend/ writes (runner.py). Records are immutable.

A `Field` is one extraction question (a backend query: its topic and possible_options). A `Run` is the frozen input
of one extraction, an `Answer` one question on one paper, with the `best_context` passages it rests on, and a
`Decision` is one thing a reviewer did to one answer.
"""

import hashlib
import json
import unicodedata
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Method = Literal["react"]
Provider = Literal["openrouter", "ollama"]
LOW = 0.75  # the pipeline's own confidence threshold (one expansion below it); shown in the inspector only


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def digest(value: Any) -> str:
    """SHA-256 of a value's canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def now() -> datetime:
    return datetime.now(UTC)


def plain_code(code: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", code).casefold().split())


class Code(Record):
    code: Text
    definition: str = ""


class Field(Record):
    id: Slug
    label: Text
    question: Text
    codebook: tuple[Code, ...] = ()

    @model_validator(mode="after")
    def _codes_differ(self) -> Self:
        if len({plain_code(c.code) for c in self.codebook}) < len(self.codebook):
            raise ValueError(f"{self.label}: an allowed answer appears twice")
        return self

    def code(self, given: str) -> str | None:
        """The allowed answer that `given` names. Case, spacing and Unicode variants do not matter."""
        return next((c.code for c in self.codebook if plain_code(c.code) == plain_code(given)), None)

    @property
    def options(self) -> str:
        """backend's possible_options: "CODE, CODE | definition, …", or "None" for an open question."""
        parts = [f"{c.code} | {c.definition}" if c.definition else c.code for c in self.codebook]
        return ", ".join(parts) or "None"


class Passage(Record):
    """One best_context passage: a chunk of the paper (one section on one page) that the answer was made from."""

    section: str = ""
    page: int | None = None
    score: float | None = None
    text: str = ""
    node_id: str = ""


class Answer(Record):
    """The outcome for one question on one paper. An error is an outcome; it is never an empty answer."""

    field_id: str
    status: Literal["reported", "not_reported", "error"]
    answer: str = ""  # the full answer, in the model's own words
    concise: str = ""  # the cell value
    codes: tuple[str, ...] = ()
    passages: tuple[Passage, ...] = ()  # best_context, best first
    context_pages: tuple[int, ...] = ()  # every page the method read something of, for this question
    confidence: float | None = None
    steps: tuple[str, ...] = ()  # the trace of this question, one readable line per event (_trace.jsonl)
    summary: str = ""  # the confidence path, e.g. initial(0.90) → final(0.90)
    issues: tuple[str, ...] = ()  # the remarks of the validation meetings of this question's group
    flags: tuple[str, ...] = ()
    error: str = ""


class Usage(Record):
    llm_tokens: int = 0
    embedding_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


class PaperRef(Record):
    stem: Text  # the paper's filename stem (without .pdf)
    filename: Text


class Settings(Record):
    """`provider`: where the models ran. A run saved before the switch existed has none, and was OpenRouter's."""

    chat: str
    embed: str
    commit: str = ""
    provider: Provider = "openrouter"
    ollama_url: str = ""  # the Ollama server of an "ollama" run ("" otherwise)
    papers_parallel: int = 0  # papers extracted at once (CONCURRENCY); 0: not set by the app (backend's default or the shell's)
    calls_parallel: int = 0  # model calls at once in a ReAct-ExtrAct run (GLOBAL_MAX_WORKERS); 0: not set by the app


class Run(Record):
    """The frozen input of one extraction. `source`: where backend wrote its outputs ("" for a live run: its own
    output/ folder)."""

    id: Text
    created_at: datetime
    label: str = ""
    method: Method
    settings: Settings
    papers: tuple[PaperRef, ...]
    fields: tuple[Field, ...]
    source: str = ""


class PaperResult(Record):
    """Everything one method produced for one paper: one answer per field, in field order."""

    stem: str
    answers: tuple[Answer, ...]
    notes: dict[str, Any] = {}  # issues (the validation meetings' remarks), errors, pages
    usage: Usage = Usage()


class Decision(Record):
    paper: str
    field_id: str
    at: datetime
    initials: Text
    action: Literal["accept", "edit", "reject"]
    old: str
    new: str
    codes: tuple[str, ...] = ()
    note: str = ""

