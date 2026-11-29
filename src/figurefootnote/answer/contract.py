"""The answer-service contract: one request shape, one strict output schema, one protocol.

    AnswerProvider.answer(request, budget, repair=None) -> ProviderResult

The provider sees only the question and the evidence package (E1..En). Its output must
match `AnswerOutput` exactly (strict JSON schema, `extra="forbid"`); citations are then
checked deterministically by `answer.validate`, never by a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from figurefootnote.providers.base import CallBudget, ProviderError, strip_nul

PROMPT_VERSION = "answer-v1"
KINDS = ("passage", "table", "figure", "page")


@dataclass
class EvidenceItem:
    id: str  # "E1", "E2", ... in rank order
    kind: str  # passage | table | figure | page
    document_key: str
    document_title: str
    page_no: int
    text: str  # verbatim evidence text (excerpt, caption, header rows ...)
    derived: str | None = None  # generated description / chart data: labelled, not evidence
    derived_model: str | None = None
    image: bytes | None = None  # PNG (crop or page render), already size-capped
    image_kind: str | None = None  # "crop" | "page_render"
    # For storage, citations and the UI (never sent to the model):
    meta: dict = field(default_factory=dict)


@dataclass
class AnswerRequest:
    question: str
    evidence: list[EvidenceItem]


@dataclass
class Repair:
    """What the repair request carries: the previous output and its hard errors."""

    previous_output: str
    errors: list[str]


@dataclass
class ProviderResult:
    output: dict  # validated AnswerOutput, as a dict
    usage: dict
    latency_ms: int
    attempts: int  # HTTP attempts, retries included
    cost_estimate: float | None = None
    model_reported: str | None = None
    raw: str = ""  # the model's JSON text, for the repair request and storage
    images_dropped: bool = False  # True after a capability error forced a text-only retry


class AnswerProvider(Protocol):
    provider: str
    model: str
    prompt_version: str
    hosted: bool
    supports_images: bool

    def answer(
        self, req: AnswerRequest, budget: CallBudget, repair: Repair | None = None
    ) -> ProviderResult: ...


# -- output schema --------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quote(_Strict):
    evidence: str  # "E3"
    quote: str  # verbatim from that item's text


class Claim(_Strict):
    text: str
    citations: list[str]
    quotes: list[Quote]


class AnswerOutput(_Strict):
    status: Literal["answered", "insufficient_evidence"]
    answer: str  # prose with [E#] markers
    claims: list[Claim]
    missing: str | None  # what the evidence lacks, when not answered


# The same schema for OpenAI's strict structured outputs (every field required; nullable
# fields as a type union).
JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "answer", "claims", "missing"],
    "properties": {
        "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
        "answer": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "citations", "quotes"],
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                    "quotes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["evidence", "quote"],
                            "properties": {
                                "evidence": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
        "missing": {"type": ["string", "null"]},
    },
}


def parse_output(raw: str | dict) -> dict:
    """Parse and schema-validate model output; ProviderError('invalid_output') otherwise."""
    import json

    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return strip_nul(AnswerOutput.model_validate(data).model_dump())
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        raise ProviderError("invalid_output", f"output does not match the schema: {e}") from None
