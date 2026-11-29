"""Figure descriptions and chart data behind one provider contract.

    VisionDescriber.describe(png, context, budget) -> DescribeResult(output, usage, ...)

The output is JSON validated against `FigureDescription`. Invalid output is retried once
(a second model call), then reported as `invalid_output`. Implementations here:

  FakeDescriber    deterministic, for tests; no network
  OpenAIDescriber  Chat Completions with a strict JSON schema, over plain httpx

Every HTTP attempt takes one unit from the run's CallBudget, so retries count against
the cap too. Provider keys are SecretStr and never logged. The HTTP transport, budget and
error type live in `figurefootnote.providers` and are shared with the answerer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from figurefootnote.providers import policy
from figurefootnote.providers.base import CallBudget, ProviderError, add_usage, strip_nul
from figurefootnote.providers.openai_chat import OpenAIChat

__all__ = ["CallBudget", "DescriberError", "strip_nul"]  # re-exported for stage-2 callers

PROMPT_VERSION = "describe-v1"


# -- output schema --------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Point(_Strict):
    x: str | None
    y: float | None
    y_text: str | None
    value_status: Literal["printed", "estimated", "unknown"]


class Series(_Strict):
    name: str | None
    points: list[Point]


class Axis(_Strict):
    label: str | None
    unit: str | None


class Chart(_Strict):
    chart_type: str
    x_axis: Axis
    y_axis: Axis
    series: list[Series]


class FigureDescription(_Strict):
    labels: list[str]
    description: str
    chart: Chart | None


def _nullable(t: str) -> dict:
    return {"type": [t, "null"]}


_AXIS = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "unit"],
    "properties": {"label": _nullable("string"), "unit": _nullable("string")},
}
# Hand-written: OpenAI's strict mode needs every property required, no defaults.
JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["labels", "description", "chart"],
    "properties": {
        "labels": {"type": "array", "items": {"type": "string"}},
        "description": {"type": "string"},
        "chart": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["chart_type", "x_axis", "y_axis", "series"],
                    "properties": {
                        "chart_type": {"type": "string"},
                        "x_axis": _AXIS,
                        "y_axis": _AXIS,
                        "series": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "points"],
                                "properties": {
                                    "name": _nullable("string"),
                                    "points": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": False,
                                            "required": ["x", "y", "y_text", "value_status"],
                                            "properties": {
                                                "x": _nullable("string"),
                                                "y": _nullable("number"),
                                                "y_text": _nullable("string"),
                                                "value_status": {
                                                    "type": "string",
                                                    "enum": ["printed", "estimated", "unknown"],
                                                },
                                            },
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
            ]
        },
    },
}

SYSTEM_PROMPT = """You describe one figure cropped from a PDF page so that it can be found by
search. Return JSON matching the schema.
- labels: 3-8 short keywords (figure type, subject, variables).
- description: 2-5 factual sentences: what the figure shows, axes and units, main trends or
  structure. Use only what is visible in the image or given as context. No speculation.
- chart: null unless the figure is a chart or plot with data values. For a chart, list each
  series and its points. Keep axis labels and units verbatim as printed.
  value_status per point:
    "printed"   the exact number is printed in the figure (a data label or annotation);
                put that text verbatim in y_text.
    "estimated" read from the geometry (bar height, line position); y is your estimate.
    "unknown"   the value cannot be determined.
  Never mark a value "printed" unless the number itself appears in the image."""


# -- contract -------------------------------------------------------------------------------


@dataclass
class FigureContext:
    page_no: int
    caption: str = ""
    printed_text: list[str] = field(default_factory=list)
    heading: str = ""

    def as_prompt(self) -> str:
        parts = [f"Page: {self.page_no}"]
        if self.heading:
            parts.append(f"Nearest heading: {self.heading}")
        if self.caption:
            parts.append(f"Caption: {self.caption}")
        if self.printed_text:
            parts.append(
                "Text printed inside the figure (from the PDF): " + " | ".join(self.printed_text)
            )
        return "\n".join(parts)

    def fingerprinted(self) -> dict:
        """The part of the context that keys the description cache. The page number is
        left out, so the same figure on another page or in another document reuses its
        description."""
        return {"caption": self.caption, "heading": self.heading, "printed_text": self.printed_text}

    def fingerprint(self) -> str:
        canon = json.dumps(self.fingerprinted(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def as_record(self) -> dict:
        """What was sent, page included (stored with the result for audit)."""
        return {"page_no": self.page_no, **self.fingerprinted()}


@dataclass
class DescribeResult:
    output: dict
    usage: dict
    latency_ms: int
    attempts: int
    cost_estimate: float | None = None


# The error type and call budget are shared with the answerer (providers/base.py);
# DescriberError keeps the stage-2 name.
DescriberError = ProviderError


class VisionDescriber(Protocol):
    provider: str
    model: str
    model_revision: str
    prompt_version: str
    hosted: bool
    supports_images: bool

    def describe(
        self, png: bytes, context: FigureContext, budget: CallBudget
    ) -> DescribeResult: ...


def validate_output(raw: str | dict) -> dict:
    """Parse and validate model output; raises ValueError on anything off-schema."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return strip_nul(FigureDescription.model_validate(data).model_dump())
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        raise ValueError(f"invalid describer output: {e}") from None


# -- fake -----------------------------------------------------------------------------------

_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


class FakeDescriber:
    """Deterministic: echoes the context. Optionally claims an invented 'printed' value."""

    provider, model, model_revision, prompt_version = "fake", "fake-describer", "1", PROMPT_VERSION
    hosted, supports_images = False, True

    def __init__(self, invent_printed: float | None = None, fail: bool = False) -> None:
        self.invent_printed, self.fail = invent_printed, fail
        self.calls = 0

    def describe(self, png: bytes, context: FigureContext, budget: CallBudget) -> DescribeResult:
        if not budget.try_acquire():
            raise DescriberError("budget", "call budget exhausted")
        self.calls += 1
        if self.fail:
            raise DescriberError("invalid_output", "fake failure", attempts=1)
        nums = [m.group() for t in context.printed_text for m in _NUM.finditer(t)]
        points = [
            {"x": f"p{i}", "y": float(n.replace(",", "")), "y_text": n, "value_status": "printed"}
            for i, n in enumerate(nums[:8])
        ]
        if self.invent_printed is not None:
            points.append(
                {
                    "x": "invented",
                    "y": self.invent_printed,
                    "y_text": f"{self.invent_printed:g}",
                    "value_status": "printed",
                }
            )
        out = {
            "labels": ["test figure"],
            "description": f"Test description of the figure on page {context.page_no}: "
            f"{context.caption or 'no caption'}",
            "chart": {
                "chart_type": "bar chart",
                "x_axis": {"label": None, "unit": None},
                "y_axis": {"label": None, "unit": None},
                "series": [{"name": "values", "points": points}],
            }
            if points
            else None,
        }
        return DescribeResult(validate_output(out), {"fake": True}, 0, 1)


# -- OpenAI ---------------------------------------------------------------------------------


class OpenAIDescriber:
    provider, prompt_version, hosted, supports_images = "openai", PROMPT_VERSION, True, True

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        model_revision: str = "",
        timeout_s: float = 90.0,
        reasoning_effort: str | None = "low",
        price_input_per_mtok: float | None = None,
        price_output_per_mtok: float | None = None,
        base_url: str = "https://api.openai.com/v1",
        client: httpx.Client | None = None,
        max_transport_attempts: int = 3,
    ) -> None:
        self.model, self.model_revision = model, model_revision
        self.reasoning_effort = reasoning_effort
        self.chat = OpenAIChat(
            api_key,
            timeout_s=timeout_s,
            price_input_per_mtok=price_input_per_mtok,
            price_output_per_mtok=price_output_per_mtok,
            base_url=base_url,
            client=client,
            max_transport_attempts=max_transport_attempts,
        )

    def _body(self, png: bytes, context: FigureContext) -> dict:
        image = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": context.as_prompt()},
                        {"type": "image_url", "image_url": {"url": image, "detail": "high"}},
                    ],
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "figure_description",
                    "strict": True,
                    "schema": JSON_SCHEMA,
                },
            },
            "max_completion_tokens": 6000,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def describe(self, png: bytes, context: FigureContext, budget: CallBudget) -> DescribeResult:
        body = self._body(png, context)
        attempts = [0]
        usage_total: dict[str, int] = {}
        t0 = time.monotonic()
        last_err = ""
        for _ in range(2):  # first try + one retry on invalid output
            try:
                reply = self.chat.complete(body, budget, attempts)
            except DescriberError as e:  # keep what earlier, paid attempts consumed
                budget.add_cost(self.chat.cost(usage_total))
                detail = f"{e} after {attempts[0]} call(s)" if attempts[0] else str(e)
                if last_err:
                    detail += f"; previous answer invalid: {last_err[:200]}"
                raise DescriberError(e.kind, detail, attempts[0], usage_total) from None
            add_usage(usage_total, reply.usage)
            if reply.refusal:
                last_err = f"refusal: {reply.refusal[:200]}"
                continue
            try:
                out = validate_output(reply.content)
            except ValueError as e:
                last_err = f"{e} (finish_reason={reply.finish_reason})"
                continue
            usage_total["model_reported"] = reply.model_reported  # exact snapshot served
            cost = self.chat.cost(usage_total)
            budget.add_cost(cost)
            return DescribeResult(
                out, usage_total, int((time.monotonic() - t0) * 1000), attempts[0], cost
            )
        budget.add_cost(self.chat.cost(usage_total))
        raise DescriberError("invalid_output", last_err[:500], attempts[0], usage_total)


def describer_from_settings(settings, client: httpx.Client | None = None) -> VisionDescriber | None:
    """The configured describer, or None when no provider is set."""
    if settings.vlm_provider is None:
        return None
    if settings.vlm_provider != "openai":
        raise ValueError(f"FF_VLM_PROVIDER={settings.vlm_provider} is not implemented in stage 2")
    if not settings.vlm_model:
        raise ValueError("FF_VLM_PROVIDER=openai needs FF_VLM_MODEL")
    return OpenAIDescriber(
        policy.api_key(settings, "openai"),  # '' in local-only mode: blocked before any call
        settings.vlm_model,
        model_revision=settings.vlm_model_revision,
        timeout_s=settings.vlm_timeout_s,
        reasoning_effort=settings.vlm_reasoning_effort or None,
        price_input_per_mtok=settings.vlm_price_input_per_mtok,
        price_output_per_mtok=settings.vlm_price_output_per_mtok,
        client=client,
    )
