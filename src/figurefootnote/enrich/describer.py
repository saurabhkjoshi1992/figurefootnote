"""Figure descriptions and chart data behind one provider contract.

    VisionDescriber.describe(png, context, budget) -> DescribeResult(output, usage, ...)

The output is JSON validated against `FigureDescription`. Invalid output is retried once
(a second model call), then reported as `invalid_output`. Implementations here:

  FakeDescriber    deterministic, for tests; no network
  OpenAIDescriber  Chat Completions with a strict JSON schema, over plain httpx

Every HTTP attempt takes one unit from the run's CallBudget, so retries count against
the cap too. Provider keys are SecretStr and never logged.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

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


@dataclass
class DescribeResult:
    output: dict
    usage: dict
    latency_ms: int
    attempts: int
    cost_estimate: float | None = None


class DescriberError(Exception):
    def __init__(self, kind: str, message: str, attempts: int = 0, usage: dict | None = None):
        super().__init__(message)
        # kind: invalid_output | transport | capability | budget
        self.kind, self.attempts, self.usage = kind, attempts, usage or {}


class CallBudget:
    """Thread-safe cap on model calls (and optionally estimated cost) for one run."""

    def __init__(self, max_calls: int, max_cost: float | None = None) -> None:
        self.max_calls, self.max_cost = max_calls, max_cost
        self.calls, self.cost = 0, 0.0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self.calls >= self.max_calls:
                return False
            if self.max_cost is not None and self.cost >= self.max_cost:
                return False
            self.calls += 1
            return True

    def add_cost(self, cost: float | None) -> None:
        if cost:
            with self._lock:
                self.cost += cost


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


def strip_nul(obj):
    """Remove NUL characters, which Postgres text and jsonb reject. Models do emit them:
    one NACA chart description contained "\\u0000" and, unhandled, failed the build."""
    if isinstance(obj, str):
        return obj.replace("\x00", "")
    if isinstance(obj, list):
        return [strip_nul(v) for v in obj]
    if isinstance(obj, dict):
        return {strip_nul(k): strip_nul(v) for k, v in obj.items()}
    return obj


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
        self.prices = (price_input_per_mtok, price_output_per_mtok)
        self.max_transport_attempts = max_transport_attempts
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.Client(timeout=timeout_s)

    def _cost(self, usage: dict) -> float | None:
        pin, pout = self.prices
        if pin is None or pout is None:
            return None
        return (
            usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout
        ) / 1e6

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

    def _post(self, body: dict, budget: CallBudget, attempts: list[int]) -> dict:
        """One logical request with transport retries (429/5xx/network), each budgeted."""
        delay = 1.0
        for n in range(self.max_transport_attempts):
            if not budget.try_acquire():
                raise DescriberError("budget", "call budget exhausted", attempts[0])
            attempts[0] += 1
            try:
                r = self._client.post(self._url, json=body, headers=self._headers)
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}"
            else:
                if r.status_code == 200:
                    return r.json()
                msg = r.text[:300]
                if r.status_code == 400 and "image" in msg.lower():
                    raise DescriberError(
                        "capability", f"model rejected image input: {msg}", attempts[0]
                    )
                if r.status_code not in (408, 409, 429) and r.status_code < 500:
                    raise DescriberError("transport", f"HTTP {r.status_code}: {msg}", attempts[0])
                err = f"HTTP {r.status_code}"
                retry_after = r.headers.get("retry-after")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = min(float(retry_after), 20.0)
            if n + 1 < self.max_transport_attempts:
                time.sleep(delay)
                delay = min(delay * 2, 20.0)
        raise DescriberError("transport", f"gave up after retries ({err})", attempts[0])

    def describe(self, png: bytes, context: FigureContext, budget: CallBudget) -> DescribeResult:
        body = self._body(png, context)
        attempts = [0]
        usage_total: dict[str, int] = {}
        t0 = time.monotonic()
        last_err = ""
        for _ in range(2):  # first try + one retry on invalid output
            try:
                data = self._post(body, budget, attempts)
            except DescriberError as e:  # keep what earlier, paid attempts consumed
                budget.add_cost(self._cost(usage_total))
                detail = f"{e} after {attempts[0]} call(s)" if attempts[0] else str(e)
                if last_err:
                    detail += f"; previous answer invalid: {last_err[:200]}"
                raise DescriberError(e.kind, detail, attempts[0], usage_total) from None
            for k, v in (data.get("usage") or {}).items():
                if isinstance(v, int):
                    usage_total[k] = usage_total.get(k, 0) + v
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            if msg.get("refusal"):
                last_err = f"refusal: {msg['refusal'][:200]}"
                continue
            try:
                out = validate_output(msg.get("content") or "")
            except ValueError as e:
                last_err = f"{e} (finish_reason={choice.get('finish_reason')})"
                continue
            usage_total["model_reported"] = data.get("model")  # exact snapshot served
            cost = self._cost(usage_total)
            budget.add_cost(cost)
            return DescribeResult(
                out, usage_total, int((time.monotonic() - t0) * 1000), attempts[0], cost
            )
        budget.add_cost(self._cost(usage_total))
        raise DescriberError("invalid_output", last_err[:500], attempts[0], usage_total)


def describer_from_settings(settings, client: httpx.Client | None = None) -> VisionDescriber | None:
    """The configured describer, or None when no provider is set."""
    if settings.vlm_provider is None:
        return None
    if settings.vlm_provider != "openai":
        raise ValueError(f"FF_VLM_PROVIDER={settings.vlm_provider} is not implemented in stage 2")
    if not settings.vlm_model:
        raise ValueError("FF_VLM_PROVIDER=openai needs FF_VLM_MODEL")
    key = settings.openai_api_key
    return OpenAIDescriber(
        key.get_secret_value() if key else "",
        settings.vlm_model,
        model_revision=settings.vlm_model_revision,
        timeout_s=settings.vlm_timeout_s,
        reasoning_effort=settings.vlm_reasoning_effort or None,
        price_input_per_mtok=settings.vlm_price_input_per_mtok,
        price_output_per_mtok=settings.vlm_price_output_per_mtok,
        client=client,
    )
