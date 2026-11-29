"""Shared parts of the Anthropic and Gemini answer adapters (0.2.0).

Both adapters send the same system prompt, evidence and output schema as the OpenAI one
(`answer/providers.py`, left unchanged so its requests stay byte-identical), and their
answers go through the same parser and citation validator. What differs per provider is
only the request body and how the reply is read; the rest lives here:

    HostedAnswerer.answer(req, budget, repair)
        body(req, repair, images) ─► post ─► read(reply) ─► Reply
        a capability error (model takes no images) ─► one text-only retry
        refusal ─► ProviderError('refusal'); unparsable ─► ProviderError('invalid_output')
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass

from figurefootnote.answer.contract import (
    PROMPT_VERSION,
    AnswerRequest,
    ProviderResult,
    Repair,
    parse_output,
)
from figurefootnote.providers.base import CallBudget, ProviderError, strip_nul
from figurefootnote.providers.http_json import JsonPoster

DATA_URL_PREFIX = "data:image/png;base64,"


@dataclass
class Reply:
    content: str  # the model's JSON text ("" when refused)
    refusal: str | None
    finish_reason: str | None
    usage: dict  # provider fields plus prompt_tokens / completion_tokens (as OpenAI's)
    model_reported: str | None


def repair_text(req: AnswerRequest, repair: Repair) -> str:
    ids = ", ".join(it.id for it in req.evidence)
    return (
        "Your previous output failed validation:\n- "
        + "\n- ".join(repair.errors)
        + f"\nReturn corrected JSON. The only valid IDs are: {ids}."
    )


def png_from_part(part: dict) -> bytes | None:
    """The PNG bytes of an OpenAI-style image part built by `_evidence_parts`."""
    url = (part.get("image_url") or {}).get("url", "")
    if not url.startswith(DATA_URL_PREFIX):
        return None
    return base64.b64decode(url[len(DATA_URL_PREFIX) :])


class HostedAnswerer:
    """Subclasses set `provider`, build `self.http` (a JsonPoster) and implement
    `body(req, repair, images)` and `read(data) -> Reply`."""

    provider = ""
    prompt_version, hosted, supports_images = PROMPT_VERSION, True, True
    http: JsonPoster
    model: str
    prices: tuple[float | None, float | None] = (None, None)

    def body(self, req: AnswerRequest, repair: Repair | None, images: bool) -> dict:
        raise NotImplementedError

    def read(self, data: dict) -> Reply:
        raise NotImplementedError

    def cost(self, usage: dict) -> float | None:
        pin, pout = self.prices
        if pin is None or pout is None:
            return None
        tokens_in, tokens_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        return (tokens_in * pin + tokens_out * pout) / 1e6

    def _call(self, body: dict, budget: CallBudget, attempts: list[int]) -> Reply:
        return self.read(strip_nul(self.http.post(body, budget, attempts)))

    def answer(
        self, req: AnswerRequest, budget: CallBudget, repair: Repair | None = None
    ) -> ProviderResult:
        t0 = time.monotonic()
        attempts = [0]
        images = any(it.image for it in req.evidence)
        dropped = False
        try:
            try:
                reply = self._call(self.body(req, repair, images), budget, attempts)
            except ProviderError as e:
                if e.kind != "capability" or not images:
                    raise
                dropped = True  # the text-only retry replaces the failed request
                reply = self._call(self.body(req, repair, False), budget, attempts)
        except ProviderError as e:
            raise ProviderError(e.kind, str(e), attempts[0], e.usage) from None
        cost = self.cost(reply.usage)
        budget.add_cost(cost)
        if reply.refusal:
            raise ProviderError("refusal", reply.refusal[:500], attempts[0], reply.usage)
        try:
            out = parse_output(reply.content)
        except ProviderError as e:
            msg = f"{e} (finish_reason={reply.finish_reason})"
            raise ProviderError("invalid_output", msg, attempts[0], reply.usage) from None
        return ProviderResult(
            out,
            reply.usage,
            int((time.monotonic() - t0) * 1000),
            attempts[0],
            cost,
            reply.model_reported,
            reply.content,
            dropped,
        )
