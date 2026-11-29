"""Anthropic answer adapter (Messages API over plain httpx, like the OpenAI one).

    POST https://api.anthropic.com/v1/messages
    headers: x-api-key, anthropic-version: 2026-10-21
    body:    system prompt, one user turn (evidence text + base64 PNG image blocks),
             output_config.format = the answer JSON schema (structured outputs),
             output_config.effort from FF_ANSWER_REASONING_EFFORT

Forced tool use (`tool_choice` any/tool) is rejected by current Claude models, so the JSON
comes from structured outputs. Thinking is left at the model's default (adaptive); only
text blocks are read. `stop_reason: "refusal"` is a refusal. On models that support it, a
server-side fallback (`fallbacks: "default"`) re-runs a declined request on another Claude
model inside the same call; the model that answered is recorded as `model_reported`.
Registered as `anthropic` in `providers.registry`.
"""

from __future__ import annotations

import httpx

from figurefootnote.answer.contract import JSON_SCHEMA, AnswerRequest, Repair
from figurefootnote.answer.hosted import HostedAnswerer, Reply, png_from_part, repair_text
from figurefootnote.answer.providers import SYSTEM_PROMPT, _evidence_parts
from figurefootnote.providers import policy, registry
from figurefootnote.providers.http_json import JsonPoster

API_VERSION = "2026-10-21"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def to_blocks(parts: list[dict]) -> list[dict]:
    """OpenAI-style content parts → Anthropic content blocks."""
    out: list[dict] = []
    for p in parts:
        if p["type"] == "text":
            out.append({"type": "text", "text": p["text"]})
        elif (png := png_from_part(p)) is not None:
            import base64

            out.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(png).decode(),
                    },
                }
            )
    return out


class AnthropicAnswerProvider(HostedAnswerer):
    provider = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        effort: str | None = "medium",
        timeout_s: float = 120.0,
        max_attempts_per_call: int = 3,
        price_input_per_mtok: float | None = None,
        price_output_per_mtok: float | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        client: httpx.Client | None = None,
        max_tokens: int = 16000,
    ) -> None:
        self.model, self.max_tokens = model, max_tokens
        self.effort = {"minimal": "low"}.get(effort or "", effort)
        if self.effort not in EFFORTS:
            self.effort = None
        self.prices = (price_input_per_mtok, price_output_per_mtok)
        headers = {"x-api-key": api_key, "anthropic-version": API_VERSION}
        self.fallback = model in FALLBACK_MODELS
        if self.fallback:
            headers["anthropic-beta"] = FALLBACK_BETA
        self.http = JsonPoster(
            base_url.rstrip("/") + "/messages",
            headers,
            timeout_s=timeout_s,
            max_transport_attempts=max_attempts_per_call,
            client=client,
        )

    def __repr__(self) -> str:  # never show the key
        return f"AnthropicAnswerProvider(model={self.model!r})"

    def body(self, req: AnswerRequest, repair: Repair | None, images: bool) -> dict:
        evidence = to_blocks(_evidence_parts(req, images))
        messages: list[dict] = [{"role": "user", "content": evidence}]
        if repair:
            if repair.previous_output:
                messages.append({"role": "assistant", "content": repair.previous_output})
            messages.append({"role": "user", "content": repair_text(req, repair)})
        config: dict = {"format": {"type": "json_schema", "schema": JSON_SCHEMA}}
        if self.effort:
            config["effort"] = self.effort
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": messages,
            "output_config": config,
        }
        if self.fallback:
            body["fallbacks"] = "default"
        return body

    def read(self, data: dict) -> Reply:
        blocks = data.get("content") or []
        # After a server-side fallback, only the blocks after the last switch point count.
        last = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
        text = "".join(b.get("text", "") for b in blocks[last + 1 :] if b.get("type") == "text")
        u = data.get("usage") or {}
        usage = {k: v for k, v in u.items() if isinstance(v, int) and not isinstance(v, bool)}
        usage["prompt_tokens"] = (
            u.get("input_tokens", 0)
            + u.get("cache_read_input_tokens", 0)
            + u.get("cache_creation_input_tokens", 0)
        )
        usage["completion_tokens"] = u.get("output_tokens", 0)
        refusal = None
        if data.get("stop_reason") == "refusal":
            d = data.get("stop_details") or {}
            category = d.get("category") or "unspecified"
            refusal = f"refused ({category}): {d.get('explanation') or ''}"
        return Reply(text, refusal, data.get("stop_reason"), usage, data.get("model"))


def _anthropic_answerer(settings, client: httpx.Client | None = None) -> AnthropicAnswerProvider:
    return AnthropicAnswerProvider(
        policy.api_key(settings, "anthropic"),  # '' in local-only mode: blocked before any call
        settings.answer_model,
        effort=settings.answer_reasoning_effort or None,
        timeout_s=settings.answer_timeout_s,
        max_attempts_per_call=settings.answer_max_attempts_per_call,
        client=client,
    )


registry.register(registry.ProviderProfile("anthropic", hosted=True), answerer=_anthropic_answerer)
