"""Gemini answer adapter (generateContent over plain httpx, like the OpenAI one).

    POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
    header:  x-goog-api-key (never a ?key= query parameter, which would land in logs)
    body:    systemInstruction, one user turn (evidence text + inlineData PNG parts),
             generationConfig.responseMimeType=application/json + responseJsonSchema
             (the answer JSON schema), thinkingConfig.thinkingLevel from
             FF_ANSWER_REASONING_EFFORT

A blocked prompt (`promptFeedback.blockReason`) or a candidate stopped for SAFETY,
PROHIBITED_CONTENT, BLOCKLIST, SPII or RECITATION is a refusal. Thought parts are skipped;
thinking tokens count as output. Registered as `gemini` in `providers.registry`.
"""

from __future__ import annotations

import base64
from urllib.parse import quote

import httpx

from figurefootnote.answer.contract import JSON_SCHEMA, AnswerRequest, Repair
from figurefootnote.answer.hosted import HostedAnswerer, Reply, png_from_part, repair_text
from figurefootnote.answer.providers import SYSTEM_PROMPT, _evidence_parts
from figurefootnote.providers import policy, registry
from figurefootnote.providers.http_json import JsonPoster

LEVELS = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH"}
REFUSAL_REASONS = ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION")


def to_parts(parts: list[dict]) -> list[dict]:
    """OpenAI-style content parts → Gemini parts."""
    out: list[dict] = []
    for p in parts:
        if p["type"] == "text":
            out.append({"text": p["text"]})
        elif (png := png_from_part(p)) is not None:
            out.append(
                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png).decode()}}
            )
    return out


class GeminiAnswerProvider(HostedAnswerer):
    provider = "gemini"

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
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        client: httpx.Client | None = None,
        max_tokens: int = 16000,
    ) -> None:
        self.model, self.max_tokens = model, max_tokens
        self.level = LEVELS.get((effort or "").lower())
        self.prices = (price_input_per_mtok, price_output_per_mtok)
        url = f"{base_url.rstrip('/')}/models/{quote(model, safe='.-_')}:generateContent"
        self.http = JsonPoster(
            url,
            {"x-goog-api-key": api_key},
            timeout_s=timeout_s,
            max_transport_attempts=max_attempts_per_call,
            client=client,
        )

    def __repr__(self) -> str:  # never show the key
        return f"GeminiAnswerProvider(model={self.model!r})"

    def body(self, req: AnswerRequest, repair: Repair | None, images: bool) -> dict:
        contents: list[dict] = [{"role": "user", "parts": to_parts(_evidence_parts(req, images))}]
        if repair:
            if repair.previous_output:
                contents.append({"role": "model", "parts": [{"text": repair.previous_output}]})
            contents.append({"role": "user", "parts": [{"text": repair_text(req, repair)}]})
        config: dict = {
            "responseMimeType": "application/json",
            "responseJsonSchema": JSON_SCHEMA,
            "maxOutputTokens": self.max_tokens,
        }
        if self.level:
            config["thinkingConfig"] = {"thinkingLevel": self.level}
        return {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
            "generationConfig": config,
        }

    def read(self, data: dict) -> Reply:
        u = data.get("usageMetadata") or {}
        usage = {k: v for k, v in u.items() if isinstance(v, int) and not isinstance(v, bool)}
        usage["prompt_tokens"] = u.get("promptTokenCount", 0)
        usage["completion_tokens"] = u.get("candidatesTokenCount", 0) + u.get(
            "thoughtsTokenCount", 0
        )
        model = data.get("modelVersion")
        blocked = (data.get("promptFeedback") or {}).get("blockReason")
        if blocked:
            return Reply("", f"prompt blocked ({blocked})", None, usage, model)
        cand = (data.get("candidates") or [{}])[0]
        finish = cand.get("finishReason")
        if finish in REFUSAL_REASONS:
            return Reply("", f"response blocked ({finish})", finish, usage, model)
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return Reply(text, None, finish, usage, model)


def _gemini_answerer(settings, client: httpx.Client | None = None) -> GeminiAnswerProvider:
    return GeminiAnswerProvider(
        policy.api_key(settings, "gemini"),  # '' in local-only mode: blocked before any call
        settings.answer_model,
        effort=settings.answer_reasoning_effort or None,
        timeout_s=settings.answer_timeout_s,
        max_attempts_per_call=settings.answer_max_attempts_per_call,
        client=client,
    )


registry.register(registry.ProviderProfile("gemini", hosted=True), answerer=_gemini_answerer)
