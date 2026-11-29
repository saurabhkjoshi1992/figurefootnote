"""OpenAI Chat Completions over plain httpx, shared by the describer and the answerer.

    OpenAIChat.complete(body, budget, attempts) -> ChatReply

One call is one *logical* request with budgeted transport retries; the retry, deadline and
Retry-After rules live in `providers/http_json.py`, shared with the other hosted adapters.
Output is NUL-stripped. The key is only ever placed in the Authorization header.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from figurefootnote.providers.base import CallBudget, add_usage, strip_nul
from figurefootnote.providers.http_json import JsonPoster


@dataclass
class ChatReply:
    content: str  # "" when the model refused
    refusal: str | None
    finish_reason: str | None
    usage: dict
    model_reported: str | None


class OpenAIChat:
    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float = 90.0,
        price_input_per_mtok: float | None = None,
        price_output_per_mtok: float | None = None,
        base_url: str = "https://api.openai.com/v1",
        client: httpx.Client | None = None,
        max_transport_attempts: int = 3,
    ) -> None:
        self.prices = (price_input_per_mtok, price_output_per_mtok)
        self._http = JsonPoster(
            base_url.rstrip("/") + "/chat/completions",
            {"Authorization": f"Bearer {api_key}"},
            timeout_s=timeout_s,
            max_transport_attempts=max_transport_attempts,
            client=client,
        )

    def __repr__(self) -> str:  # never show the key
        return f"OpenAIChat(url={self._http.url!r})"

    def cost(self, usage: dict) -> float | None:
        """Estimated USD, or None when prices are not configured."""
        pin, pout = self.prices
        if pin is None or pout is None:
            return None
        return (
            usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout
        ) / 1e6

    def post(self, body: dict, budget: CallBudget, attempts: list[int]) -> dict:
        """One logical request with budgeted transport retries (providers/http_json.py)."""
        return self._http.post(body, budget, attempts)

    def complete(self, body: dict, budget: CallBudget, attempts: list[int]) -> ChatReply:
        data = strip_nul(self.post(body, budget, attempts))
        usage: dict = {}
        add_usage(usage, data.get("usage"))
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return ChatReply(
            content=msg.get("content") or "",
            refusal=msg.get("refusal"),
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            model_reported=data.get("model"),
        )
