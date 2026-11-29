"""OpenAI Chat Completions over plain httpx, shared by the describer and the answerer.

    OpenAIChat.complete(body, budget, attempts) -> ChatReply

One call is one *logical* request: up to `max_transport_attempts` HTTP attempts, retried on
429, 408, 409, 5xx and network errors (honouring Retry-After, capped at 20 s). Each attempt
takes one unit of the run's CallBudget before it is sent. A 400 mentioning images is a
`capability` error (the model cannot take image input). Output is NUL-stripped. The key is
only ever placed in the Authorization header.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from figurefootnote.providers.base import CallBudget, ProviderError, add_usage, strip_nul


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
        self.max_transport_attempts = max_transport_attempts
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.Client(timeout=timeout_s)

    def __repr__(self) -> str:  # never show the key
        return f"OpenAIChat(url={self._url!r})"

    def cost(self, usage: dict) -> float | None:
        """Estimated USD, or None when prices are not configured."""
        pin, pout = self.prices
        if pin is None or pout is None:
            return None
        return (
            usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout
        ) / 1e6

    def post(self, body: dict, budget: CallBudget, attempts: list[int]) -> dict:
        """One logical request with transport retries, each attempt budgeted.
        `attempts[0]` is incremented per HTTP attempt (shared across logical requests)."""
        delay = 1.0
        err = ""
        for n in range(self.max_transport_attempts):
            if not budget.try_acquire():
                raise ProviderError("budget", "call budget exhausted", attempts[0])
            attempts[0] += 1
            try:
                r = self._client.post(self._url, json=body, headers=self._headers)
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}"
            else:
                if r.status_code == 200:
                    try:
                        return r.json()
                    except ValueError:  # e.g. a proxy's HTML error page
                        raise ProviderError(
                            "transport", f"HTTP 200 with a non-JSON body: {r.text[:200]!r}",
                            attempts[0],
                        ) from None  # fmt: skip
                msg = r.text[:300]
                if r.status_code == 400 and "image" in msg.lower():
                    raise ProviderError(
                        "capability", f"model rejected image input: {msg}", attempts[0]
                    )
                if r.status_code not in (408, 409, 429) and r.status_code < 500:
                    raise ProviderError("transport", f"HTTP {r.status_code}: {msg}", attempts[0])
                err = f"HTTP {r.status_code}"
                retry_after = r.headers.get("retry-after")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    delay = min(float(retry_after), 20.0)
            if n + 1 < self.max_transport_attempts:
                time.sleep(delay)
                delay = min(delay * 2, 20.0)
        raise ProviderError("transport", f"gave up after retries ({err})", attempts[0])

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
