"""One JSON POST with budgeted transport retries, shared by every hosted adapter.

    JsonPoster(url, headers, ...).post(body, budget, attempts) -> dict

One call is one *logical* request: up to `max_transport_attempts` HTTP attempts, retried
on 408, 409, 429, 5xx (Anthropic's 529 "overloaded" included) and network errors,
honouring Retry-After (capped at 20 s). Each attempt takes one unit of the run's
CallBudget before it is sent. With a budget deadline, no attempt starts with less than
MIN_ATTEMPT_S left, and attempt timeouts and retry waits shrink to the time left. A 400
that mentions images is a `capability` error (the model cannot take image input), which
the answerers turn into one text-only retry. Keys live only in `headers`, never in the URL.
"""

from __future__ import annotations

import time

import httpx

from figurefootnote.providers.base import CallBudget, ProviderError

MIN_ATTEMPT_S = 1.0  # with less time left before the deadline, no attempt starts


class JsonPoster:
    def __init__(
        self,
        url: str,
        headers: dict[str, str],
        *,
        timeout_s: float = 90.0,
        max_transport_attempts: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.url, self.timeout_s = url, timeout_s
        self.max_transport_attempts = max_transport_attempts
        self._headers = headers
        self._client = client or httpx.Client(timeout=timeout_s)

    def __repr__(self) -> str:  # never show the headers (they hold the key)
        return f"JsonPoster(url={self.url!r})"

    def post(self, body: dict, budget: CallBudget, attempts: list[int]) -> dict:
        """`attempts[0]` is incremented per HTTP attempt (shared across logical requests)."""
        delay = 1.0
        err = ""
        for n in range(self.max_transport_attempts):
            left = budget.remaining()
            if left is not None and left < MIN_ATTEMPT_S:  # no time for a useful attempt
                raise ProviderError("deadline", "request deadline reached", attempts[0])
            if not budget.try_acquire():
                raise ProviderError("budget", "call budget exhausted", attempts[0])
            attempts[0] += 1
            try:
                kw = {}
                if left is not None:  # timeouts never reach past the deadline
                    t = min(self.timeout_s, left)
                    kw = {"timeout": httpx.Timeout(t, connect=min(5.0, t))}
                r = self._client.post(self.url, json=body, headers=self._headers, **kw)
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
                left = budget.remaining()
                if left is not None and left <= delay:
                    raise ProviderError(
                        "deadline", f"request deadline reached ({err})", attempts[0]
                    )
                time.sleep(delay)
                delay = min(delay * 2, 20.0)
        raise ProviderError("transport", f"gave up after retries ({err})", attempts[0])
