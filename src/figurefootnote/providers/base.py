"""Types shared by every provider adapter (describer, answerer)."""

from __future__ import annotations

import threading
import time


class ProviderError(Exception):
    """A model call that produced no usable result.

    kind: invalid_output | transport | capability | budget | refusal
    attempts: HTTP attempts made (each one took a unit of the run's CallBudget)
    usage: provider-reported token usage of those attempts, summed
    """

    def __init__(self, kind: str, message: str, attempts: int = 0, usage: dict | None = None):
        super().__init__(message)
        self.kind, self.attempts, self.usage = kind, attempts, usage or {}


class CallBudget:
    """Thread-safe cap on model calls (and optionally estimated cost) for one run. Every
    HTTP attempt takes one unit, so retries count against the cap too.

    `deadline_s` (optional) bounds wall time from creation: adapters start no attempt
    after it and shorten their timeouts to what is left (`remaining`)."""

    def __init__(
        self, max_calls: int, max_cost: float | None = None, deadline_s: float | None = None
    ) -> None:
        self.max_calls, self.max_cost = max_calls, max_cost
        self.calls, self.cost = 0, 0.0
        self.deadline = time.monotonic() + deadline_s if deadline_s is not None else None
        self._lock = threading.Lock()

    def remaining(self) -> float | None:
        """Seconds left before the deadline (None: no deadline)."""
        return None if self.deadline is None else self.deadline - time.monotonic()

    def expired(self) -> bool:
        left = self.remaining()
        return left is not None and left <= 0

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


def add_usage(total: dict, usage: dict | None) -> None:
    """Sum integer usage fields (nested token-detail dicts are not summed)."""
    for k, v in (usage or {}).items():
        if isinstance(v, int) and not isinstance(v, bool):
            total[k] = total.get(k, 0) + v
