"""Admission control for model calls: a bounded number in flight, a bounded wait queue
with a deadline, per backend.

    adm = Admission("openai", max_active=2, max_waiting=4, queue_timeout_s=10)
    with adm.slot(cancelled=lambda: client_gone):   # Rejected / Cancelled if not admitted
        ... the provider call ...

A request is admitted at once while fewer than `max_active` are in flight and nobody is
waiting. Otherwise it joins a first-in-first-out queue, if fewer than `max_waiting` are
already waiting, for at most `queue_timeout_s`; a newcomer never overtakes a waiter.
A full queue or an expired wait raises `Rejected` with a Retry-After hint: the median of
recent service times, scaled by the queue ahead and clamped to 1–30 s (5 s before any
request has finished). `cancelled()` is polled while waiting, so a client that went away
never reaches the provider. Slots are released on every path.

One object per backend name (`for_backend`), so a local backend added later gets its own
limits and never queues behind a hosted one.
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class Rejected(Exception):
    """Not admitted: the wait queue is full or the wait timed out."""

    def __init__(self, reason: str, retry_after_s: int) -> None:
        super().__init__(reason)
        self.reason, self.retry_after_s = reason, retry_after_s


class Cancelled(Exception):
    """The caller went away while waiting; nothing was started."""


class Admission:
    POLL_S = 0.2  # how often a waiter re-checks `cancelled`

    def __init__(self, name: str, max_active: int, max_waiting: int, queue_timeout_s: float):
        self.name = name
        self.max_active, self.max_waiting = max_active, max_waiting
        self.queue_timeout_s = queue_timeout_s
        self.active = self.waiting = 0
        self._queue: deque[object] = deque()  # FIFO tickets of waiting requests
        self.counts = {"admitted": 0, "rejected_full": 0, "rejected_timeout": 0, "cancelled": 0}
        self._service_s: deque[float] = deque(maxlen=50)
        self._cond = threading.Condition()

    def retry_after(self) -> int:
        """Seconds a rejected client should wait before retrying."""
        with self._cond:
            if not self._service_s:
                return 5
            per_slot = statistics.median(self._service_s) / max(1, self.max_active)
            return max(1, min(30, math.ceil(per_slot * (self.waiting + 1))))

    def acquire(self, cancelled: Callable[[], bool] | None = None) -> None:
        with self._cond:
            if self.active < self.max_active and not self._queue:
                self.active += 1
                self.counts["admitted"] += 1
                return
            if self.waiting >= self.max_waiting:
                self.counts["rejected_full"] += 1
                full = True
            else:
                full = False
                ticket = object()
                self._queue.append(ticket)
                self.waiting += 1
                deadline = time.monotonic() + self.queue_timeout_s
                try:
                    while not (self._queue[0] is ticket and self.active < self.max_active):
                        if cancelled is not None and cancelled():
                            self.counts["cancelled"] += 1
                            raise Cancelled(f"{self.name}: client went away while queued")
                        left = deadline - time.monotonic()
                        if left <= 0:
                            self.counts["rejected_timeout"] += 1
                            break
                        self._cond.wait(min(left, self.POLL_S))
                    else:
                        self.active += 1
                        self.counts["admitted"] += 1
                        return
                finally:
                    self.waiting -= 1
                    self._queue.remove(ticket)
                    self._cond.notify_all()  # the next ticket may now be at the head
        # Rejected outside the lock (retry_after takes it again).
        if full:
            raise Rejected(f"{self.name}: answer queue is full", self.retry_after())
        raise Rejected(
            f"{self.name}: no slot within {self.queue_timeout_s:g} s", self.retry_after()
        )

    def release(self, service_s: float | None = None) -> None:
        with self._cond:
            self.active -= 1
            if service_s is not None:
                self._service_s.append(service_s)
            self._cond.notify_all()

    @contextmanager
    def slot(self, cancelled: Callable[[], bool] | None = None) -> Iterator[None]:
        self.acquire(cancelled)
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.release(time.monotonic() - t0)

    def snapshot(self) -> dict:
        with self._cond:
            return {
                "backend": self.name,
                "active": self.active,
                "waiting": self.waiting,
                "max_active": self.max_active,
                "max_waiting": self.max_waiting,
                "queue_timeout_s": self.queue_timeout_s,
                "median_service_s": round(statistics.median(self._service_s), 2)
                if self._service_s
                else None,
                **self.counts,
            }


class Backends:
    """One Admission per backend name, created on first use with the given limits."""

    def __init__(self, max_active: int, max_waiting: int, queue_timeout_s: float) -> None:
        self._limits = (max_active, max_waiting, queue_timeout_s)
        self._by_name: dict[str, Admission] = {}
        self._lock = threading.Lock()

    def for_backend(self, name: str) -> Admission:
        with self._lock:
            if name not in self._by_name:
                self._by_name[name] = Admission(name, *self._limits)
            return self._by_name[name]

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [a.snapshot() for a in self._by_name.values()]
