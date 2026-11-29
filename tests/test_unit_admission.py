"""Stage 5, part B: admission control and request deadlines."""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from figurefootnote.providers.admission import Admission, Backends, Cancelled, Rejected
from figurefootnote.providers.base import CallBudget, ProviderError
from figurefootnote.providers.openai_chat import OpenAIChat

pytestmark = pytest.mark.unit


def test_admits_up_to_max_active_then_rejects_when_the_queue_is_full():
    adm = Admission("x", max_active=2, max_waiting=0, queue_timeout_s=5)
    adm.acquire()
    adm.acquire()
    with pytest.raises(Rejected) as e:
        adm.acquire()
    assert "queue is full" in str(e.value) and e.value.retry_after_s == 5  # no data yet
    snap = adm.snapshot()
    assert (snap["active"], snap["admitted"], snap["rejected_full"]) == (2, 2, 1)


def test_a_waiter_is_admitted_when_a_slot_frees_and_times_out_otherwise():
    adm = Admission("x", max_active=1, max_waiting=1, queue_timeout_s=0.3)
    adm.acquire()
    t0 = time.monotonic()
    with pytest.raises(Rejected) as e:
        adm.acquire()
    assert "no slot within 0.3 s" in str(e.value) and time.monotonic() - t0 >= 0.29
    assert adm.snapshot()["waiting"] == 0  # the waiter left the queue

    adm.queue_timeout_s = 5
    got = threading.Event()
    threading.Thread(target=lambda: (adm.acquire(), got.set())).start()
    time.sleep(0.1)
    assert not got.is_set() and adm.snapshot()["waiting"] == 1
    adm.release(2.0)
    assert got.wait(2) and adm.snapshot()["active"] == 1


def test_a_cancelled_waiter_never_takes_a_slot():
    adm = Admission("x", max_active=1, max_waiting=2, queue_timeout_s=5)
    adm.acquire()
    gone = threading.Event()
    threading.Timer(0.2, gone.set).start()
    with pytest.raises(Cancelled):
        adm.acquire(cancelled=gone.is_set)
    snap = adm.snapshot()
    assert (snap["active"], snap["waiting"], snap["cancelled"]) == (1, 0, 1)


def test_the_slot_is_released_on_errors_and_retry_after_follows_service_time():
    adm = Admission("x", max_active=1, max_waiting=0, queue_timeout_s=1)
    with pytest.raises(RuntimeError), adm.slot():
        raise RuntimeError("provider bug")
    assert adm.snapshot()["active"] == 0
    adm._service_s.clear()  # the failed call above recorded ~0 s
    adm._service_s.extend([8.0, 10.0, 12.0])  # observed service times
    adm.acquire()
    with pytest.raises(Rejected) as e:
        adm.acquire()
    assert e.value.retry_after_s == 10  # median 10 s, nobody waiting
    adm._service_s.extend([500.0] * 10)
    assert adm.retry_after() == 30  # clamped


def test_backends_are_independent():
    b = Backends(max_active=1, max_waiting=0, queue_timeout_s=1)
    b.for_backend("openai").acquire()
    b.for_backend("ollama").acquire()  # its own slot
    assert b.for_backend("openai") is b.for_backend("openai")
    with pytest.raises(Rejected):
        b.for_backend("openai").acquire()
    assert {s["backend"] for s in b.snapshot()} == {"openai", "ollama"}


def test_call_budget_deadline():
    assert CallBudget(5).remaining() is None and not CallBudget(5).expired()
    b = CallBudget(5, deadline_s=0.05)
    assert 0 < b.remaining() <= 0.05
    time.sleep(0.06)
    assert b.expired()


def test_openai_client_respects_the_deadline(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.extensions.get("timeout"))
        return httpx.Response(503)

    chat = OpenAIChat("k", client=httpx.Client(transport=httpx.MockTransport(handler)),
                      timeout_s=120)  # fmt: skip
    with pytest.raises(ProviderError) as e:
        chat.post({}, CallBudget(5, deadline_s=0), [0])
    assert e.value.kind == "deadline" and seen == []  # nothing sent after the deadline

    monkeypatch.setattr("figurefootnote.providers.http_json.time.sleep", lambda s: None)
    with pytest.raises(ProviderError) as e:
        chat.post({}, CallBudget(5, deadline_s=0.5), [0])
    assert e.value.kind == "deadline" and seen == []  # under 1 s left: nothing is sent

    attempts = [0]
    with pytest.raises(ProviderError) as e:
        chat.post({}, CallBudget(5, deadline_s=1.8), attempts)
    # Timeouts never exceed the time left. The sleeps are mocked (no time passes), so a
    # second attempt still fits; the next 2 s retry wait does not, so it stops there
    # instead of running past the deadline.
    assert e.value.kind == "deadline" and attempts == [2]
    assert seen[0]["read"] <= 1.8 and seen[0]["connect"] <= 1.8


def test_admission_is_first_in_first_out():
    adm = Admission("x", max_active=1, max_waiting=3, queue_timeout_s=5)
    adm.acquire()
    order, threads = [], []
    for name in ("first", "second"):
        t = threading.Thread(target=lambda n=name: (adm.acquire(), order.append(n)))
        t.start()
        threads.append(t)
        time.sleep(0.05)  # "first" is queued before "second"
    adm.release(1.0)
    time.sleep(0.3)
    assert order == ["first"]  # a slot freed: the head of the queue gets it
    # A newcomer never overtakes the waiter still queued.
    got_new = threading.Event()
    threading.Thread(target=lambda: (adm.acquire(), got_new.set())).start()
    time.sleep(0.1)
    adm.release(1.0)
    time.sleep(0.3)
    assert order == ["first", "second"] and not got_new.is_set()
    adm.release(1.0)
    assert got_new.wait(2)
