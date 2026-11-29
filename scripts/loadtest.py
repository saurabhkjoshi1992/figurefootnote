"""Load test of the answer API's admission control and of search, on this host.

No provider calls: answers come from a fake provider that sleeps for a fixed "model
latency", so the numbers measure this server (retrieval, packing, validation, storage,
admission control), not OpenAI. Search requests exercise the CPU-bound BGE query encoder.

    uv run python scripts/loadtest.py [--latency 2] [--levels 1,2,4,8,16]
                                      [--search-levels 1,2,4,8] [--out DIR]

It needs the Compose services and an ingested library (the `report` fixture at least).
The app runs in-process under uvicorn on a free local port with the configured FF_*
settings (FF_ANSWER_MAX_CONCURRENT, FF_ANSWER_MAX_WAITING, FF_ANSWER_QUEUE_TIMEOUT_S).
Answer rows it stores are tagged provider="loadtest" and deleted at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx
import uvicorn

from figurefootnote import db
from figurefootnote.answer.providers import FakeAnswerProvider
from figurefootnote.api.app import create_app
from figurefootnote.config import get_settings
from figurefootnote.index.embedding import BgeEmbedder

QUESTION = {"question": "What is the headcount in the East region?", "documents": ["report"]}
SEARCH = {"q": "quarterly revenue by region", "document": "report"}


class SleepyFake(FakeAnswerProvider):
    provider, model = "loadtest", "loadtest-fake"

    def __init__(self, latency_s: float) -> None:
        super().__init__()
        self.latency_s = latency_s

    def answer(self, req, budget, repair=None):
        time.sleep(self.latency_s)
        return super().answer(req, budget, repair)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    return round(vals[min(len(vals) - 1, round(p * (len(vals) - 1)))], 3)


def _burst(fn, n: int, concurrency: int) -> dict:
    """Fire n requests with `concurrency` clients at once; summarise the outcomes."""
    t0 = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(lambda _: fn(), range(n)))
    wall = time.monotonic() - t0
    ok = [r for r in results if r["status"] == 200]
    codes: dict[str, int] = {}
    for r in results:
        codes[str(r["status"])] = codes.get(str(r["status"]), 0) + 1
    lat_ok = [r["s"] for r in ok]
    rej = [r for r in results if r["status"] == 429]
    return {
        "requests": n,
        "concurrency": concurrency,
        "status": codes,
        "latency_ok_s": {
            "p50": _pct(lat_ok, 0.5),
            "p95": _pct(lat_ok, 0.95),
            "max": _pct(lat_ok, 1.0),
        },
        "latency_429_s": {
            "p50": _pct([r["s"] for r in rej], 0.5),
            "max": _pct([r["s"] for r in rej], 1.0),
        },
        "retry_after_s": sorted({r["retry_after"] for r in rej if r["retry_after"]}),
        "all_429_have_retry_after": all(r["retry_after"] for r in rej),
        "throughput_ok_per_s": round(len(ok) / wall, 3) if wall else None,
        "wall_s": round(wall, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--latency", type=float, default=2.0, help="fake model latency (s)")
    ap.add_argument("--levels", default="1,2,4,8,16", help="answer concurrency levels")
    ap.add_argument("--search-levels", default="1,2,4,8", help="search concurrency levels")
    ap.add_argument("--search-requests", type=int, default=24)
    ap.add_argument("--out", default="eval/runs")
    args = ap.parse_args(argv)

    settings = get_settings().model_copy(update={"answer_max_calls_per_day": None})
    embedder = BgeEmbedder.from_settings(settings)
    app = create_app(settings, embedder=embedder, answer_provider=SleepyFake(args.latency))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    client = httpx.Client(base_url=base, timeout=120)
    for _ in range(100):
        try:
            if client.get("/healthz").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)

    def ask() -> dict:
        t = time.monotonic()
        r = client.post("/api/answers", json=QUESTION)
        return {"status": r.status_code, "s": time.monotonic() - t,
                "retry_after": r.headers.get("retry-after")}  # fmt: skip

    def search() -> dict:
        t = time.monotonic()
        r = client.get("/api/search", params=SEARCH)
        return {"status": r.status_code, "s": time.monotonic() - t, "retry_after": None}

    report: dict = {
        "created_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "host": {
            "machine": platform.machine(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "gpu": "none (CPU only)",
        },
        "settings": {
            "fake_model_latency_s": args.latency,
            "answer_max_concurrent": settings.answer_max_concurrent,
            "answer_max_waiting": settings.answer_max_waiting,
            "answer_queue_timeout_s": settings.answer_queue_timeout_s,
            "embedding_threads": settings.embedding_threads,
        },
        "answers": [],
        "search": [],
    }
    try:
        search()  # warm-up: loads nothing new (embedder passed in), primes caches
        ask()
        for level in [int(x) for x in args.levels.split(",")]:
            report["answers"].append(_burst(ask, max(8, 2 * level), level))
            time.sleep(args.latency + 1)  # let the queue drain between levels
        for level in [int(x) for x in args.search_levels.split(",")]:
            report["search"].append(_burst(search, args.search_requests, level))
    finally:
        server.should_exit = True
        thread.join(10)
        with db.connect(settings.database_url) as conn:
            n = conn.execute("DELETE FROM answers WHERE provider = 'loadtest'").rowcount
        report["cleanup_deleted_answers"] = n

    out = Path(args.out) / f"{report['created_at']}-loadtest"
    out.mkdir(parents=True, exist_ok=True)
    (out / "loadtest.json").write_text(json.dumps(report, indent=2))
    lines = [f"# Load test {report['created_at']}", "",
             f"host {report['host']}; settings {report['settings']}", "",
             "## Answers (fake model latency, admission control)", "",
             "| clients | requests | status | ok p50 / p95 / max (s) | 429 p50 (s)"
             " | Retry-After | ok/s |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in report["answers"]:
        lo, lr = r["latency_ok_s"], r["latency_429_s"]
        lines.append(
            f"| {r['concurrency']} | {r['requests']} | {r['status']} | {lo['p50']} /"
            f" {lo['p95']} / {lo['max']} | {lr['p50']} | {r['retry_after_s'] or '–'}"
            f" | {r['throughput_ok_per_s']} |"
        )
    lines += [
        "",
        "## Search (BGE query encoding on CPU)",
        "",
        "| clients | requests | status | p50 / p95 / max (s) | req/s |",
        "|---|---|---|---|---|",
    ]
    for r in report["search"]:
        lo = r["latency_ok_s"]
        lines.append(f"| {r['concurrency']} | {r['requests']} | {r['status']} | {lo['p50']} /"
                     f" {lo['p95']} / {lo['max']} | {r['throughput_ok_per_s']} |")  # fmt: skip
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}; deleted {n} load-test answer rows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
