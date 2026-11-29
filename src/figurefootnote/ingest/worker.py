"""The ingest worker: runs browser uploads through the same pipeline as `figurefootnote ingest`.

    figurefootnote worker [--once]

    loop: claim the oldest queued job (FOR UPDATE SKIP LOCKED)
          ─► download its upload from the object store into a temp dir
          ─► Ingestor.ingest(...) with progress written to the job row
          ─► done (upload deleted) | failed (upload kept, so the job can be retried)

Docling needs several GB of RAM and every core, so ingestion runs here and not in the web
process; the API only stores the upload and a queued row. One job at a time per worker.
Progress goes through `figurefootnote.progress` on the worker's own autocommit connection
(at most one write a second within a phase); a heartbeat thread keeps `heartbeat_at` fresh
while Docling parses, which reports nothing for minutes. A worker that dies leaves its job
'running' with a stale heartbeat; the next worker to start marks it 'interrupted'.
SIGTERM (docker stop) marks the current job 'interrupted' before exiting.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import socket
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from figurefootnote import db, progress
from figurefootnote.ingest import jobs
from figurefootnote.ingest.fetch import FetchError
from figurefootnote.pdf import PdfError

log = logging.getLogger(__name__)

HEARTBEAT_S = 30.0
DONE_OUTCOMES = ("new_version", "rebuilt", "duplicate", "ready", "stale_pipeline")


def build_ingestor(settings, store):
    """The Ingestor `figurefootnote ingest` uses (Docling + BGE + classifier + describer).
    Imported lazily: Docling pulls in torch."""
    from figurefootnote.index.service import BuildIndexer
    from figurefootnote.ingest.pipeline import Ingestor
    from figurefootnote.parsing.docling_parser import DoclingParser

    return Ingestor(
        settings, store, DoclingParser(settings), BuildIndexer.from_settings(settings, store)
    )


def safe_filename(name: str) -> str:
    """A file name safe to create in a temp dir; it also seeds the default document key."""
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-.") or "upload"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[-120:]


class _Reporter:
    """progress.report → the job row: every phase change, else at most once a second."""

    def __init__(self, conn, job_id, min_interval_s: float = 1.0) -> None:
        self.conn, self.job_id, self.min_interval_s = conn, job_id, min_interval_s
        self.phase: str | None = None
        self.last = 0.0

    def __call__(self, phase: str, done: int | None, total: int | None) -> None:
        now = time.monotonic()
        finished = done is not None and done == total
        if phase == self.phase and not finished and now - self.last < self.min_interval_s:
            return
        self.phase, self.last = phase, now
        jobs.set_progress(self.conn, self.job_id, phase, done, total)


class _Heartbeat:
    """Refreshes heartbeat_at from its own thread and connection."""

    def __init__(self, database_url: str, job_id, every_s: float = HEARTBEAT_S) -> None:
        self.url, self.job_id, self.every_s = database_url, job_id, every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ff-job-heartbeat", daemon=True)

    def _run(self) -> None:
        try:
            with db.connect(self.url) as conn:
                while not self._stop.wait(self.every_s):
                    jobs.heartbeat(conn, self.job_id)
        except Exception:
            log.exception("heartbeat thread stopped")

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def _result(res) -> dict:
    return {
        "outcome": res.outcome,
        "document_key": res.document_key,
        "build_id": res.build_id,
        "build_status": res.build_status,
        "message": res.message,
        "pages": (res.summary or {}).get("pages"),
    }


def process(job: dict, *, settings, store, ingestor, conn) -> str:
    """Ingest one claimed job; returns its final status."""
    describer = ingestor.indexer.describer
    try:
        with tempfile.TemporaryDirectory(prefix="ff-job-") as tmp:
            path = Path(tmp) / safe_filename(job["filename"])
            with path.open("wb") as f:
                for chunk in store.open(job["upload_object_key"]):
                    f.write(chunk)
            if not job["describe_figures"]:
                ingestor.indexer.describer = None  # cached descriptions are not reused either
            with (
                _Heartbeat(settings.database_url, job["id"]),
                progress.listening(_Reporter(conn, job["id"])),
            ):
                res = ingestor.ingest(
                    str(path),
                    document_key=job["document_key"],
                    title=job["title"],
                    source_label=f"upload:{job['filename']}",
                )
    except (FetchError, PdfError) as e:
        jobs.finish(conn, job["id"], "failed", error=f"rejected: {e}")
        return "failed"
    except Exception as e:
        log.exception("job %s failed", job["id"])
        jobs.finish(conn, job["id"], "failed", error=f"{type(e).__name__}: {e}"[:2000])
        return "failed"
    except BaseException:  # SIGTERM (SystemExit) or Ctrl-C mid-job
        jobs.finish(conn, job["id"], "interrupted", error="the worker was stopped mid-job")
        raise
    finally:
        ingestor.indexer.describer = describer
    if res.outcome in DONE_OUTCOMES:
        jobs.finish(conn, job["id"], "done", result=_result(res))
        try:
            store.delete_prefix(job["upload_object_key"])
        except Exception:
            log.warning("could not delete upload %s", job["upload_object_key"])
        return "done"
    jobs.finish(conn, job["id"], "failed", result=_result(res), error=res.message[:2000])
    return "failed"


def _sigterm(signum, frame):
    raise SystemExit(128 + signum)


def run(settings, store, *, ingestor_factory: Callable | None = None, once: bool = False,
        poll_s: float = 2.0, name: str | None = None) -> int:  # fmt: skip
    """Process queued jobs until stopped (or, with `once`, until the queue is empty)."""
    name = name or f"{socket.gethostname()}:{os.getpid()}"
    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _sigterm) if main else None
    try:
        return _loop(settings, store, ingestor_factory, once, poll_s, name)
    finally:
        if main:
            signal.signal(signal.SIGTERM, previous)


def _loop(settings, store, ingestor_factory, once: bool, poll_s: float, name: str) -> int:
    ingestor = None
    with db.connect(settings.database_url) as conn:
        lost = jobs.mark_interrupted(conn)
        if lost:
            log.warning("marked %d job(s) of a stopped worker as interrupted", len(lost))
        log.info("worker %s waiting for jobs", name)
        while True:
            job = jobs.claim(conn, name)
            if job is None:
                if once:
                    return 0
                time.sleep(poll_s)
                continue
            if ingestor is None:  # models load on the first job, not at start-up
                ingestor = (ingestor_factory or build_ingestor)(settings, store)
            log.info("job %s: %s", job["id"], job["filename"])
            status = process(job, settings=settings, store=store, ingestor=ingestor, conn=conn)
            log.info("job %s %s", job["id"], status)
