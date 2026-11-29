"""SQL for ingest jobs (browser uploads ingested by `figurefootnote worker`).

create(...)              the API, after the upload is in the object store
claim(conn, worker)      the worker: oldest queued job, FOR UPDATE SKIP LOCKED
set_progress / heartbeat / finish
mark_interrupted         running jobs whose worker stopped heart-beating
cancel / retry / dismiss the library page
get / recent / active_for_document / parse_seconds_per_page
"""

from __future__ import annotations

import json
from uuid import UUID

import psycopg

STALE_S = 120  # a running job with no heartbeat for this long has lost its worker
ACTIVE = ("queued", "running")

_COLS = (
    "id, status, filename, upload_object_key, sha256, bytes, page_count, document_key,"
    " title, describe_figures, phase, done, total, phase_started_at, heartbeat_at, worker,"
    " result, error, created_at, started_at, finished_at"
)


def create(conn: psycopg.Connection, *, job_id: UUID, filename: str, upload_object_key: str,
           sha256: str, nbytes: int, page_count: int | None, document_key: str | None,
           title: str | None, describe_figures: bool) -> dict:  # fmt: skip
    return conn.execute(
        "INSERT INTO ingest_jobs (id, filename, upload_object_key, sha256, bytes, page_count,"
        " document_key, title, describe_figures) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
        f" RETURNING {_COLS}",
        (
            job_id,
            filename,
            upload_object_key,
            sha256,
            nbytes,
            page_count,
            document_key,
            title,
            describe_figures,
        ),
    ).fetchone()


def claim(conn: psycopg.Connection, worker: str) -> dict | None:
    """Take the oldest queued job. SKIP LOCKED lets several workers share the queue."""
    with conn.transaction():
        row = conn.execute(
            "SELECT id FROM ingest_jobs WHERE status = 'queued'"
            " ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED"
        ).fetchone()
        if row is None:
            return None
        return conn.execute(
            "UPDATE ingest_jobs SET status = 'running', worker = %s, started_at = now(),"
            " heartbeat_at = now(), phase = NULL, done = NULL, total = NULL,"
            " phase_started_at = NULL, error = NULL, result = NULL"
            f" WHERE id = %s RETURNING {_COLS}",
            (worker, row["id"]),
        ).fetchone()


def set_progress(conn: psycopg.Connection, job_id: UUID, phase: str, done: int | None,
                 total: int | None) -> None:  # fmt: skip
    conn.execute(
        "UPDATE ingest_jobs SET"
        " phase_started_at = CASE WHEN phase IS DISTINCT FROM %s THEN now()"
        "                    ELSE phase_started_at END,"
        " phase = %s, done = %s, total = %s, heartbeat_at = now()"
        " WHERE id = %s AND status = 'running'",
        (phase, phase, done, total, job_id),
    )


def heartbeat(conn: psycopg.Connection, job_id: UUID) -> None:
    conn.execute(
        "UPDATE ingest_jobs SET heartbeat_at = now() WHERE id = %s AND status = 'running'",
        (job_id,),
    )


def finish(conn: psycopg.Connection, job_id: UUID, status: str, *, result: dict | None = None,
           error: str | None = None) -> None:  # fmt: skip
    conn.execute(
        "UPDATE ingest_jobs SET status = %s, result = %s, error = %s, finished_at = now(),"
        " heartbeat_at = now() WHERE id = %s",
        (status, json.dumps(result, default=str) if result is not None else None, error, job_id),
    )


def mark_interrupted(conn: psycopg.Connection, stale_s: float = STALE_S) -> list[UUID]:
    rows = conn.execute(
        "UPDATE ingest_jobs SET status = 'interrupted', finished_at = now(),"
        " error = 'the worker stopped while ingesting (restart it, then retry)'"
        " WHERE status = 'running' AND heartbeat_at < now() - make_interval(secs => %s)"
        " RETURNING id",
        (stale_s,),
    ).fetchall()
    return [r["id"] for r in rows]


def cancel(conn: psycopg.Connection, job_id: UUID) -> dict | None:
    """Cancel a queued job (a running Docling parse cannot be interrupted)."""
    return conn.execute(
        "UPDATE ingest_jobs SET status = 'cancelled', finished_at = now()"
        f" WHERE id = %s AND status = 'queued' RETURNING {_COLS}",
        (job_id,),
    ).fetchone()


def retry(conn: psycopg.Connection, job_id: UUID) -> dict | None:
    """Queue a failed or interrupted job again (its upload is kept until it succeeds)."""
    return conn.execute(
        "UPDATE ingest_jobs SET status = 'queued', created_at = now(), started_at = NULL,"
        " finished_at = NULL, phase = NULL, done = NULL, total = NULL, error = NULL,"
        " result = NULL WHERE id = %s AND status IN ('failed', 'interrupted')"
        f" RETURNING {_COLS}",
        (job_id,),
    ).fetchone()


def dismiss(conn: psycopg.Connection, job_id: UUID) -> dict | None:
    """Remove a finished job from the list; the caller deletes its upload object."""
    return conn.execute(
        "DELETE FROM ingest_jobs WHERE id = %s AND status NOT IN ('queued', 'running')"
        f" RETURNING {_COLS}",
        (job_id,),
    ).fetchone()


def get(conn: psycopg.Connection, job_id: UUID) -> dict | None:
    return conn.execute(f"SELECT {_COLS} FROM ingest_jobs WHERE id = %s", (job_id,)).fetchone()


def recent(conn: psycopg.Connection, limit: int = 10) -> list[dict]:
    """Active jobs first, then the most recent finished ones."""
    return conn.execute(
        f"SELECT {_COLS} FROM ingest_jobs"
        " ORDER BY (status IN ('queued', 'running')) DESC, created_at DESC LIMIT %s",
        (limit,),
    ).fetchall()


def active_with_sha(conn: psycopg.Connection, sha256: str) -> dict | None:
    return conn.execute(
        f"SELECT {_COLS} FROM ingest_jobs WHERE sha256 = %s AND status IN ('queued', 'running')"
        " LIMIT 1",
        (sha256,),
    ).fetchone()


def active_for_document(conn: psycopg.Connection, key: str) -> bool:
    """A queued/running job that targets this document (by key, or by bytes it owns)."""
    return (
        conn.execute(
            "SELECT 1 FROM ingest_jobs j WHERE j.status IN ('queued', 'running') AND"
            " (j.document_key = %s OR j.sha256 IN (SELECT v.sha256 FROM document_versions v"
            "  JOIN documents d ON d.id = v.document_id WHERE d.key = %s)) LIMIT 1",
            (key, key),
        ).fetchone()
        is not None
    )


def parse_seconds_per_page(conn: psycopg.Connection) -> float | None:
    """Median Docling parse time per page over this installation's builds: the basis of
    the (labelled) parse-time estimate. None before the first build."""
    row = conn.execute(
        "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY"
        "  (stats->>'parse_seconds')::float / (stats->>'pages')::float) AS s"
        " FROM builds WHERE stats ? 'parse_seconds' AND (stats->>'pages')::int > 0"
    ).fetchone()
    return float(row["s"]) if row and row["s"] is not None else None
