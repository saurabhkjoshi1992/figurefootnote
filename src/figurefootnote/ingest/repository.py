"""All SQL used by ingestion and build management, in one place."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

# -- documents and versions ------------------------------------------------------------


def upsert_document(conn: psycopg.Connection, key: str, title: str | None) -> dict:
    return conn.execute(
        "INSERT INTO documents (key, title) VALUES (%s, %s)"
        " ON CONFLICT (key) DO UPDATE SET title = COALESCE(documents.title, EXCLUDED.title)"
        " RETURNING *",
        (key, title),
    ).fetchone()


def insert_document_if_absent(conn: psycopg.Connection, key: str, title: str | None) -> dict | None:
    """Create the document, or return None if the key is already taken."""
    return conn.execute(
        "INSERT INTO documents (key, title) VALUES (%s, %s)"
        " ON CONFLICT (key) DO NOTHING RETURNING *",
        (key, title),
    ).fetchone()


def find_version(conn: psycopg.Connection, sha256: str) -> dict | None:
    return conn.execute(
        "SELECT v.*, d.key AS document_key FROM document_versions v"
        " JOIN documents d ON d.id = v.document_id WHERE v.sha256 = %s",
        (sha256,),
    ).fetchone()


def insert_version(
    conn: psycopg.Connection,
    document_id: UUID,
    sha256: str,
    byte_size: int,
    page_count: int,
    source_object_key: str,
    source_uri: str,
    pdf_metadata: dict,
) -> tuple[dict, bool]:
    """Insert a version unless these bytes are already known. Returns (row, created)."""
    row = conn.execute(
        "INSERT INTO document_versions"
        " (document_id, sha256, byte_size, page_count, source_object_key, source_uri, pdf_metadata)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT (sha256) DO NOTHING RETURNING *",
        (
            document_id,
            sha256,
            byte_size,
            page_count,
            source_object_key,
            source_uri,
            Jsonb(pdf_metadata),
        ),
    ).fetchone()
    if row is not None:
        return row, True
    return find_version(conn, sha256), False


def active_build_for_document(conn: psycopg.Connection, document_id: UUID) -> dict | None:
    return conn.execute(
        "SELECT b.* FROM active_builds a JOIN builds b ON b.id = a.build_id"
        " WHERE a.document_id = %s",
        (document_id,),
    ).fetchone()


def log_request(
    conn: psycopg.Connection,
    *,
    source_uri: str,
    sha256: str | None,
    outcome: str,
    document_id: UUID | None = None,
    version_id: UUID | None = None,
    build_id: UUID | None = None,
    detail: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO ingest_requests"
        " (source_uri, sha256, document_id, document_version_id, build_id, outcome, detail)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (source_uri, sha256, document_id, version_id, build_id, outcome, detail),
    )


# -- builds ----------------------------------------------------------------------------


def lock_key(kind: str, ident: UUID | str) -> str:
    return f"figurefootnote:{kind}:{ident}"


def try_advisory_lock(conn: psycopg.Connection, key: str) -> bool:
    """Session-level lock: held until unlocked or the connection/process dies."""
    return conn.execute(
        "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS ok", (key,)
    ).fetchone()["ok"]


def advisory_unlock(conn: psycopg.Connection, key: str) -> None:
    conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


def create_build(
    conn: psycopg.Connection,
    build_id: UUID,
    version_id: UUID,
    *,
    pipeline_version: str,
    fingerprint: str,
    parser_name: str,
    parser_version: str,
    options: dict,
    ocr_engine: str | None,
) -> None:
    conn.execute(
        "INSERT INTO builds (id, document_version_id, status, pipeline_version,"
        " pipeline_fingerprint, parser_name, parser_version, pipeline_options, ocr_engine)"
        " VALUES (%s, %s, 'staging', %s, %s, %s, %s, %s, %s)",
        (
            build_id,
            version_id,
            pipeline_version,
            fingerprint,
            parser_name,
            parser_version,
            Jsonb(options),
            ocr_engine,
        ),
    )


def heartbeat(conn: psycopg.Connection, build_id: UUID) -> None:
    conn.execute("UPDATE builds SET heartbeat_at = now() WHERE id = %s", (build_id,))


def finish_staging(
    conn: psycopg.Connection, build_id: UUID, conversion_status: str, stats: dict
) -> None:
    conn.execute(
        "UPDATE builds SET conversion_status = %s, stats = %s, heartbeat_at = now() WHERE id = %s",
        (conversion_status, Jsonb(stats), build_id),
    )


def mark_validated(conn: psycopg.Connection, build_id: UUID, report: dict) -> None:
    conn.execute(
        "UPDATE builds SET status = 'validated', validation = %s"
        " WHERE id = %s AND status = 'staging'",
        (Jsonb(report), build_id),
    )


def mark_failed(
    conn: psycopg.Connection, build_id: UUID, error: str, report: dict | None = None
) -> None:
    conn.execute(
        "UPDATE builds SET status = 'failed', error = %s,"
        " validation = COALESCE(%s, validation), finished_at = now()"
        " WHERE id = %s AND status IN ('staging', 'validated')",
        (error[:4000], Jsonb(report) if report is not None else None, build_id),
    )


def _swap_pointer(conn: psycopg.Connection, document_id: UUID, build_id: UUID) -> UUID | None:
    """Point the document at build_id and update both builds' statuses (caller holds tx)."""
    prev = conn.execute(
        "SELECT build_id FROM active_builds WHERE document_id = %s", (document_id,)
    ).fetchone()
    prev_id = prev["build_id"] if prev else None
    if prev_id == build_id:
        return prev_id
    conn.execute(
        "INSERT INTO active_builds (document_id, build_id) VALUES (%s, %s)"
        " ON CONFLICT (document_id) DO UPDATE"
        " SET build_id = EXCLUDED.build_id, activated_at = now()",
        (document_id, build_id),
    )
    if prev_id:
        conn.execute("UPDATE builds SET status = 'superseded' WHERE id = %s", (prev_id,))
    conn.execute(
        "UPDATE builds SET status = 'active', activated_at = now(),"
        " finished_at = COALESCE(finished_at, now()) WHERE id = %s",
        (build_id,),
    )
    return prev_id


def _lock_build_document(conn: psycopg.Connection, build_id: UUID) -> dict:
    row = conn.execute(
        "SELECT d.id AS document_id, b.status, b.document_version_id FROM builds b"
        " JOIN document_versions v ON v.id = b.document_version_id"
        " JOIN documents d ON d.id = v.document_id"
        " WHERE b.id = %s FOR UPDATE OF d",
        (build_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"no build {build_id}")
    return row


def activate(conn: psycopg.Connection, build_id: UUID) -> UUID | None:
    """Operator override (`builds activate`): roll back or forward to any validated,
    ready or superseded build, without the newest-version rule or the regression gate.

    One transaction: lock the document row, swap the pointer, update both statuses.
    Readers see either the old build or the new one, never a mix. Returns the previous
    active build id, if any.
    """
    with conn.transaction():
        row = _lock_build_document(conn, build_id)
        if row["status"] not in ("validated", "ready", "superseded", "active"):
            raise ValueError(
                f"build {build_id} is {row['status']}; only validated, ready or "
                "superseded builds can be activated"
            )
        return _swap_pointer(conn, row["document_id"], build_id)


def build_quality(conn: psycopg.Connection, build_id: UUID) -> dict[str, float]:
    """Degradation rates used by validation and the regression gate (0 = perfect)."""
    r = conn.execute(
        "SELECT"
        " (SELECT count(*) FROM pages WHERE build_id = %(b)s) AS pages,"
        " (SELECT count(*) FROM pages WHERE build_id = %(b)s"
        "    AND extraction_status = 'parser_failed') AS failed_pages,"
        " (SELECT count(*) FROM elements WHERE build_id = %(b)s AND kind <> 'page_text')"
        "    AS elements,"
        " (SELECT count(*) FROM elements WHERE build_id = %(b)s AND payload ? 'dropped_bbox')"
        "    AS dropped,"
        " (SELECT count(*) FROM elements WHERE build_id = %(b)s"
        "    AND kind IN ('table', 'picture')) AS visual,"
        " (SELECT count(*) FROM elements WHERE build_id = %(b)s"
        "    AND kind IN ('table', 'picture') AND crop_status = 'page_fallback') AS fallback",
        {"b": build_id},
    ).fetchone()

    def rate(n: int, d: int) -> float:
        return round(n / d, 4) if d else 0.0

    return {
        "parser_failed_page_rate": rate(r["failed_pages"], r["pages"]),
        "dropped_bbox_rate": rate(r["dropped"], r["elements"]),
        "visual_fallback_rate": rate(r["fallback"], r["visual"]),
    }


@dataclass
class Activation:
    activated: bool
    status: str  # active | ready | failed
    previous_build_id: UUID | None
    reason: str
    gate: dict = field(default_factory=dict)


def activate_checked(
    conn: psycopg.Connection, build_id: UUID, *, allow_degraded: bool, tolerance: float
) -> Activation:
    """Activate a freshly validated build, if it should become the document's answer.

    Runs in one transaction holding the document row lock, so the checks see the
    current state even if another ingest activated something while we were parsing:
      1. the build must be for the document's newest version (by import time);
         otherwise it becomes 'ready' (valid, inactive; use `builds activate`).
      2. regression gate: no degradation rate may exceed the active build's by more
         than `tolerance`, unless allow_degraded. A first build has no baseline.
    """
    with conn.transaction():
        row = _lock_build_document(conn, build_id)
        if row["status"] != "validated":
            raise ValueError(f"build {build_id} is {row['status']}, expected validated")
        newest = conn.execute(
            "SELECT id FROM document_versions WHERE document_id = %s"
            " ORDER BY imported_at DESC, id DESC LIMIT 1",
            (row["document_id"],),
        ).fetchone()["id"]
        prev = conn.execute(
            "SELECT build_id FROM active_builds WHERE document_id = %s", (row["document_id"],)
        ).fetchone()
        prev_id = prev["build_id"] if prev else None
        if newest != row["document_version_id"]:
            conn.execute(
                "UPDATE builds SET status = 'ready', finished_at = now() WHERE id = %s",
                (build_id,),
            )
            return Activation(
                False,
                "ready",
                prev_id,
                "built for an older version of the document; left inactive "
                f"(run `figurefootnote builds activate {build_id}` to roll back to it)",
            )
        gate: dict = {"tolerance": tolerance, "new": build_quality(conn, build_id)}
        if prev_id is not None and prev_id != build_id:
            gate["active"] = build_quality(conn, prev_id)
            worse = [
                f"{k} {gate['new'][k]:.3f} > {gate['active'][k]:.3f}+{tolerance}"
                for k in gate["new"]
                if gate["new"][k] > gate["active"][k] + tolerance
            ]
            gate["regressions"] = worse
            if worse and not allow_degraded:
                reason = "regression gate: " + "; ".join(worse) + " (use --allow-degraded)"
                conn.execute(
                    "UPDATE builds SET status = 'failed', error = %s, finished_at = now(),"
                    " validation = COALESCE(validation, '{}'::jsonb) || jsonb_build_object("
                    "'gate', %s::jsonb) WHERE id = %s",
                    (reason, Jsonb(gate), build_id),
                )
                return Activation(False, "failed", prev_id, reason, gate)
        conn.execute(
            "UPDATE builds SET validation = COALESCE(validation, '{}'::jsonb)"
            " || jsonb_build_object('gate', %s::jsonb) WHERE id = %s",
            (Jsonb(gate), build_id),
        )
        prev_id = _swap_pointer(conn, row["document_id"], build_id)
        return Activation(True, "active", prev_id, "activated", gate)


def list_builds(conn: psycopg.Connection, document_key: str | None = None) -> list[dict]:
    return conn.execute(
        "SELECT b.id, d.key AS document_key, v.sha256, b.status, b.pipeline_fingerprint,"
        " b.started_at, b.finished_at, b.activated_at, b.error,"
        " (a.build_id = b.id) AS is_active,"
        " (SELECT count(*) FROM pages p WHERE p.build_id = b.id) AS pages,"
        " (SELECT count(*) FROM elements e WHERE e.build_id = b.id) AS elements"
        " FROM builds b JOIN document_versions v ON v.id = b.document_version_id"
        " JOIN documents d ON d.id = v.document_id"
        " LEFT JOIN active_builds a ON a.document_id = d.id"
        " WHERE (%s::text IS NULL OR d.key = %s) ORDER BY b.started_at",
        (document_key, document_key),
    ).fetchall()


def reap_abandoned(conn: psycopg.Connection) -> list[UUID]:
    """Mark staging/validated builds whose owner process is gone as 'abandoned'.

    The ingest process holds a session advisory lock on its build for the whole run.
    If we can take that lock, the owner's connection is gone (crash, kill -9, OOM),
    so the build can never finish. No timeouts or clocks involved.
    """
    reaped = []
    for row in conn.execute(
        "SELECT id FROM builds WHERE status IN ('staging', 'validated')"
    ).fetchall():
        key = lock_key("build", row["id"])
        if try_advisory_lock(conn, key):
            try:
                changed = conn.execute(
                    "UPDATE builds SET status = 'abandoned', finished_at = now(),"
                    " error = COALESCE(error, 'owner process exited before completion')"
                    " WHERE id = %s AND status IN ('staging', 'validated') RETURNING id",
                    (row["id"],),
                ).fetchone()
                if changed:  # it may have finished between the SELECT and the lock
                    reaped.append(row["id"])
            finally:
                advisory_unlock(conn, key)
    return reaped


def delete_build_rows(conn: psycopg.Connection, build_id: UUID) -> None:
    """Remove a failed/abandoned build's rows (cascades to pages, elements, artifacts)."""
    with conn.transaction():
        status = conn.execute("SELECT status FROM builds WHERE id = %s", (build_id,)).fetchone()
        if status is None or status["status"] not in ("failed", "abandoned"):
            raise ValueError(f"refusing to delete build {build_id} with status {status}")
        conn.execute("UPDATE pages SET render_artifact_id = NULL WHERE build_id = %s", (build_id,))
        conn.execute("DELETE FROM element_links WHERE build_id = %s", (build_id,))
        conn.execute("DELETE FROM elements WHERE build_id = %s", (build_id,))
        conn.execute("DELETE FROM pages WHERE build_id = %s", (build_id,))
        conn.execute("DELETE FROM artifacts WHERE build_id = %s", (build_id,))
        conn.execute("DELETE FROM builds WHERE id = %s", (build_id,))


# -- staged rows -------------------------------------------------------------------------


def insert_artifact(
    conn: psycopg.Connection,
    *,
    build_id: UUID,
    kind: str,
    object_key: str,
    content_type: str,
    byte_size: int,
    sha256: str,
    width_px: int | None = None,
    height_px: int | None = None,
) -> UUID:
    return conn.execute(
        "INSERT INTO artifacts (build_id, kind, object_key, content_type, byte_size, sha256,"
        " width_px, height_px) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (build_id, kind, object_key, content_type, byte_size, sha256, width_px, height_px),
    ).fetchone()["id"]


def insert_page(conn: psycopg.Connection, row: dict[str, Any]) -> UUID:
    cols = list(row)
    sql = (
        f"INSERT INTO pages ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
        " RETURNING id"
    )
    return conn.execute(sql, [row[c] for c in cols]).fetchone()["id"]


def insert_element(conn: psycopg.Connection, row: dict[str, Any]) -> None:
    row = {**row, "payload": Jsonb(row.get("payload") or {})}
    cols = list(row)
    sql = f"INSERT INTO elements ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
    conn.execute(sql, [row[c] for c in cols])


def insert_link(
    conn: psycopg.Connection, build_id: UUID, from_id: UUID, to_id: UUID, relation: str, method: str
) -> None:
    conn.execute(
        "INSERT INTO element_links (build_id, from_element_id, to_element_id, relation, method)"
        " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (build_id, from_id, to_id, relation, method),
    )


def build_summary(conn: psycopg.Connection, build_id: UUID) -> dict:
    pages = conn.execute(
        "SELECT extraction_status, count(*) AS n FROM pages WHERE build_id = %s"
        " GROUP BY extraction_status",
        (build_id,),
    ).fetchall()
    kinds = conn.execute(
        "SELECT kind, count(*) AS n FROM elements WHERE build_id = %s GROUP BY kind",
        (build_id,),
    ).fetchall()
    return {
        "pages_by_status": {r["extraction_status"]: r["n"] for r in pages},
        "elements_by_kind": {r["kind"]: r["n"] for r in kinds},
    }


def to_json(obj: Any) -> str:
    return json.dumps(obj, default=str, indent=2, sort_keys=True)
