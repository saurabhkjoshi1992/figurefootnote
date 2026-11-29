"""Storage of answers and their citations (the only tables the API writes).

    insert(conn, record, citations) -> answer id     one transaction
    get(conn, id) -> answer with its citations        or None
    find_cached(conn, key) -> eval answer             completed eval answers only

The eval cache key is (question, evidence, provider, model, prompt, answer settings), all
hashed or NOT NULL, so distinct NULLs cannot defeat the partial unique index.
"""

from __future__ import annotations

import hashlib
import json
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from figurefootnote.enrich.describer import strip_nul

CACHE_KEY = (
    "question_norm_sha256",
    "evidence_sha256",
    "provider",
    "model",
    "prompt_version",
    "answer_settings_sha256",
)
_JSON = {"scope", "pinned", "evidence", "answer_settings", "output", "validation", "usage"}
_COLUMNS = (
    "question", "question_norm_sha256", "scope", "mode", "source", "pinned", "evidence",
    "evidence_sha256", "provider", "model", "model_reported", "prompt_version",
    "answer_settings", "answer_settings_sha256", "status", "answer_text", "output",
    "validation", "usage", "cost_estimate", "latency_ms", "attempts", "error",
)  # fmt: skip
_CITATION_COLUMNS = (
    "claim_ord", "marker", "evidence_ord", "element_id", "document_id", "build_id", "page_no",
    "bbox", "kind", "derived", "quote", "quote_verified", "numbers_supported",
)  # fmt: skip


def normalise_question(q: str) -> str:
    return " ".join(q.lower().split())


def question_sha256(q: str) -> str:
    return hashlib.sha256(normalise_question(q).encode("utf-8")).hexdigest()


def json_sha256(obj) -> str:
    """sha256 of canonical JSON (sorted keys, no whitespace)."""
    canon = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _value(col: str, v):
    if col in _JSON:
        return None if v is None else Jsonb(strip_nul(v))
    return strip_nul(v) if isinstance(v, str) else v


def insert(conn: psycopg.Connection, record: dict, citations: list[dict]) -> UUID:
    """Store one answer and its validated citations atomically. A completed eval answer
    whose cache key already exists is not stored twice: the existing id is returned."""
    cols = [c for c in _COLUMNS if c in record]
    with conn.transaction():
        row = conn.execute(
            f"INSERT INTO answers ({', '.join(cols)})"
            f" VALUES ({', '.join(['%s'] * len(cols))})"
            f" ON CONFLICT ({', '.join(CACHE_KEY)}) WHERE cached DO NOTHING RETURNING id",
            [_value(c, record[c]) for c in cols],
        ).fetchone()
        if row is None:  # a concurrent eval run stored the same completed answer
            return find_cached(conn, {k: record[k] for k in CACHE_KEY})["id"]
        aid = row["id"]
        for c in citations:
            conn.execute(
                f"INSERT INTO answer_citations (answer_id, {', '.join(_CITATION_COLUMNS)})"
                f" VALUES (%s, {', '.join(['%s'] * len(_CITATION_COLUMNS))})",
                [aid, *(_value(k, c.get(k)) for k in _CITATION_COLUMNS)],
            )
    return aid


def find_cached(conn: psycopg.Connection, key: dict) -> dict | None:
    row = conn.execute(
        "SELECT id FROM answers WHERE cached AND " + " AND ".join(f"{k} = %s" for k in CACHE_KEY),
        [key[k] for k in CACHE_KEY],
    ).fetchone()
    return get(conn, row["id"]) if row else None


def get(conn: psycopg.Connection, answer_id: UUID | str) -> dict | None:
    row = conn.execute("SELECT * FROM answers WHERE id = %s", (answer_id,)).fetchone()
    if row is None:
        return None
    row["citations"] = conn.execute(
        "SELECT ac.*, d.key AS document_key FROM answer_citations ac"
        " JOIN documents d ON d.id = ac.document_id"
        " WHERE ac.answer_id = %s ORDER BY ac.claim_ord, ac.evidence_ord",
        (answer_id,),
    ).fetchall()
    return row


def calls_in_window(conn: psycopg.Connection, provider: str, source: str,
                    hours: float = 24.0) -> tuple[int, float | None]:  # fmt: skip
    """Provider HTTP attempts recorded for `provider` and `source` in the last `hours`,
    and the seconds until the oldest of them leaves the window (None if there are none)."""
    row = conn.execute(
        "SELECT coalesce(sum(attempts), 0) AS n,"
        "  extract(epoch FROM min(created_at) + make_interval(secs => %s) - now()) AS frees_in"
        " FROM answers WHERE provider = %s AND source = %s AND attempts > 0"
        "  AND created_at > now() - make_interval(secs => %s)",
        (hours * 3600, provider, source, hours * 3600),
    ).fetchone()
    return int(row["n"]), (float(row["frees_in"]) if row["frees_in"] is not None else None)
