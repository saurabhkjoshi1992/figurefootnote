"""Named collections of documents: a scope for search and answers.

Collections are written by the CLI only (`figurefootnote collections ...`); the API reads
them. A collection lists documents, not builds: scope resolution always follows each
document's active index at request time, and answers pin what was used.
"""

from __future__ import annotations

from collections.abc import Sequence

import psycopg

from figurefootnote.ingest.fetch import KEY_RE


class UnknownScope(LookupError):
    """A collection or document key that does not exist."""


def create(conn: psycopg.Connection, key: str, title: str | None = None) -> bool:
    """Create a collection; False if it already exists."""
    if not KEY_RE.fullmatch(key):
        raise ValueError(f"invalid collection key {key!r} (lower-case letters, digits, . _ -)")
    row = conn.execute(
        "INSERT INTO collections (key, title) VALUES (%s, %s)"
        " ON CONFLICT (key) DO NOTHING RETURNING id",
        (key, title),
    ).fetchone()
    return row is not None


def _collection_id(conn: psycopg.Connection, key: str):
    row = conn.execute("SELECT id FROM collections WHERE key = %s", (key,)).fetchone()
    if row is None:
        raise UnknownScope(f"unknown collection: {key}")
    return row["id"]


def _document_ids(conn: psycopg.Connection, keys: Sequence[str]) -> list:
    rows = conn.execute(
        "SELECT id, key FROM documents WHERE key = ANY(%s)", (list(keys),)
    ).fetchall()
    missing = sorted(set(keys) - {r["key"] for r in rows})
    if missing:
        raise UnknownScope(f"unknown document(s): {', '.join(missing)}")
    return [r["id"] for r in rows]


def check_documents(conn: psycopg.Connection, keys: Sequence[str]) -> None:
    """UnknownScope unless every key names an existing document."""
    if keys:
        _document_ids(conn, keys)


def add(conn: psycopg.Connection, key: str, documents: Sequence[str]) -> int:
    """Add documents to a collection; returns how many were newly added."""
    with conn.transaction():
        cid = _collection_id(conn, key)
        n = 0
        for did in _document_ids(conn, documents):
            n += conn.execute(
                "INSERT INTO collection_documents (collection_id, document_id) VALUES (%s, %s)"
                " ON CONFLICT DO NOTHING",
                (cid, did),
            ).rowcount
        return n


def remove(conn: psycopg.Connection, key: str, documents: Sequence[str]) -> int:
    with conn.transaction():
        cid = _collection_id(conn, key)
        return conn.execute(
            "DELETE FROM collection_documents WHERE collection_id = %s AND document_id = ANY(%s)",
            (cid, _document_ids(conn, documents)),
        ).rowcount


def list_all(conn: psycopg.Connection) -> list[dict]:
    """Every collection with its document keys (sorted)."""
    return conn.execute(
        "SELECT c.key, c.title, c.created_at,"
        "  coalesce(array_agg(d.key ORDER BY d.key) FILTER (WHERE d.key IS NOT NULL), '{}')"
        "    AS documents"
        " FROM collections c"
        " LEFT JOIN collection_documents cd ON cd.collection_id = c.id"
        " LEFT JOIN documents d ON d.id = cd.document_id"
        " GROUP BY c.id ORDER BY c.key"
    ).fetchall()


def document_keys(conn: psycopg.Connection, key: str) -> list[str]:
    """Document keys of a collection; UnknownScope if the collection does not exist."""
    cid = _collection_id(conn, key)
    return [
        r["key"]
        for r in conn.execute(
            "SELECT d.key FROM collection_documents cd JOIN documents d ON d.id = cd.document_id"
            " WHERE cd.collection_id = %s ORDER BY d.key",
            (cid,),
        )
    ]
