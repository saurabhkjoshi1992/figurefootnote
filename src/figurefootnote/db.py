"""Postgres connections and a minimal SQL migration runner.

Migrations are plain numbered .sql files in figurefootnote/migrations. Each file runs
once, in its own transaction, under an advisory lock so two processes cannot migrate
concurrently.
"""

from __future__ import annotations

from importlib import resources

import psycopg
from psycopg.rows import dict_row

MIGRATION_LOCK = 0x6666_6D69  # arbitrary constant: "ffmi"


def connect(url: str, *, autocommit: bool = True, read_only: bool = False) -> psycopg.Connection:
    options = "-c default_transaction_read_only=on" if read_only else None
    return psycopg.connect(url, autocommit=autocommit, row_factory=dict_row, options=options)


def _migration_files() -> list[tuple[str, str]]:
    pkg = resources.files("figurefootnote") / "migrations"
    files = sorted(p for p in pkg.iterdir() if p.name.endswith(".sql"))
    return [(f.name.removesuffix(".sql"), f.read_text()) for f in files]


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply pending migrations; return the versions applied by this call."""
    applied_now: list[str] = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations")}
        for version, sql in _migration_files():
            if version in done:
                continue
            with conn.transaction():  # savepoint per file
                conn.execute(sql)
                conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
            applied_now.append(version)
    return applied_now
