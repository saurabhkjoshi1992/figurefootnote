"""Answer models added from the web UI (table `answer_models`, 0.2.0).

The /ask picker offers the models configured in .env plus these, and nothing else; see
`providers.registry.answer_choices`. Validation lives here so the API and tests share it.
"""

from __future__ import annotations

import re

import psycopg

MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}")
MAX_ADDED = 50  # a list, not a catalogue


def added(conn: psycopg.Connection) -> list[tuple[str, str]]:
    """(provider, model) pairs added in the UI, oldest first."""
    rows = conn.execute(
        "SELECT provider, model FROM answer_models ORDER BY added_at, provider, model"
    ).fetchall()
    return [(r["provider"], r["model"]) for r in rows]


def check(provider: str, model: str, providers: list[str]) -> str | None:
    """Why this entry cannot be added, or None."""
    if provider not in providers:
        return f"unknown provider {provider!r} (available: {', '.join(providers)})"
    if not MODEL_RE.fullmatch(model):
        return (
            "a model ID is 1-128 characters: letters, digits and . _ : / @ + - "
            "(for example claude-sonnet-5-5)"
        )
    return None


def add(conn: psycopg.Connection, provider: str, model: str) -> bool:
    """True when added, False when it was already there. Raises ValueError when full."""
    (count,) = conn.execute("SELECT count(*) AS n FROM answer_models").fetchone().values()
    if count >= MAX_ADDED:
        raise ValueError(f"at most {MAX_ADDED} models can be added from the UI")
    cur = conn.execute(
        "INSERT INTO answer_models (provider, model) VALUES (%s, %s) ON CONFLICT DO NOTHING",
        (provider, model),
    )
    return cur.rowcount == 1


def remove(conn: psycopg.Connection, provider: str, model: str) -> bool:
    cur = conn.execute(
        "DELETE FROM answer_models WHERE provider = %s AND model = %s", (provider, model)
    )
    return cur.rowcount == 1
