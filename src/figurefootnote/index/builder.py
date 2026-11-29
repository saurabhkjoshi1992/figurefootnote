"""Build and validate one index version over one build.

    index_versions row (staging, advisory-locked by this process)
      ─► load build content + derived annotations ─► chunk_build
      ─► insert representations + representation_evidence
      ─► embed in batches ─► COPY into embeddings_768
      ─► validate ─► status ready | failed

Search never reads a staging or ready index; it follows active_indexes only, which is
swapped by repository.activate_checked / activate / activate_index.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from uuid import UUID, uuid4

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from figurefootnote import progress
from figurefootnote.enrich.enrich import load_annotations
from figurefootnote.index.chunking import CHUNKER_VERSION, BuildContent, Rep, chunk_build
from figurefootnote.index.embedding import Embedder, to_pgvector
from figurefootnote.ingest import repository as repo

log = logging.getLogger(__name__)

NORM_TOLERANCE = 0.01
SELF_RETRIEVAL_SAMPLE = 5
SELF_RETRIEVAL_TOP = 3
NEAR_TIE = 0.01  # cosine distance
ALIGNMENT_MIN = 0.999


@dataclass
class IndexResult:
    index_version_id: UUID
    ok: bool
    validation: dict
    stats: dict = field(default_factory=dict)


def load_content(
    conn: psycopg.Connection, build_id: UUID, *, descriptions: bool = True
) -> BuildContent:
    """Rows the chunkers read. descriptions=False leaves generated figure descriptions out
    (an index-level ablation: classification and printed text stay)."""
    pages = conn.execute(
        "SELECT id, page_no, raw_text, extraction_status FROM pages"
        " WHERE build_id = %s ORDER BY page_no",
        (build_id,),
    ).fetchall()
    elements = conn.execute(
        "SELECT e.id, e.page_id, p.page_no, e.seq, e.kind, e.content_layer, e.text, e.payload"
        " FROM elements e JOIN pages p ON p.id = e.page_id"
        " WHERE e.build_id = %s ORDER BY e.seq",
        (build_id,),
    ).fetchall()
    links = conn.execute(
        "SELECT from_element_id, to_element_id, relation FROM element_links WHERE build_id = %s",
        (build_id,),
    ).fetchall()
    annotations = load_annotations(conn, build_id)
    if not descriptions:
        for a in annotations.values():
            a.pop("description", None)
            a.pop("description_model", None)
            a.pop("description_stale", None)
    return BuildContent(pages, elements, links, annotations)


def _insert_reps(conn: psycopg.Connection, iv_id: UUID, fts: str, reps: list[Rep]) -> list[int]:
    ids = []
    with conn.transaction():
        for ord_, r in enumerate(reps):
            rid = conn.execute(
                "INSERT INTO representations (index_version_id, page_id, ord, kind, text,"
                " fts_config, method, token_count, derived_from_model, meta)"
                " VALUES (%s, %s, %s, %s, %s, %s::regconfig, %s, %s, %s, %s) RETURNING id",
                (
                    iv_id,
                    r.page_id,
                    ord_,
                    r.kind,
                    r.text,
                    fts,
                    r.method,
                    r.token_count,
                    r.derived_from_model,
                    Jsonb(r.meta),
                ),
            ).fetchone()["id"]
            ids.append(rid)
        with conn.cursor().copy(
            "COPY representation_evidence (representation_id, element_id, ord) FROM STDIN"
        ) as cp:
            for rid, r in zip(ids, reps, strict=True):
                for i, eid in enumerate(r.element_ids):
                    cp.write_row((rid, eid, i))
    return ids


def _insert_embeddings(
    conn: psycopg.Connection, iv_id: UUID, ids: list[int], reps: list[Rep], embedder: Embedder
) -> float:
    t0 = time.monotonic()
    step = 256  # rows embedded and written per round trip
    for i in range(0, len(reps), step):
        progress.report("index", i, len(reps))
        vecs = embedder.embed_passages([r.text for r in reps[i : i + step]])
        with (
            conn.transaction(),
            conn.cursor().copy(
                "COPY embeddings_768 (representation_id, index_version_id, embedding) FROM STDIN"
            ) as cp,
        ):
            for rid, v in zip(ids[i : i + step], vecs, strict=True):
                cp.write_row((rid, iv_id, to_pgvector(v)))
    progress.report("index", len(reps), len(reps))
    return time.monotonic() - t0


def self_retrieval_outcome(own_id: int, own_d: float, top: list[dict],
                           evidence: dict[int, list]) -> str:  # fmt: skip
    """hit | near_tie | sibling_tie | miss for one sampled representation.

    `top`: the exact top-k by distance ({id, d}); `evidence`: representation id -> its
    evidence element ids. A sibling tie: every representation ranked above it shares an
    evidence element with it (chunks of one table or figure), so the order among them
    says nothing about misattached vectors."""
    if own_id in {t["id"] for t in top}:
        return "hit"
    if top and own_d <= top[-1]["d"] + NEAR_TIE:
        return "near_tie"
    mine = set(evidence.get(own_id) or ())
    if top and mine and all(mine & set(evidence.get(t["id"]) or ()) for t in top):
        return "sibling_tie"
    return "miss"


def validate_index(conn: psycopg.Connection, iv_id: UUID, build_id: UUID, embedder) -> dict:
    errors: list[str] = []
    checks: dict = {}
    r = conn.execute(
        "SELECT"
        " (SELECT count(*) FROM pages WHERE build_id = %(b)s) AS pages,"
        " (SELECT count(DISTINCT page_id) FROM representations"
        "   WHERE index_version_id = %(i)s) AS pages_covered,"
        " (SELECT count(*) FROM representations WHERE index_version_id = %(i)s) AS reps,"
        " (SELECT count(*) FROM embeddings_768 WHERE index_version_id = %(i)s) AS embeddings,"
        " (SELECT count(*) FROM embeddings_768 WHERE index_version_id = %(i)s"
        "   AND abs(vector_norm(embedding) - 1) > %(tol)s) AS bad_norms,"
        " (SELECT count(*) FROM elements e WHERE e.build_id = %(b)s"
        "   AND e.kind IN ('table', 'picture') AND NOT EXISTS ("
        "     SELECT 1 FROM representation_evidence re JOIN representations x"
        "       ON x.id = re.representation_id"
        "     WHERE re.element_id = e.id AND x.index_version_id = %(i)s)) AS visual_uncovered",
        {"b": build_id, "i": iv_id, "tol": NORM_TOLERANCE},
    ).fetchone()
    checks.update(r)
    if r["pages_covered"] < r["pages"]:
        errors.append(f"{r['pages'] - r['pages_covered']} page(s) without a representation")
    if r["visual_uncovered"]:
        errors.append(f"{r['visual_uncovered']} table/picture element(s) not covered")
    if r["embeddings"] != r["reps"]:
        errors.append(f"{r['embeddings']} embeddings for {r['reps']} representations")
    if r["bad_norms"]:
        errors.append(f"{r['bad_norms']} vector(s) with norm outside 1±{NORM_TOLERANCE}")

    # Sampled checks (exact scans, so they test content and vectors, not HNSW):
    #  1. alignment: each sampled text, re-embedded as a passage, matches its stored
    #     vector (cosine >= ALIGNMENT_MIN). Catches vectors attached to the wrong row.
    #  2. self-retrieval: the text embedded as a query ranks its own representation in
    #     the top 3, or within NEAR_TIE of the 3rd result. Near-ties are reported, not
    #     failed: OCR'd number tables can be genuinely indistinguishable to BGE. So are
    #     "sibling ties": everything ranked above it is another chunk of the same evidence
    #     element (row groups of one table repeat its caption and header). A miss against
    #     any unrelated representation still fails (see `self_retrieval_outcome`).
    sample = conn.execute(
        "SELECT r.id, r.text, e.embedding::text AS emb FROM representations r"
        " JOIN embeddings_768 e ON e.representation_id = r.id"
        " WHERE r.index_version_id = %s AND length(r.text) > 40 ORDER BY r.ord",
        (iv_id,),
    ).fetchall()
    if sample:
        step = max(1, len(sample) // SELF_RETRIEVAL_SAMPLE)
        picked = sample[::step][:SELF_RETRIEVAL_SAMPLE]
        fresh = embedder.embed_passages([x["text"] for x in picked])
        misaligned, misses, near_ties = [], [], []
        for x, vec in zip(picked, fresh, strict=True):
            stored = np.array(json.loads(x["emb"]), dtype=np.float32)
            if float(stored @ vec) < ALIGNMENT_MIN:
                misaligned.append(x["id"])
            q = to_pgvector(embedder.embed_query(x["text"][:2000]))
            with conn.transaction():
                conn.execute("SET LOCAL enable_indexscan = off")  # exact, never HNSW
                top = conn.execute(
                    "SELECT representation_id AS id, embedding <=> %s::vector AS d"
                    " FROM embeddings_768 WHERE index_version_id = %s"
                    " ORDER BY d, representation_id LIMIT %s",
                    (q, iv_id, SELF_RETRIEVAL_TOP),
                ).fetchall()
                own = conn.execute(
                    "SELECT embedding <=> %s::vector AS d FROM embeddings_768"
                    " WHERE representation_id = %s",
                    (q, x["id"]),
                ).fetchone()["d"]
            evidence = {
                r["representation_id"]: r["els"]
                for r in conn.execute(
                    "SELECT representation_id, array_agg(element_id) AS els"
                    " FROM representation_evidence WHERE representation_id = ANY(%s)"
                    " GROUP BY 1",
                    ([x["id"], *(t["id"] for t in top)],),
                )
            }
            outcome = self_retrieval_outcome(x["id"], own, top, evidence)
            if outcome == "miss":
                misses.append(x["id"])
            elif outcome in ("near_tie", "sibling_tie"):
                near_ties.append(x["id"])
        checks["alignment"] = {"sampled": len(picked), "misaligned": misaligned}
        checks["self_retrieval"] = {
            "sampled": len(picked),
            "misses": misses,
            "near_ties": near_ties,  # including sibling ties
        }
        if misaligned:
            errors.append(f"alignment: {len(misaligned)}/{len(picked)} stored vectors differ")
        if misses:
            errors.append(f"self-retrieval: {len(misses)}/{len(picked)} not in top 3")
    return {"ok": not errors, "errors": errors, "checks": checks}


def build_index(
    conn: psycopg.Connection, build_id: UUID, embedder: Embedder, settings
) -> IndexResult:
    """Create, fill and validate a new index version for build_id (status ready/failed)."""
    iv_id = uuid4()
    lock = repo.lock_key("index", iv_id)
    repo.try_advisory_lock(conn, lock)  # before the row exists, as with builds
    try:
        conn.execute(
            "INSERT INTO index_versions (id, build_id, status, chunker_version, embedding_model,"
            " embedding_revision, dim, query_instruction, fts_config)"
            " VALUES (%s, %s, 'staging', %s, %s, %s, %s, %s, %s::regconfig)",
            (
                iv_id,
                build_id,
                CHUNKER_VERSION,
                embedder.model,
                embedder.revision,
                embedder.dim,
                embedder.query_instruction,
                settings.fts_config,
            ),
        )
        try:
            t0 = time.monotonic()
            descriptions = settings.index_generated_descriptions
            content = load_content(conn, build_id, descriptions=descriptions)
            reps = chunk_build(content, embedder.tokenizer)
            chunk_s = time.monotonic() - t0
            ids = _insert_reps(conn, iv_id, settings.fts_config, reps)
            embed_s = _insert_embeddings(conn, iv_id, ids, reps, embedder)
            report = validate_index(conn, iv_id, build_id, embedder)
            tokens = [r.token_count for r in reps]
            stats = {
                "representations": len(reps),
                "generated_descriptions": descriptions,
                "by_kind": dict(Counter(r.kind for r in reps)),
                "derived_from_model": sum(1 for r in reps if r.derived_from_model),
                "tokens": {
                    "total": sum(tokens),
                    "max": max(tokens, default=0),
                    "over_512": sum(1 for t in tokens if t > 512),
                },
                "chunk_seconds": round(chunk_s, 2),
                "embed_seconds": round(embed_s, 2),
                "embed_reps_per_second": round(len(reps) / embed_s, 2) if embed_s else None,
            }
            status = "ready" if report["ok"] else "failed"
            conn.execute(
                "UPDATE index_versions SET status = %s, stats = %s, validation = %s,"
                " error = %s, finished_at = now() WHERE id = %s",
                (
                    status,
                    Jsonb(stats),
                    Jsonb(report),
                    "; ".join(report["errors"]) or None,
                    iv_id,
                ),
            )
            return IndexResult(iv_id, report["ok"], report, stats)
        except BaseException as e:
            with contextlib.suppress(Exception):
                conn.execute(
                    "UPDATE index_versions SET status = 'failed', error = %s, finished_at = now()"
                    " WHERE id = %s",
                    (f"{type(e).__name__}: {e}"[:2000], iv_id),
                )
            raise
    finally:
        with contextlib.suppress(Exception):
            repo.advisory_unlock(conn, lock)
