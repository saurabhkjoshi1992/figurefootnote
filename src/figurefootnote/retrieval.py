"""Hybrid retrieval over active index versions. Returns ranked evidence; no answers.

    scope (documents → active_indexes, resolved once per request)
      ├─ lexical: FTS over representations.tsv (ts_rank_cd), top N
      └─ dense:   cosine over embeddings_768, exact by default (HNSW optional), top N
    ─► Reciprocal Rank Fusion  score = Σ 1/(k + rank)
    ─► group by evidence (table, figure, passage, page), best representation wins
    ─► context expansion under explicit text/image budgets (the stage-3 package)

Only `active_indexes` is followed, so staging or superseded rows are never visible.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID

import psycopg

from figurefootnote.index.embedding import Embedder, to_pgvector

MODES = ("hybrid", "lexical", "dense")


@dataclass
class Fused:
    rep_id: int
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


def rrf(lists: dict[str, Sequence[int]], k: int = 60) -> list[Fused]:
    """Reciprocal Rank Fusion of ranked id lists (rank 1 = best). Deterministic ties."""
    acc: dict[int, Fused] = {}
    for name, ids in lists.items():
        for rank, rid in enumerate(ids, start=1):
            f = acc.setdefault(rid, Fused(rid, 0.0))
            f.score += 1.0 / (k + rank)
            f.ranks[name] = rank
    return sorted(acc.values(), key=lambda f: (-f.score, min(f.ranks.values()), f.rep_id))


def group_key(rep: dict) -> tuple:
    """Evidence unit a representation belongs to."""
    els = rep["element_ids"]
    if rep["kind"] == "table_rows" and els:
        return ("table", els[0])
    if rep["kind"] == "visual" and els:
        return ("figure", els[0])
    if rep["kind"] == "prose_chunk" and els:
        return ("passage", tuple(els))
    return ("page", rep["page_id"])


def group(fused: list[Fused], reps: dict[int, dict]) -> list[dict]:
    """Combine representations of the same evidence. The group's score is its best
    representation's fused score (no length bias from tables with many row groups)."""
    groups: dict[tuple, dict] = {}
    for f in fused:
        rep = reps.get(f.rep_id)
        if rep is None:
            continue
        key = group_key(rep)
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"key": key, "score": f.score, "reps": [], "ranks": {}}
        g["reps"].append((f, rep))
        for name, rank in f.ranks.items():
            g["ranks"][name] = min(rank, g["ranks"].get(name, rank))
    return sorted(groups.values(), key=lambda g: -g["score"])  # stable: fused order on ties


# -- SQL ------------------------------------------------------------------------------------


def scope_keys(
    conn: psycopg.Connection, documents: Sequence[str] | None = None, collection: str | None = None
) -> list[str] | None:
    """The document keys a request asks for: its documents, a collection's documents, or
    the union of both. None means the whole library. An unknown collection raises
    collections_repo.UnknownScope; an empty collection is an empty scope, never the library."""
    if collection is None:
        return list(documents) if documents else None
    from figurefootnote import collections_repo

    return sorted(set(collections_repo.document_keys(conn, collection)) | set(documents or ()))


def resolve_scope(
    conn: psycopg.Connection, documents: Sequence[str] | None = None, collection: str | None = None
) -> list[dict]:
    """Active index of every document in scope (see `scope_keys`)."""
    keys = scope_keys(conn, documents, collection)
    sql = (
        "SELECT d.id AS document_id, d.key, ai.index_version_id, iv.build_id,"
        " iv.fts_config::text AS fts_config, iv.embedding_model, iv.embedding_revision,"
        " b.pipeline_fingerprint"
        " FROM active_indexes ai JOIN documents d ON d.id = ai.document_id"
        " JOIN index_versions iv ON iv.id = ai.index_version_id"
        " JOIN builds b ON b.id = iv.build_id"
    )
    if keys is not None:
        return conn.execute(sql + " WHERE d.key = ANY(%s) ORDER BY d.key", (keys,)).fetchall()
    return conn.execute(sql + " ORDER BY d.key").fetchall()


def lexical(
    conn, query: str, ivs: list[UUID], fts_config: str, n: int, match: str, exclude: list[str]
) -> list[int]:
    if match == "all":
        tsq = "websearch_to_tsquery(%(cfg)s::regconfig, %(q)s)"
    else:  # any: OR of the question's own lexemes (already stemmed, stopwords removed)
        # Cast, not to_tsquery(): re-parsing would split compound lexemes such as
        # 'state-of-the-art' into a phrase of parts the english tsvector never contains.
        tsq = (
            "coalesce((SELECT string_agg(quote_literal(l), ' | ')"
            " FROM unnest(tsvector_to_array(to_tsvector(%(cfg)s::regconfig, %(q)s))) l),"
            " '')::tsquery"
        )
    rows = conn.execute(
        f"WITH q AS (SELECT {tsq} AS q)"
        " SELECT r.id FROM representations r, q"
        " WHERE r.index_version_id = ANY(%(ivs)s) AND r.tsv @@ q.q"
        "   AND NOT (r.kind = ANY(%(ex)s))"
        " ORDER BY ts_rank_cd(r.tsv, q.q, 1) DESC, r.id LIMIT %(n)s",
        {"cfg": fts_config, "q": query, "ivs": ivs, "ex": exclude, "n": n},
    ).fetchall()
    return [r["id"] for r in rows]


def dense(
    conn, qvec, ivs: list[UUID], n: int, ef_search: int, exclude: list[str], exact: bool = True
) -> list[int]:
    """Cosine top n over the given index versions.

    exact (default): ORDER BY an expression the HNSW index cannot serve, so Postgres
    filters by index_version_id (btree) and sorts the distances: exact results, and cheap
    at this library size. hnsw: filtered approximate search with iterative scan; the outer
    ORDER BY restores distance order (relaxed_order may emit slightly out of order).
    Superseded index versions share the table and the HNSW graph, which is why exact is
    the default (measured: HNSW lost recall on 36/45 dev questions for older versions).
    """
    order = "(e.embedding <=> %(q)s::vector) + 0" if exact else "e.embedding <=> %(q)s::vector"
    with conn.transaction():
        if not exact:
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(
            "WITH c AS MATERIALIZED ("
            "  SELECT e.representation_id AS id, e.embedding <=> %(q)s::vector AS dist"
            "  FROM embeddings_768 e JOIN representations r ON r.id = e.representation_id"
            "  WHERE e.index_version_id = ANY(%(ivs)s) AND NOT (r.kind = ANY(%(ex)s))"
            f"  ORDER BY {order}, e.representation_id LIMIT %(n)s)"
            " SELECT id FROM c ORDER BY dist, id",
            {"q": to_pgvector(qvec), "ivs": ivs, "ex": exclude, "n": n},
        ).fetchall()
    return [r["id"] for r in rows]


def _rep_rows(conn, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT r.id, r.kind, r.text, r.meta, r.derived_from_model, r.index_version_id,"
        "  r.page_id, p.page_no, p.width_pt, p.height_pt, iv.build_id, d.key AS document_key,"
        "  coalesce(array_agg(re.element_id ORDER BY re.ord)"
        "    FILTER (WHERE re.element_id IS NOT NULL), '{}') AS element_ids"
        " FROM representations r JOIN pages p ON p.id = r.page_id"
        " JOIN index_versions iv ON iv.id = r.index_version_id"
        " JOIN active_indexes ai ON ai.index_version_id = iv.id"
        " JOIN documents d ON d.id = ai.document_id"
        " LEFT JOIN representation_evidence re ON re.representation_id = r.id"
        " WHERE r.id = ANY(%s) GROUP BY r.id, p.id, iv.id, d.id",
        (ids,),
    ).fetchall()
    return {r["id"]: r for r in rows}


def _elements(conn, ids: list[UUID]) -> dict[UUID, dict]:
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT e.id, e.seq, e.kind, e.text, e.payload, e.page_id, e.build_id, e.crop_artifact_id,"
        " e.bbox_l, e.bbox_t, e.bbox_r, e.bbox_b FROM elements e WHERE e.id = ANY(%s)",
        (ids,),
    ).fetchall()
    return {r["id"]: r for r in rows}


# -- result shaping -------------------------------------------------------------------------


def _bbox(els: list[dict]) -> list[float] | None:
    boxes = [e for e in els if e and e["bbox_l"] is not None]
    if not boxes:
        return None
    return [
        round(min(e["bbox_l"] for e in boxes), 1),
        round(min(e["bbox_t"] for e in boxes), 1),
        round(max(e["bbox_r"] for e in boxes), 1),
        round(max(e["bbox_b"] for e in boxes), 1),
    ]


def _shape(g: dict, rank: int, els: dict[UUID, dict]) -> dict:
    kind, ident = g["key"][0], g["key"][1]
    _, best = g["reps"][0]
    base = f"/documents/{best['document_key']}/pages/{best['page_no']}?build={best['build_id']}"
    page_box = [0.0, 0.0, round(best["width_pt"], 1), round(best["height_pt"], 1)]
    if kind == "page":
        bbox = page_box
        element_ids: list[UUID] = []
        head = None
    else:
        element_ids = list(ident) if kind == "passage" else [ident]
        head = els.get(element_ids[0])
        same_page = [els.get(e) for e in element_ids]
        same_page = [e for e in same_page if e and e["page_id"] == best["page_id"]]
        # None when the evidence has no region (dropped bbox): links fall back to the page,
        # but the result must not pretend to cover the whole page (region-level eval).
        bbox = _bbox(same_page) if kind == "passage" else _bbox([head])
    rows = sorted({tuple(rep["meta"]["rows"]) for _, rep in g["reps"] if rep["meta"].get("rows")})
    derived = sorted(
        {rep["derived_from_model"] for _, rep in g["reps"] if rep["derived_from_model"]}
    )
    return {
        "rank": rank,
        "kind": kind,
        "document_key": best["document_key"],
        "page_no": best["page_no"],
        "bbox": bbox,
        "page_bbox": page_box,
        "element_ids": [str(e) for e in element_ids],
        "excerpt": best["text"][:500],
        "region_url": base + (f"#el-{element_ids[0]}" if element_ids else ""),
        "crop_url": f"/artifacts/{head['crop_artifact_id']}"
        if head and head.get("crop_artifact_id")
        else None,
        "scores": {"rrf": round(g["score"], 6), **{f"{k}_rank": v for k, v in g["ranks"].items()}},
        "matched_rows": [list(r) for r in rows],
        "representations": [
            {"id": rep["id"], "kind": rep["kind"], "rrf": round(f.score, 6), "ranks": f.ranks}
            for f, rep in g["reps"]
        ],
        "derived_from_model": derived or None,
        "build_id": str(best["build_id"]),
        "index_version_id": str(best["index_version_id"]),
    }


def _expand(conn, results: list[dict], els: dict[UUID, dict], tok, settings) -> None:
    """Attach the context stage 3 will send, within explicit budgets."""
    text_left, images_left = settings.context_text_tokens, settings.context_images

    def take_text(parts: list[str], out: dict) -> None:
        nonlocal text_left
        for t in parts:
            t = t.strip()
            if not t:
                continue
            n = tok.count(t)
            if n > text_left:
                out["omitted"].append(f"text ({n} tokens) over budget")
                continue
            text_left -= n
            out["text"].append(t)

    for r in results:
        ctx: dict = {"text": [], "images": [], "omitted": []}
        ids = [UUID(e) for e in r["element_ids"]]
        if r["kind"] == "passage" and ids:
            first, last = els[ids[0]], els[ids[-1]]
            nb = conn.execute(
                "SELECT text FROM elements WHERE build_id = %s AND content_layer = 'body'"
                " AND kind NOT IN ('heading', 'title', 'table', 'picture', 'page_text')"
                " AND seq IN (%s, %s) ORDER BY seq",
                (first["build_id"], first["seq"] - 1, last["seq"] + 1),
            ).fetchall()
            take_text([r["excerpt"], *(n["text"] for n in nb)], ctx)
        elif r["kind"] in ("table", "figure") and ids:
            head = els[ids[0]]
            caps = conn.execute(
                "SELECT c.text FROM element_links l JOIN elements c ON c.id = l.to_element_id"
                " WHERE l.from_element_id = %s ORDER BY c.seq",
                (head["id"],),
            ).fetchall()
            parts = [c["text"] for c in caps]
            if r["kind"] == "table":
                hdr = (head["payload"] or {}).get("header_rows") or []
                lines = head["text"].split("\n")
                parts.append("\n".join(lines[i] for i in hdr if i < len(lines)))
            else:
                desc = conn.execute(
                    "SELECT r.output->>'description' AS d, r.model, ea.status"
                    " FROM element_annotations ea"
                    " JOIN annotation_results r ON r.id = ea.result_id"
                    " WHERE ea.element_id = %s AND ea.task = 'description'"
                    " AND ea.status IN ('ok', 'ok_stale_context')",
                    (head["id"],),
                ).fetchone()
                if desc and desc["d"]:
                    stale = (
                        "; written for an earlier caption or context"
                        if desc["status"] == "ok_stale_context"
                        else ""
                    )
                    parts.append(f"[generated by {desc['model']}{stale}] {desc['d']}")
            take_text(parts, ctx)
            if r["crop_url"]:
                required = r["kind"] == "figure"
                if images_left > 0:
                    images_left -= 1
                    ctx["images"].append({"url": r["crop_url"], "required": required})
                else:
                    ctx["omitted"].append("image over budget")
        else:
            take_text([r["excerpt"]], ctx)
        r["context"] = ctx


def search(
    conn: psycopg.Connection,
    embedder: Embedder,
    settings,
    query: str,
    *,
    documents: Sequence[str] | None = None,
    collection: str | None = None,
    mode: str = "hybrid",
    limit: int = 10,
    exclude_kinds: Sequence[str] = (),
    expand: bool = True,
    exact: bool | None = None,
) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    query = query.replace("\x00", "")  # Postgres text cannot hold NUL
    t0 = time.monotonic()
    keys = scope_keys(conn, documents, collection)
    scope = resolve_scope(conn, keys) if keys is None or keys else []
    warnings = []
    if collection is not None and not keys:
        warnings.append(f"collection {collection!r} has no documents")
    if keys:
        missing = sorted(set(keys) - {s["key"] for s in scope})
        if missing:
            warnings.append(f"no active index for: {', '.join(missing)}")
    exclude = list(exclude_kinds)
    lists: dict[str, list[int]] = {}
    timing: dict[str, float] = {}
    n = settings.retrieval_top_n

    if mode in ("hybrid", "lexical") and scope:
        t = time.monotonic()
        by_cfg: dict[str, list[UUID]] = {}
        for s in scope:
            by_cfg.setdefault(s["fts_config"], []).append(s["index_version_id"])
        # Ranks from different text-search configs are not comparable: one list each.
        for cfg, ivs in sorted(by_cfg.items()):
            name = "lexical" if len(by_cfg) == 1 else f"lexical:{cfg}"
            lists[name] = lexical(conn, query, ivs, cfg, n, settings.fts_match, exclude)
        timing["lexical_ms"] = round((time.monotonic() - t) * 1000, 1)

    if mode in ("hybrid", "dense") and scope:
        same = [
            s["index_version_id"]
            for s in scope
            if (s["embedding_model"], s["embedding_revision"])
            == (embedder.model, embedder.revision)
        ]
        if len(same) < len(scope):
            warnings.append("some documents are indexed with another embedding model; skipped")
        t = time.monotonic()
        qvec = embedder.embed_query(query)
        timing["embed_query_ms"] = round((time.monotonic() - t) * 1000, 1)
        t = time.monotonic()
        if exact is None:
            exact = settings.dense_search == "exact"
        lists["dense"] = dense(conn, qvec, same, n, settings.hnsw_ef_search, exclude, exact)
        timing["dense_ms"] = round((time.monotonic() - t) * 1000, 1)

    fused = rrf(lists, settings.rrf_k)
    reps = _rep_rows(conn, [f.rep_id for f in fused])
    groups = group(fused, reps)[:limit]
    head_ids = {
        UUID(str(e))
        for g in groups
        if g["key"][0] != "page"
        for e in (g["key"][1] if g["key"][0] == "passage" else [g["key"][1]])
    }
    els = _elements(conn, list(head_ids))
    results = [_shape(g, i + 1, els) for i, g in enumerate(groups)]
    if expand:
        _expand(conn, results, els, embedder.tokenizer, settings)
    timing["total_ms"] = round((time.monotonic() - t0) * 1000, 1)
    return {
        "query": query,
        "mode": mode,
        "excluded_kinds": exclude,
        "collection": collection,
        "scope": [
            {
                "document_key": s["key"],
                "index_version_id": str(s["index_version_id"]),
                "build_id": str(s["build_id"]),
            }
            for s in scope
        ],
        "results": results,
        "warnings": warnings,
        "timing": timing,
    }
