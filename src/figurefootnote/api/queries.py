"""Read-only queries for the inspection UI and CLI. Every query is scoped to one build_id,
which the caller resolves once per request (pinning the document's index version)."""

from __future__ import annotations

from uuid import UUID

import psycopg


def list_documents(conn: psycopg.Connection) -> list[dict]:
    return conn.execute(
        "SELECT d.key, d.title, b.id AS build_id, b.status, b.activated_at, b.parser_version,"
        "  b.ocr_engine, v.sha256, v.page_count, v.source_uri, b.stats,"
        "  (SELECT jsonb_object_agg(s, n) FROM (SELECT extraction_status s, count(*) n"
        "     FROM pages WHERE build_id = b.id GROUP BY 1) x) AS page_status,"
        "  (SELECT count(*) FROM builds b2 JOIN document_versions v2"
        "     ON v2.id = b2.document_version_id WHERE v2.document_id = d.id) AS build_count,"
        "  (SELECT b3.status FROM builds b3 JOIN document_versions v3"
        "     ON v3.id = b3.document_version_id WHERE v3.document_id = d.id"
        "     ORDER BY b3.started_at DESC LIMIT 1) AS latest_status"
        " FROM documents d"
        " LEFT JOIN active_builds a ON a.document_id = d.id"
        " LEFT JOIN builds b ON b.id = a.build_id"
        " LEFT JOIN document_versions v ON v.id = b.document_version_id"
        " ORDER BY d.key"
    ).fetchall()


def document_by_key(conn: psycopg.Connection, key: str) -> dict | None:
    return conn.execute("SELECT * FROM documents WHERE key = %s", (key,)).fetchone()


def builds_for_document(conn: psycopg.Connection, document_id: UUID) -> list[dict]:
    return conn.execute(
        "SELECT b.id, b.status, b.started_at, v.sha256 FROM builds b"
        " JOIN document_versions v ON v.id = b.document_version_id"
        " WHERE v.document_id = %s ORDER BY b.started_at DESC",
        (document_id,),
    ).fetchall()


def resolve_build(conn: psycopg.Connection, document_id: UUID, build: str | None) -> dict | None:
    """The explicitly requested build (if it belongs to the document) or the active one."""
    if build:
        try:
            build_uuid = UUID(build)
        except ValueError:
            return None
        return conn.execute(
            "SELECT b.*, v.sha256, v.page_count, v.source_uri FROM builds b"
            " JOIN document_versions v ON v.id = b.document_version_id"
            " WHERE b.id = %s AND v.document_id = %s",
            (build_uuid, document_id),
        ).fetchone()
    return conn.execute(
        "SELECT b.*, v.sha256, v.page_count, v.source_uri FROM active_builds a"
        " JOIN builds b ON b.id = a.build_id"
        " JOIN document_versions v ON v.id = b.document_version_id"
        " WHERE a.document_id = %s",
        (document_id,),
    ).fetchone()


def page_view(conn: psycopg.Connection, build_id: UUID, page_no: int) -> dict | None:
    page = conn.execute(
        "SELECT p.*, a.width_px AS render_w, a.height_px AS render_h FROM pages p"
        " LEFT JOIN artifacts a ON a.id = p.render_artifact_id"
        " WHERE p.build_id = %s AND p.page_no = %s",
        (build_id, page_no),
    ).fetchone()
    if page is None:
        return None
    page_count = conn.execute(
        "SELECT count(*) AS n FROM pages WHERE build_id = %s", (build_id,)
    ).fetchone()["n"]
    elements = conn.execute(
        "SELECT * FROM elements WHERE page_id = %s ORDER BY seq", (page["id"],)
    ).fetchall()
    links = conn.execute(
        "SELECT l.from_element_id, l.to_element_id, l.relation, l.method,"
        " ef.seq AS from_seq, et.seq AS to_seq, pf.page_no AS from_page, pt.page_no AS to_page"
        " FROM element_links l"
        " JOIN elements ef ON ef.id = l.from_element_id JOIN pages pf ON pf.id = ef.page_id"
        " JOIN elements et ON et.id = l.to_element_id JOIN pages pt ON pt.id = et.page_id"
        " WHERE l.build_id = %s AND (pf.page_no = %s OR pt.page_no = %s)",
        (build_id, page_no, page_no),
    ).fetchall()
    for e in elements:
        e["links"] = [
            {
                "relation": lk["relation"],
                "method": lk["method"],
                "element_id": lk["to_element_id"],
                "seq": lk["to_seq"],
                "page_no": lk["to_page"],
                "direction": "out",
            }
            for lk in links
            if lk["from_element_id"] == e["id"]
        ] + [
            {
                "relation": lk["relation"],
                "method": lk["method"],
                "element_id": lk["from_element_id"],
                "seq": lk["from_seq"],
                "page_no": lk["from_page"],
                "direction": "in",
            }
            for lk in links
            if lk["to_element_id"] == e["id"]
        ]
    return {"page": page, "elements": elements, "page_count": page_count}


def element_provenance(conn: psycopg.Connection, element_id: UUID) -> dict | None:
    return conn.execute(
        "SELECT e.id, e.seq, e.kind, e.text, e.payload, e.extraction_method, e.crop_status,"
        " e.crop_artifact_id, e.source_label, e.source_ref,"
        " e.bbox_l, e.bbox_t, e.bbox_r, e.bbox_b,"
        " p.page_no, p.width_pt, p.height_pt, p.rotation, p.coord_space, p.render_artifact_id,"
        " b.id AS build_id, b.status AS build_status, b.parser_version, b.ocr_engine,"
        " b.pipeline_fingerprint, v.sha256, d.key AS document_key"
        " FROM elements e JOIN pages p ON p.id = e.page_id JOIN builds b ON b.id = e.build_id"
        " JOIN document_versions v ON v.id = b.document_version_id"
        " JOIN documents d ON d.id = v.document_id WHERE e.id = %s",
        (element_id,),
    ).fetchone()


def artifact(conn: psycopg.Connection, artifact_id: UUID) -> dict | None:
    return conn.execute(
        "SELECT id, object_key, content_type, byte_size FROM artifacts WHERE id = %s",
        (artifact_id,),
    ).fetchone()


# -- stage 2: derived records and representations -------------------------------------------


def index_for_build(conn: psycopg.Connection, build_id: UUID) -> dict | None:
    """The index version shown with a build: the active one, else the newest usable one."""
    return conn.execute(
        "SELECT id, status, chunker_version, embedding_model, embedding_revision, stats"
        " FROM index_versions WHERE build_id = %s AND status IN ('active', 'ready', 'superseded')"
        " ORDER BY (status = 'active') DESC, created_at DESC LIMIT 1",
        (build_id,),
    ).fetchone()


def annotations_for_elements(conn: psycopg.Connection, element_ids: list[UUID]) -> dict:
    """element_id -> {task: {status, detail, cache_hit, provider, model, output, ...}}."""
    out: dict = {}
    if not element_ids:
        return out
    for r in conn.execute(
        "SELECT ea.element_id, ea.task, ea.status, ea.detail, ea.cache_hit,"
        " r.provider, r.model, r.model_revision, r.prompt_version, r.output, r.latency_ms,"
        " r.created_at AS produced_at"
        " FROM element_annotations ea LEFT JOIN annotation_results r ON r.id = ea.result_id"
        " WHERE ea.element_id = ANY(%s)",
        (element_ids,),
    ):
        out.setdefault(r["element_id"], {})[r["task"]] = r
    return out


def page_representations(conn: psycopg.Connection, index_version_id: UUID, page_id: UUID):
    return conn.execute(
        "SELECT r.id, r.ord, r.kind, r.text, r.method, r.token_count, r.derived_from_model,"
        " r.meta, coalesce(array_agg(re.element_id ORDER BY re.ord)"
        "   FILTER (WHERE re.element_id IS NOT NULL), '{}') AS element_ids"
        " FROM representations r"
        " LEFT JOIN representation_evidence re ON re.representation_id = r.id"
        " WHERE r.index_version_id = %s AND r.page_id = %s GROUP BY r.id ORDER BY r.ord",
        (index_version_id, page_id),
    ).fetchall()


def representations_for_element(conn: psycopg.Connection, element_id: UUID) -> list[dict]:
    return conn.execute(
        "SELECT r.id, r.kind, r.method, r.token_count, r.derived_from_model, r.meta,"
        " r.index_version_id, iv.status AS index_status, left(r.text, 300) AS text"
        " FROM representation_evidence re JOIN representations r ON r.id = re.representation_id"
        " JOIN index_versions iv ON iv.id = r.index_version_id"
        " WHERE re.element_id = %s ORDER BY iv.created_at DESC, r.ord",
        (element_id,),
    ).fetchall()
