"""Inspection and search API/UI. One process, read-only database access.

Handlers are plain `def` functions, so FastAPI runs them in its worker threadpool and
blocking DB/S3 calls never sit on the event loop. Artifact streaming fetches the object
key with a pooled connection, returns the connection, opens the object (so a missing
object is a 404 and a store error a 502, before any status is sent), then streams.
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from figurefootnote import retrieval
from figurefootnote.api import queries
from figurefootnote.config import Settings, get_settings
from figurefootnote.storage import ObjectMissing, ObjectStore, S3ObjectStore

HERE = Path(__file__).parent
KIND_COLORS = {
    "table": "#d9480f",
    "picture": "#1971c2",
    "caption": "#2b8a3e",
    "footnote": "#9c36b5",
    "heading": "#e8590c",
    "title": "#e8590c",
    "page_text": "#868e96",
}


def table_rows(payload: dict) -> list[list[dict]]:
    """Cells laid out for an HTML table: each cell once at its top-left slot, with spans.

    Parsers emit no cell for an empty slot, so empty slots get explicit placeholders;
    otherwise later cells in a sparse row would shift left in the browser.
    """
    n_rows, n_cols = payload.get("num_rows", 0), payload.get("num_cols", 0)
    starts = {(c["r"], c["c"]): c for c in payload.get("cells", [])}
    covered: set[tuple[int, int]] = set()
    for c in starts.values():
        for r in range(c["r"], c["r"] + c["rs"]):
            for k in range(c["c"], c["c"] + c["cs"]):
                if (r, k) != (c["r"], c["c"]):
                    covered.add((r, k))
    empty = {
        "text": "",
        "rs": 1,
        "cs": 1,
        "column_header": False,
        "row_header": False,
        "row_section": False,
    }
    rows: list[list[dict]] = []
    for r in range(n_rows):
        row = []
        for k in range(n_cols):
            if (r, k) in starts:
                row.append(starts[(r, k)])
            elif (r, k) not in covered:
                row.append(empty)
        rows.append(row)
    return rows


def create_app(
    settings: Settings | None = None, store: ObjectStore | None = None, embedder=None
) -> FastAPI:
    settings = settings or get_settings()
    embedder_lock = threading.Lock()
    state = {"embedder": embedder}

    def get_embedder():
        """The query encoder, loaded on first search (torch is not needed otherwise)."""
        with embedder_lock:
            if state["embedder"] is None:
                from figurefootnote.index.embedding import BgeEmbedder

                state["embedder"] = BgeEmbedder.from_settings(settings)
            return state["embedder"]

    pool = ConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=settings.api_db_pool_max,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "options": "-c default_transaction_read_only=on",
        },
        open=False,
    )
    store = store or S3ObjectStore.from_settings(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool.open(wait=True, timeout=10)
        yield
        pool.close()

    app = FastAPI(title="figurefootnote", lifespan=lifespan)
    app.state.pool, app.state.store = pool, store
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals["kind_color"] = lambda k: KIND_COLORS.get(k, "#495057")
    templates.env.globals["table_rows"] = table_rows
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    def _page_context(key: str, page_no: int, build: str | None) -> dict:
        with pool.connection() as conn:
            doc = queries.document_by_key(conn, key)
            if doc is None:
                raise HTTPException(404, f"no document {key!r}")
            b = queries.resolve_build(conn, doc["id"], build)
            if b is None:
                raise HTTPException(
                    404,
                    "no such build for this document" if build else "document has no active build",
                )
            view = queries.page_view(conn, b["id"], page_no)
            if view is None:
                raise HTTPException(404, f"no page {page_no}")
            builds = queries.builds_for_document(conn, doc["id"])
            ix = queries.index_for_build(conn, b["id"])
            reps = queries.page_representations(conn, ix["id"], view["page"]["id"]) if ix else []
            ann = queries.annotations_for_elements(conn, [e["id"] for e in view["elements"]])
        return {
            "doc": doc,
            "build": b,
            "builds": builds,
            "pinned": build is not None,
            "index": ix,
            "representations": reps,
            "annotations": ann,
            **view,
        }

    @app.get("/healthz")
    def healthz() -> dict:
        with pool.connection() as conn:
            conn.execute("SELECT 1")
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        with pool.connection() as conn:
            docs = queries.list_documents(conn)
        return templates.TemplateResponse(request, "documents.html", {"docs": docs})

    @app.get("/api/documents")
    def api_documents() -> list[dict]:
        with pool.connection() as conn:
            return queries.list_documents(conn)

    @app.get("/documents/{key}")
    def document(key: str):
        return RedirectResponse(f"/documents/{key}/pages/1")

    @app.get("/documents/{key}/pages/{page_no}", response_class=HTMLResponse)
    def page(request: Request, key: str, page_no: int, build: str | None = None):
        ctx = _page_context(key, page_no, build)
        return templates.TemplateResponse(request, "page.html", ctx)

    @app.get("/api/documents/{key}/pages/{page_no}")
    def api_page(key: str, page_no: int, build: str | None = None) -> dict:
        ctx = _page_context(key, page_no, build)
        return {
            "document_key": key,
            "build_id": ctx["build"]["id"],
            "build_status": ctx["build"]["status"],
            "sha256": ctx["build"]["sha256"],
            "page": {k: v for k, v in ctx["page"].items() if k != "raw_text"},
            "page_count": ctx["page_count"],
            "elements": ctx["elements"],
            "index_version_id": ctx["index"]["id"] if ctx["index"] else None,
            "representations": ctx["representations"],
        }

    @app.get("/api/elements/{element_id}")
    def api_element(element_id: UUID) -> dict:
        with pool.connection() as conn:
            row = queries.element_provenance(conn, element_id)
            if row is not None:
                ann = queries.annotations_for_elements(conn, [element_id]).get(element_id, {})
                row["derived"] = list(ann.values())  # labelled with provider and model
                row["representations"] = queries.representations_for_element(conn, element_id)
        if row is None:
            raise HTTPException(404, "no such element")
        row["page_url"] = (
            f"/documents/{row['document_key']}/pages/{row['page_no']}"
            f"?build={row['build_id']}#el-{row['id']}"
        )
        return row

    def _search(q: str, document: list[str] | None, mode: str, limit: int, no_visual: bool):
        if not q.strip():
            raise HTTPException(400, "empty query")
        if mode not in retrieval.MODES:
            raise HTTPException(400, f"mode must be one of {retrieval.MODES}")
        emb = get_embedder()
        with pool.connection() as conn:
            return retrieval.search(
                conn,
                emb,
                settings,
                q,
                documents=document or None,
                mode=mode,
                limit=max(1, min(limit, 50)),
                exclude_kinds=["visual"] if no_visual else [],
            )

    @app.get("/api/search")
    def api_search(
        q: str,
        document: Annotated[list[str] | None, Query()] = None,
        mode: str = "hybrid",
        limit: int = 10,
        no_visual: bool = False,
    ) -> dict:
        return _search(q, document, mode, limit, no_visual)

    @app.get("/search", response_class=HTMLResponse)
    def search_page(
        request: Request,
        q: str = "",
        document: Annotated[list[str] | None, Query()] = None,
        mode: str = "hybrid",
    ):
        with pool.connection() as conn:
            docs = queries.list_documents(conn)
        res = _search(q, document, mode, 10, False) if q.strip() else None
        return templates.TemplateResponse(
            request,
            "search.html",
            {"q": q, "res": res, "docs": docs, "selected": document or [], "mode": mode},
        )

    @app.get("/artifacts/{artifact_id}")
    def artifact(artifact_id: UUID):
        with pool.connection() as conn:  # connection is returned before streaming
            row = queries.artifact(conn, artifact_id)
        if row is None:
            raise HTTPException(404, "no such artifact")
        try:
            chunks = store.open(row["object_key"])
        except ObjectMissing:
            raise HTTPException(404, "artifact object missing from the store") from None
        except Exception as e:
            raise HTTPException(502, f"object store error: {type(e).__name__}") from None
        return StreamingResponse(
            chunks,
            media_type=row["content_type"],
            headers={
                "Content-Length": str(row["byte_size"]),
                "Cache-Control": "public, max-age=31536000, immutable",
            },
        )

    return app
