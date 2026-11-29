"""Inspection, search and answer API/UI. One process.

Every connection is read-only except a separate small write pool used only to store
answers (`answer/repository.py`: INSERT into answers and answer_citations). Answer
requests are synchronous; at most FF_ANSWER_MAX_CONCURRENT run per process, and a request
over that limit gets 503 at once (no queue; real admission control is stage 4).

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
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from figurefootnote import collections_repo, retrieval
from figurefootnote.answer import repository as answers_repo
from figurefootnote.answer.validate import MARKER_GROUP, markers_in
from figurefootnote.api import queries
from figurefootnote.collections_repo import UnknownScope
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


class AnswerIn(BaseModel):
    question: str
    documents: list[str] | None = None
    collection: str | None = None
    images: bool = True


def answer_segments(answer: dict) -> list[dict]:
    """The answer text split into plain text and citation markers, for autoescaped
    rendering. Valid markers become numbered links to the cited region; markers that were
    not supplied are shown as invalid. The text itself is never rendered as HTML."""
    text = answer.get("answer_text") or ""
    evidence = {e["id"]: e for e in answer.get("evidence") or []}
    numbers: dict[str, int] = {}
    out: list[dict] = []
    pos = 0
    for m in MARKER_GROUP.finditer(text):
        if m.start() > pos:
            out.append({"text": text[pos : m.start()]})
        for marker in markers_in(m.group()):
            e = evidence.get(marker)
            if e is None:
                out.append({"marker": marker, "invalid": True})
                continue
            n = numbers.setdefault(marker, len(numbers) + 1)
            out.append({"marker": marker, "n": n, "url": e["region_url"]})
        pos = m.end()
    if pos < len(text):
        out.append({"text": text[pos:]})
    return out


_FROM_SETTINGS = object()


def create_app(
    settings: Settings | None = None,
    store: ObjectStore | None = None,
    embedder=None,
    answer_provider=_FROM_SETTINGS,
) -> FastAPI:
    settings = settings or get_settings()
    if answer_provider is _FROM_SETTINGS:
        from figurefootnote.answer.providers import answer_provider_from_settings

        answer_provider = answer_provider_from_settings(settings)  # misconfig fails loudly
    answer_slots = threading.BoundedSemaphore(max(0, settings.answer_max_concurrent) or 1)
    answer_limit = max(0, settings.answer_max_concurrent)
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
    # The only writable connections: answers and answer_citations (answer/repository.py).
    write_pool = ConnectionPool(
        settings.database_url,
        min_size=0,
        max_size=max(1, settings.answer_max_concurrent),  # one per answer in flight
        kwargs={"autocommit": True, "row_factory": dict_row},
        open=False,
    )
    store = store or S3ObjectStore.from_settings(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool.open(wait=True, timeout=10)
        write_pool.open(wait=False)
        yield
        write_pool.close()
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

    def _search(q: str, document: list[str] | None, mode: str, limit: int, no_visual: bool,
                collection: str | None = None):  # fmt: skip
        if not q.strip():
            raise HTTPException(400, "empty query")
        if mode not in retrieval.MODES:
            raise HTTPException(400, f"mode must be one of {retrieval.MODES}")
        emb = get_embedder()
        with pool.connection() as conn:
            try:
                return retrieval.search(
                    conn,
                    emb,
                    settings,
                    q,
                    documents=document or None,
                    collection=collection or None,
                    mode=mode,
                    limit=max(1, min(limit, 50)),
                    exclude_kinds=["visual"] if no_visual else [],
                )
            except UnknownScope as e:
                raise HTTPException(404, str(e)) from None

    @app.get("/api/search")
    def api_search(
        q: str,
        document: Annotated[list[str] | None, Query()] = None,
        mode: str = "hybrid",
        limit: int = 10,
        no_visual: bool = False,
        collection: str | None = None,
    ) -> dict:
        return _search(q, document, mode, limit, no_visual, collection)

    @app.get("/search", response_class=HTMLResponse)
    def search_page(
        request: Request,
        q: str = "",
        document: Annotated[list[str] | None, Query()] = None,
        mode: str = "hybrid",
        collection: str | None = None,
    ):
        with pool.connection() as conn:
            docs = queries.list_documents(conn)
            colls = collections_repo.list_all(conn)
        res = _search(q, document, mode, 10, False, collection) if q.strip() else None
        return templates.TemplateResponse(
            request,
            "search.html",
            {
                "q": q,
                "res": res,
                "docs": docs,
                "selected": document or [],
                "mode": mode,
                "collections": colls,
                "collection": collection or "",
            },
        )

    # -- answers ------------------------------------------------------------------------

    def _answer(body: AnswerIn) -> dict:
        from figurefootnote.answer.service import ask

        q = " ".join((body.question or "").split())
        if not q:
            raise HTTPException(400, "empty question")
        if len(q) > settings.answer_max_question_chars:
            raise HTTPException(400, f"question longer than {settings.answer_max_question_chars}")
        if answer_limit == 0 or not answer_slots.acquire(blocking=False):
            raise HTTPException(503, "too many answer requests in progress; retry shortly")
        try:
            emb = get_embedder()
            # The write connection is taken only to store the answer (after the call).
            with pool.connection() as conn:
                collections_repo.check_documents(conn, body.documents or [])
                return ask(conn, store, emb, settings, answer_provider, q,
                           documents=body.documents or None, collection=body.collection or None,
                           images=body.images, source="api",
                           writer=write_pool.connection)  # fmt: skip
        except UnknownScope as e:
            raise HTTPException(404, str(e)) from None
        finally:
            answer_slots.release()

    def _get_answer(answer_id: UUID) -> dict:
        with pool.connection() as conn:
            a = answers_repo.get(conn, answer_id)
        if a is None:
            raise HTTPException(404, "no such answer")
        return a

    @app.post("/api/answers")
    def api_answer(body: AnswerIn) -> dict:
        return _answer(body)

    @app.get("/api/answers/{answer_id}")
    def api_get_answer(answer_id: UUID) -> dict:
        return _get_answer(answer_id)

    def _ask_form_context(error: str | None = None, form: dict | None = None) -> dict:
        with pool.connection() as conn:
            docs = queries.list_documents(conn)
            colls = collections_repo.list_all(conn)
            recent = conn.execute(
                "SELECT id, question, status, model, created_at FROM answers"
                " ORDER BY created_at DESC LIMIT 10"
            ).fetchall()
        return {"docs": docs, "collections": colls, "recent": recent, "error": error,
                "form": form or {}, "provider": answer_provider}  # fmt: skip

    @app.get("/ask", response_class=HTMLResponse)
    def ask_page(request: Request):
        return templates.TemplateResponse(request, "ask.html", _ask_form_context())

    @app.post("/ask")
    async def ask_submit(request: Request):
        # A cross-site page must not trigger paid calls: the form only accepts posts from
        # this origin (browsers send Origin on POST; Referer as a fallback).
        origin = request.headers.get("origin") or request.headers.get("referer") or ""
        if origin and urlsplit(origin).netloc != request.url.netloc:
            raise HTTPException(403, "cross-origin form post refused")
        # URL-encoded form parsed with the standard library (no multipart dependency).
        raw = (await request.body()).decode("utf-8", errors="replace")
        form = parse_qs(raw, keep_blank_values=True)
        body = AnswerIn(
            question=(form.get("q") or [""])[0],
            documents=[d for d in form.get("document", []) if d] or None,
            collection=(form.get("collection") or [""])[0] or None,
            images="no_images" not in form,
        )
        try:
            a = await run_in_threadpool(_answer, body)
        except HTTPException as e:
            ctx = await run_in_threadpool(_ask_form_context, e.detail, form)
            return templates.TemplateResponse(request, "ask.html", ctx, status_code=e.status_code)
        return RedirectResponse(f"/answers/{a['id']}", status_code=303)

    @app.get("/answers/{answer_id}", response_class=HTMLResponse)
    def answer_page(request: Request, answer_id: UUID):
        a = _get_answer(answer_id)
        cited: dict[str, list[dict]] = {}
        for c in a["citations"]:
            cited.setdefault(c["marker"], []).append(c)
        return templates.TemplateResponse(
            request,
            "answer.html",
            {
                "a": a,
                "segments": answer_segments(a),
                "cited": cited,
                "v": a["validation"] or {},
            },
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
