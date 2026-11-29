"""Inspection, search and answer API/UI. One process.

Every connection is read-only except two small writable pools: one used only to store
answers (`answer/repository.py`: INSERT into answers and answer_citations), and an admin
pool of one connection for the library changes made in the browser (queueing an upload,
cancelling or retrying a job, deleting a document). Uploads are only stored and queued
here; `figurefootnote worker` ingests them. FF_UI_ALLOW_CHANGES=false turns the library
changes off (403). Answer
requests run under per-backend admission control (providers/admission.py): at most
FF_ANSWER_MAX_CONCURRENT in flight, FF_ANSWER_MAX_WAITING queued for up to
FF_ANSWER_QUEUE_TIMEOUT_S, beyond that 429 with Retry-After. A client that disconnects
while queued (or during retrieval) never causes a provider call. Each answer's provider
calls are bounded by FF_ANSWER_DEADLINE_S, and optionally all API answers by
FF_ANSWER_MAX_CALLS_PER_DAY (429 when used up).

Handlers are plain `def` functions, so FastAPI runs them in its worker threadpool and
blocking DB/S3 calls never sit on the event loop. Artifact streaming fetches the object
key with a pooled connection, returns the connection, opens the object (so a missing
object is a 404 and a store error a 502, before any status is sent), then streams.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import tempfile
import threading
import uuid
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
from figurefootnote.answer import offered as offered_repo
from figurefootnote.answer import repository as answers_repo
from figurefootnote.answer.validate import MARKER_GROUP, markers_in
from figurefootnote.api import queries
from figurefootnote.collections_repo import UnknownScope
from figurefootnote.config import Settings, get_settings
from figurefootnote.ingest import jobs as jobs_repo
from figurefootnote.providers.admission import Admission, Backends, Cancelled, Rejected
from figurefootnote.providers.base import CallBudget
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
    model: str | None = None  # "provider:model" from FF_ANSWER_MODELS; None: the default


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


def _same_origin(request: Request) -> None:
    """Refuse a state-changing request from another site (browsers send Origin on POST
    and PUT; Referer as a fallback). Requests with neither (curl, scripts) pass."""
    origin = request.headers.get("origin") or request.headers.get("referer") or ""
    if origin and urlsplit(origin).netloc != request.url.netloc:
        raise HTTPException(403, "cross-origin request refused")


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
    # Admission control per backend (providers/admission.py): a bounded number in flight,
    # a bounded queue with a deadline, 429 + Retry-After beyond that.
    admissions = Backends(
        settings.answer_max_concurrent, settings.answer_max_waiting,
        settings.answer_queue_timeout_s,
    )  # fmt: skip
    # Daily cap: provider attempts stored in the last 24 h plus a worst-case reservation for
    # every answer of this process still in flight (logical calls x attempts x 2 for the
    # text-only retry after an image-capability error). Other API processes are only seen
    # once their answers are stored, so the slack across N processes is up to N x in-flight.
    worst_case_calls = (
        max(1, settings.answer_max_logical_calls)
        * max(1, settings.answer_max_attempts_per_call)
        * 2
    )
    reserved: dict[str, int] = {}
    reserve_lock = threading.Lock()

    def _reserve_daily(backend: str, adapter) -> None:
        cap = settings.answer_max_calls_per_day
        if cap is None or adapter is None:
            return
        with pool.connection() as conn:
            used, frees_in = answers_repo.calls_in_window(conn, backend, "api")
        with reserve_lock:
            pending = reserved.get(backend, 0)
            if used + pending + worst_case_calls > cap:
                wait = int(max(60, min(3600, frees_in or 3600)))
                raise HTTPException(
                    429, f"daily answer budget used ({used}/{cap} provider calls in 24 h,"
                    f" {pending} reserved by answers in progress)",
                    headers={"Retry-After": str(wait)},
                )  # fmt: skip
            reserved[backend] = pending + worst_case_calls

    def _unreserve_daily(backend: str) -> None:
        with reserve_lock:
            if backend in reserved:
                reserved[backend] = max(0, reserved[backend] - worst_case_calls)

    # Answer models a request may pick (FF_ANSWER_MODELS). Adapters are built on first use
    # and kept; the configured one (or the one passed in) is the default.
    from figurefootnote.providers import registry as provider_registry

    default_choice = (
        f"{answer_provider.provider}:{answer_provider.model}"
        if answer_provider is not None
        else None
    )
    adapters: dict[str, object] = {}
    adapters_lock = threading.Lock()

    def _offered() -> list:
        """.env models plus those added on /models (table answer_models)."""
        import psycopg

        try:
            with pool.connection() as conn:
                added = offered_repo.added(conn)
        except psycopg.errors.UndefinedTable:  # migration 0007 not applied yet
            added = []
        return provider_registry.answer_choices(settings, added)

    def _adapter_for(choice: str | None):
        if not choice or choice == default_choice:
            return answer_provider
        offered = {c.value: c for c in _offered()}
        c = offered.get(choice)
        if c is None:
            raise HTTPException(
                400, f"model {choice!r} is not offered (configure it in .env or on /models)"
            )
        if not c.usable:
            raise HTTPException(400, f"{choice} cannot be used: {c.why}")
        with adapters_lock:
            if choice not in adapters:
                adapters[choice] = provider_registry.build_answerer(
                    settings.model_copy(update={"answer_provider": c.provider,
                                                "answer_model": c.model})
                )  # fmt: skip
            return adapters[choice]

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
    # Library changes from the browser (uploads queue, job actions, deletes): one connection.
    admin_pool = ConnectionPool(
        settings.database_url,
        min_size=0,
        max_size=1,
        kwargs={"autocommit": True, "row_factory": dict_row},
        open=False,
    )
    store = store or S3ObjectStore.from_settings(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool.open(wait=True, timeout=10)
        write_pool.open(wait=False)
        admin_pool.open(wait=False)
        yield
        admin_pool.close()
        write_pool.close()
        pool.close()

    app = FastAPI(title="figurefootnote", lifespan=lifespan)
    app.state.pool, app.state.store = pool, store
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals["kind_color"] = lambda k: KIND_COLORS.get(k, "#495057")
    templates.env.globals["table_rows"] = table_rows
    templates.env.globals["allow_changes"] = settings.ui_allow_changes
    try:
        from importlib.metadata import version as _pkg_version

        templates.env.globals["version"] = _pkg_version("figurefootnote")
    except Exception:  # running from a source tree without installed metadata
        templates.env.globals["version"] = ""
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

    @app.get("/readyz")
    def readyz():
        """Readiness (503 until ready): database, migrations, object store, an index for
        every active build, the pinned search model present offline; plus the answer
        backend and admission counters (informational)."""
        from fastapi.responses import JSONResponse

        from figurefootnote import ops

        provider = (
            f"{answer_provider.provider}/{answer_provider.model}"
            if answer_provider is not None
            else "none (questions are stored as policy_blocked)"
        )
        usable = [c.value for c in _offered() if c.usable]
        extra = {
            "answer_backend": {"ok": True, "detail": provider},
            "answer_models": {"ok": True, "detail": ", ".join(usable) or "none"},
            "admission": {"ok": True, "detail": admissions.snapshot()},
        }
        # The object store is probed first, without holding a database connection, and
        # with short timeouts; the pool wait is short too, so the probe never piles up.
        store_check = ops.object_store_check(settings, getattr(store, "bucket", None))
        try:
            with pool.connection(timeout=2) as conn:
                report = ops.readiness(conn, store, settings, need=("api",), extra=extra,
                                       store_check=store_check)  # fmt: skip
        except Exception as e:  # the pool itself cannot reach the database
            report = {
                "ready": False,
                "checks": {"database": {"ok": False, "detail": str(e)[:300]}, **extra},
            }
        return JSONResponse(report, status_code=200 if report["ready"] else 503)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, deleted: str | None = None):
        with pool.connection() as conn:
            docs = queries.list_documents(conn)
            job_list = _jobs_view(conn)
        return templates.TemplateResponse(
            request,
            "documents.html",
            {"docs": docs, "jobs": job_list, "deleted": deleted,
             "upload_max_mb": settings.upload_max_mb},
        )  # fmt: skip

    # -- library changes: upload, ingest jobs, delete --------------------------------------

    def _check_change(request: Request) -> None:
        """Library changes need FF_UI_ALLOW_CHANGES and a same-origin request."""
        if not settings.ui_allow_changes:
            raise HTTPException(403, "changes from the web UI are off (FF_UI_ALLOW_CHANGES)")
        _same_origin(request)

    def _jobs_view(conn, limit: int = 10) -> dict:
        """Recent jobs with elapsed times, a stale flag and the parse estimate."""
        rows = jobs_repo.recent(conn, limit)
        per_page = jobs_repo.parse_seconds_per_page(conn) if rows else None
        now = dt.datetime.now(dt.UTC)
        out = []
        for j in rows:
            j = dict(j)
            j["result"] = j["result"] or {}
            end = j["finished_at"] or now
            started = j["started_at"]
            j["elapsed_s"] = int((end - started).total_seconds()) if started else None
            j["phase_elapsed_s"] = (
                int((now - j["phase_started_at"]).total_seconds())
                if j["phase_started_at"] and j["status"] == "running"
                else None
            )
            j["stale"] = bool(
                j["status"] == "running" and j["heartbeat_at"]
                and (now - j["heartbeat_at"]).total_seconds() > jobs_repo.STALE_S
            )  # fmt: skip
            # Labelled an estimate in the UI: the median of this host's earlier parses.
            j["parse_estimate_s"] = (
                int(per_page * j["page_count"]) if per_page and j["page_count"] else None
            )
            out.append(j)
        # A finished job keeps its row until dismissed; its document may have been deleted
        # since, so links to it are only shown while it still exists.
        keys = list({j["result"]["document_key"] for j in out if j["result"].get("document_key")})
        live = (
            {r["key"] for r in conn.execute(
                "SELECT key FROM documents WHERE key = ANY(%s)", (keys,)).fetchall()}
            if keys else set()
        )  # fmt: skip
        for j in out:
            j["doc_gone"] = bool(j["result"].get("document_key")) and (
                j["result"]["document_key"] not in live
            )
        return {"jobs": out, "active": any(j["status"] in jobs_repo.ACTIVE for j in out)}

    def _store_upload(tmp_path: Path, sha: str, nbytes: int, filename: str,
                      key: str | None, title: str | None, describe: bool) -> dict:  # fmt: skip
        """Runs in the threadpool: checks, object-store upload, queued job row."""
        from figurefootnote.pdf import PdfError, open_pdf

        try:
            doc = open_pdf(tmp_path)
            pages = len(doc)
            doc.close()
        except PdfError as e:
            raise HTTPException(400, f"not a readable PDF: {e}") from None
        if pages == 0 or pages > settings.max_pages:
            raise HTTPException(400, f"page count {pages} outside 1..{settings.max_pages}")
        with pool.connection() as conn:
            owner = conn.execute(
                "SELECT d.key FROM document_versions v JOIN documents d ON d.id = v.document_id"
                " JOIN active_builds a ON a.document_id = d.id"
                " JOIN builds b ON b.id = a.build_id AND b.document_version_id = v.id"
                " WHERE v.sha256 = %s",
                (sha,),
            ).fetchone()
            if owner:
                raise HTTPException(409, f"already in the library as {owner['key']!r}")
            if jobs_repo.active_with_sha(conn, sha):
                raise HTTPException(409, "the same file is already queued or being ingested")
        job_id = uuid.uuid4()
        object_key = f"uploads/{job_id}.pdf"
        store.put(object_key, tmp_path.read_bytes(), "application/pdf")
        with admin_pool.connection() as conn:
            return jobs_repo.create(
                conn, job_id=job_id, filename=filename, upload_object_key=object_key,
                sha256=sha, nbytes=nbytes, page_count=pages, document_key=key, title=title,
                describe_figures=describe,
            )  # fmt: skip

    @app.put("/api/uploads", status_code=202)
    async def api_upload(
        request: Request,
        filename: str,
        key: str | None = None,
        title: str | None = None,
        describe: bool = True,
    ) -> dict:
        """The PDF is the raw request body (no multipart): `PUT /api/uploads?filename=…`.
        It is stored and queued; `figurefootnote worker` ingests it."""
        from figurefootnote.ingest.fetch import PDF_MAGIC, FetchError, validate_document_key

        _check_change(request)
        limit = settings.upload_max_mb * 1024 * 1024
        key = (key or "").strip() or None
        title = (title or "").strip()[:500] or None
        filename = filename.strip()[:200] or "upload.pdf"
        if key:
            try:
                validate_document_key(key)
            except FetchError as e:
                raise HTTPException(400, str(e).replace("--document-key", "key")) from None
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise HTTPException(413, f"file larger than FF_UPLOAD_MAX_MB={settings.upload_max_mb}")
        h, n, head = hashlib.sha256(), 0, b""
        with tempfile.TemporaryDirectory(prefix="ff-upload-") as tmp:
            path = Path(tmp) / "upload.pdf"
            with path.open("wb") as f:
                async for chunk in request.stream():
                    n += len(chunk)
                    if n > limit:
                        raise HTTPException(
                            413, f"file larger than FF_UPLOAD_MAX_MB={settings.upload_max_mb}"
                        )
                    if len(head) < 1024:
                        head += chunk[: 1024 - len(head)]
                    h.update(chunk)
                    f.write(chunk)
            if n == 0:
                raise HTTPException(400, "empty upload")
            if PDF_MAGIC not in head:
                raise HTTPException(400, "not a PDF (no %PDF- header)")
            job = await run_in_threadpool(
                _store_upload, path, h.hexdigest(), n, filename, key, title, describe
            )
        return {"job": job}

    @app.get("/api/jobs")
    def api_jobs() -> dict:
        with pool.connection() as conn:
            return _jobs_view(conn)

    @app.get("/library/jobs", response_class=HTMLResponse)
    def jobs_panel(request: Request):
        """The jobs panel alone (the library page polls it while jobs are active)."""
        with pool.connection() as conn:
            ctx = {"jobs": _jobs_view(conn)}
        return templates.TemplateResponse(request, "_jobs.html", ctx)

    @app.get("/api/jobs/{job_id}")
    def api_job(job_id: UUID) -> dict:
        with pool.connection() as conn:
            job = jobs_repo.get(conn, job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.post("/api/jobs/{job_id}/{action}")
    def api_job_action(request: Request, job_id: UUID, action: str) -> dict:
        """cancel (queued only) | retry (failed or interrupted) | dismiss (finished)."""
        _check_change(request)
        fn = {"cancel": jobs_repo.cancel, "retry": jobs_repo.retry,
              "dismiss": jobs_repo.dismiss}.get(action)  # fmt: skip
        if fn is None:
            raise HTTPException(404, f"unknown action {action!r}")
        with admin_pool.connection() as conn:
            job = fn(conn, job_id)
        if job is None:
            raise HTTPException(409, f"cannot {action} this job in its current state")
        if action in ("dismiss", "cancel"):  # a retry still needs its upload
            store.delete_prefix(job["upload_object_key"])
        return job

    def _delete_blockers(conn, key: str) -> str | None:
        if jobs_repo.active_for_document(conn, key):
            return "an upload for this document is queued or being ingested"
        latest = conn.execute(
            "SELECT b.status FROM builds b JOIN document_versions v"
            " ON v.id = b.document_version_id JOIN documents d ON d.id = v.document_id"
            " WHERE d.key = %s ORDER BY b.started_at DESC LIMIT 1",
            (key,),
        ).fetchone()
        if latest and latest["status"] in ("staging", "validated"):
            return "a build of this document is in progress"
        return None

    @app.get("/documents/{key}/delete", response_class=HTMLResponse)
    def delete_page(request: Request, key: str):
        from figurefootnote.ingest import repository as repo

        with pool.connection() as conn:  # a dry run only reads
            try:
                plan = repo.delete_document(conn, store, key, dry_run=True)
            except LookupError:
                raise HTTPException(404, f"no document {key!r}") from None
            blocker = _delete_blockers(conn, key)
        return templates.TemplateResponse(
            request, "delete.html", {"key": key, "plan": plan, "blocker": blocker, "error": None}
        )

    @app.post("/documents/{key}/delete")
    async def delete_submit(request: Request, key: str):
        from figurefootnote.ingest import repository as repo

        _check_change(request)
        form = parse_qs((await request.body()).decode("utf-8", errors="replace"))
        confirm = (form.get("confirm") or [""])[0].strip()
        keep_cache = "keep_cache" in form

        def run():
            with pool.connection() as conn:
                try:
                    plan = repo.delete_document(conn, store, key, dry_run=True)
                except LookupError:
                    raise HTTPException(404, f"no document {key!r}") from None
                blocker = _delete_blockers(conn, key)
            if blocker or confirm != key:
                error = blocker or "type the document key exactly to confirm"
                return {"key": key, "plan": plan, "blocker": blocker, "error": error}
            with admin_pool.connection() as conn:
                repo.delete_document(conn, store, key, keep_cache=keep_cache)
            return None

        ctx = await run_in_threadpool(run)
        if ctx is not None:
            return templates.TemplateResponse(request, "delete.html", ctx, status_code=409)
        return RedirectResponse(f"/?deleted={key}", status_code=303)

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

    def _answer(body: AnswerIn, gone: threading.Event) -> dict:
        """Validate, admit, answer. Runs in the threadpool; `gone` is set when the client
        disconnects (then no provider call is started)."""
        from figurefootnote.answer.service import AnswerAborted, ask

        q = " ".join((body.question or "").split())
        if not q:
            raise HTTPException(400, "empty question")
        if len(q) > settings.answer_max_question_chars:
            raise HTTPException(400, f"question longer than {settings.answer_max_question_chars}")
        if settings.answer_max_concurrent <= 0:
            raise HTTPException(503, "answers are disabled (FF_ANSWER_MAX_CONCURRENT=0)")
        adapter = _adapter_for(body.model)
        backend = getattr(adapter, "provider", None) or "none"
        with pool.connection() as conn:
            try:
                collections_repo.check_documents(conn, body.documents or [])
                if body.collection:
                    collections_repo.document_keys(conn, body.collection)
            except UnknownScope as e:
                raise HTTPException(404, str(e)) from None
        adm = admissions.for_backend(backend)
        try:
            with adm.slot(cancelled=gone.is_set):
                # Checked (and reserved) after admission, so a request that queued is
                # checked against the calls made while it waited.
                _reserve_daily(backend, adapter)
                try:
                    budget = CallBudget(
                        settings.answer_max_calls_per_run, settings.answer_max_cost_per_run,
                        deadline_s=settings.answer_deadline_s,
                    )  # fmt: skip
                    emb = get_embedder()
                    # The write connection is taken only to store the answer (after the call).
                    with pool.connection() as conn:
                        return ask(conn, store, emb, settings, adapter, q,
                                   documents=body.documents or None,
                                   collection=body.collection or None, images=body.images,
                                   source="api", budget=budget, abort=gone.is_set,
                                   writer=write_pool.connection)  # fmt: skip
                finally:
                    _unreserve_daily(backend)  # the stored row now carries the real count
        except Rejected as e:
            raise HTTPException(
                429, f"{e}; retry later", headers={"Retry-After": str(e.retry_after_s)}
            ) from None
        except (Cancelled, AnswerAborted):
            raise HTTPException(499, "client closed the request") from None
        except UnknownScope as e:
            raise HTTPException(404, str(e)) from None

    async def _answer_async(body: AnswerIn, request: Request) -> dict:
        gone = threading.Event()
        finished = False

        async def watch() -> None:
            # Stopped by the `finished` flag, not by task.cancel(): is_disconnected() runs
            # in its own anyio cancel scope, which can swallow an outer cancellation and
            # leave the watcher polling forever.
            while not finished and not gone.is_set():
                if await request.is_disconnected():
                    gone.set()
                    return
                await asyncio.sleep(Admission.POLL_S)

        watcher = asyncio.create_task(watch())
        try:
            return await run_in_threadpool(_answer, body, gone)
        finally:
            finished = True
            await watcher

    def _get_answer(answer_id: UUID) -> dict:
        with pool.connection() as conn:
            a = answers_repo.get(conn, answer_id)
        if a is None:
            raise HTTPException(404, "no such answer")
        return a

    @app.post("/api/answers")
    async def api_answer(body: AnswerIn, request: Request) -> dict:
        return await _answer_async(body, request)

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
                "form": form or {}, "provider": answer_provider,
                "choices": _picker_choices(), "default_choice": default_choice}  # fmt: skip

    def _picker_choices() -> list:
        """The picker's entries: the default adapter first (also when it was passed in and
        is not in FF_ANSWER_MODELS), then the offered models."""
        choices = _offered()
        if default_choice and default_choice not in {c.value for c in choices}:
            choices.insert(0, provider_registry.AnswerChoice(
                answer_provider.provider, answer_provider.model, True))  # fmt: skip
        return choices

    # -- answer models offered on /ask (0.2.0) -----------------------------------------------

    def _models_context(error: str | None = None, notice: str | None = None,
                        form: dict | None = None) -> dict:  # fmt: skip
        return {"choices": _picker_choices(), "providers": provider_registry.answer_providers(),
                "default_choice": default_choice, "error": error, "notice": notice,
                "form": form or {}}  # fmt: skip

    @app.get("/models", response_class=HTMLResponse)
    def models_page(request: Request, added: str | None = None, removed: str | None = None):
        notice = f"Added {added}." if added else (f"Removed {removed}." if removed else None)
        ctx = _models_context(notice=notice)
        return templates.TemplateResponse(request, "models.html", ctx)

    @app.post("/models")
    async def models_add(request: Request):
        """Add a provider:model to the /ask picker. No provider call is made: a wrong ID
        shows up as a provider error on the first question that uses it."""
        _check_change(request)
        form = parse_qs((await request.body()).decode("utf-8", errors="replace"))
        provider = (form.get("provider") or [""])[0].strip()
        model = (form.get("model") or [""])[0].strip()

        def run() -> str | None:
            why = offered_repo.check(provider, model, provider_registry.answer_providers())
            if why:
                return why
            if f"{provider}:{model}" in {c.value for c in _picker_choices()}:
                return f"{provider}:{model} is already offered"
            try:
                with admin_pool.connection() as conn:
                    offered_repo.add(conn, provider, model)
            except ValueError as e:
                return str(e)
            return None

        error = await run_in_threadpool(run)
        if error:
            ctx = await run_in_threadpool(
                _models_context, error, None, {"provider": provider, "model": model}
            )
            return templates.TemplateResponse(request, "models.html", ctx, status_code=400)
        return RedirectResponse(f"/models?added={provider}:{model}", status_code=303)

    @app.post("/models/remove")
    async def models_remove(request: Request):
        """Remove a model added on this page (.env models are changed in .env)."""
        _check_change(request)
        form = parse_qs((await request.body()).decode("utf-8", errors="replace"))
        provider = (form.get("provider") or [""])[0].strip()
        model = (form.get("model") or [""])[0].strip()

        def run() -> bool:
            with admin_pool.connection() as conn:
                return offered_repo.remove(conn, provider, model)

        if not await run_in_threadpool(run):
            ctx = await run_in_threadpool(
                _models_context, f"{provider}:{model} was not added here (models from .env "
                "are changed in .env)")  # fmt: skip
            return templates.TemplateResponse(request, "models.html", ctx, status_code=409)
        with adapters_lock:
            adapters.pop(f"{provider}:{model}", None)
        return RedirectResponse(f"/models?removed={provider}:{model}", status_code=303)

    @app.get("/ask", response_class=HTMLResponse)
    def ask_page(
        request: Request,
        document: Annotated[list[str] | None, Query()] = None,
        collection: str | None = None,
    ):
        """`?document=KEY` (repeatable) and `?collection=KEY` pre-select the scope."""
        form = {"document": document or [], "collection": [collection] if collection else []}
        return templates.TemplateResponse(request, "ask.html", _ask_form_context(form=form))

    @app.post("/ask")
    async def ask_submit(request: Request):
        _same_origin(request)  # a cross-site page must not trigger paid calls
        # URL-encoded form parsed with the standard library (no multipart dependency).
        raw = (await request.body()).decode("utf-8", errors="replace")
        form = parse_qs(raw, keep_blank_values=True)
        body = AnswerIn(
            question=(form.get("q") or [""])[0],
            documents=[d for d in form.get("document", []) if d] or None,
            collection=(form.get("collection") or [""])[0] or None,
            images="no_images" not in form,
            model=(form.get("model") or [""])[0] or None,
        )
        try:
            a = await _answer_async(body, request)
        except HTTPException as e:
            ctx = await run_in_threadpool(_ask_form_context, e.detail, form)
            return templates.TemplateResponse(request, "ask.html", ctx, status_code=e.status_code,
                                              headers=e.headers)  # fmt: skip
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
