"""PDF -> versioned evidence records: fetch, stage a build, validate, activate.

    fetch bytes ─► sha256 ─► known version with a finished build?
                     │          ├─ same pipeline fingerprint ─► duplicate (no-op)
                     │          └─ different fingerprint ─► stale_pipeline (no-op; --rebuild)
                     │ no / --rebuild
                     ▼
    new build (status=staging, advisory-locked by this process)
      parse (Docling) ─► per page: render PNG, text layer, page row, elements, crops
      links, parser JSON, manifest
                     ▼
    validate (structure) ── fail ─► status=failed, active build untouched
                     ▼ ok
    enrich figures ─► chunk ─► embed ─► validate index ── fail ─► status=failed
                     ▼ ok (index version 'ready')
    activate_checked (one transaction, document row locked):
      not the newest version of the document ─► status=ready (inactive)
      regression gate vs the *current* active build fails ─► status=failed
      otherwise swap active_builds + active_indexes together ─► status=active

Every attempt is recorded in ingest_requests, including rejected input and crashes.
A process killed mid-build leaves status=staging with its advisory lock released;
`figurefootnote builds reap` marks such builds abandoned (and --gc deletes them).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

import psycopg
import pypdfium2 as pdfium

from figurefootnote import db, progress
from figurefootnote.config import Settings
from figurefootnote.ingest import repository as repo
from figurefootnote.ingest.fetch import (
    FetchedPdf,
    FetchError,
    fetch_pdf,
    slugify,
    validate_document_key,
)
from figurefootnote.ingest.validate import validate_build
from figurefootnote.parsing.model import ParsedDocument, ParsedElement
from figurefootnote.pdf import (
    BBox,
    PdfError,
    bbox_within,
    crop_box_px,
    open_pdf,
    page_geometry,
    page_text_layer,
    png_bytes,
    render_page,
)
from figurefootnote.storage import (
    ObjectStore,
    crop_key,
    manifest_key,
    page_render_key,
    parser_output_key,
    source_key,
)

log = logging.getLogger(__name__)

PIPELINE_VERSION = "stage1-v2"  # bump when this module changes what it stores
VISUAL_KINDS = ("table", "picture")
INPUT_ERRORS = (FetchError, PdfError)  # logged as 'rejected'


class Parser(Protocol):
    name: str
    version: str
    ocr_engine: str | None

    def options(self) -> dict[str, Any]: ...
    def parse(self, pdf_path: Path) -> ParsedDocument: ...


@dataclass
class IngestResult:
    # new_version | rebuilt | duplicate | stale_pipeline | ready | failed
    outcome: str
    document_key: str
    document_id: UUID
    version_id: UUID
    sha256: str
    build_id: UUID | None
    build_status: str | None
    message: str
    validation: dict | None = None
    summary: dict = field(default_factory=dict)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Indexer(Protocol):
    """Stage-2 steps before activation (see figurefootnote.index.service.BuildIndexer)."""

    def prepare(self, conn: psycopg.Connection, build_id: UUID) -> Any: ...


class Ingestor:
    def __init__(
        self, settings: Settings, store: ObjectStore, parser: Parser, indexer: Indexer
    ) -> None:
        self.settings = settings
        self.store = store
        self.parser = parser
        self.indexer = indexer  # a build is never activated without its index

    def fingerprint(self) -> str:
        """Hash of everything that changes stored output (not activation policy)."""
        blob = json.dumps(
            {
                "pipeline": PIPELINE_VERSION,
                "parser": self.parser.options(),
                "render_dpi": self.settings.render_dpi,
                "crop_padding_pt": self.settings.crop_padding_pt,
                "bbox_tolerance_pt": self.settings.bbox_tolerance_pt,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------------------------
    def ingest(
        self,
        source: str,
        *,
        document_key: str | None = None,
        title: str | None = None,
        rebuild: bool = False,
        allow_degraded: bool = False,
        source_label: str | None = None,
    ) -> IngestResult:
        """Ingest one PDF. Bad input raises FetchError/PdfError (logged as 'rejected');
        any other exception is logged as 'failed' and re-raised. `source_label` replaces
        the recorded source (a browser upload is a temp file; it records 'upload:NAME')."""
        sha: str | None = None
        try:
            if document_key is not None:
                validate_document_key(document_key)
            fetched = fetch_pdf(
                source,
                max_bytes=self.settings.max_pdf_bytes,
                timeout_s=self.settings.fetch_timeout_s,
            )
            sha = fetched.sha256
            if source_label:
                fetched.source_uri = source_label
            try:
                pdf_doc = open_pdf(fetched.path)
                try:
                    return self._ingest_open(
                        fetched, pdf_doc, document_key, title, rebuild, allow_degraded
                    )
                finally:
                    pdf_doc.close()
            finally:
                fetched.cleanup()
        except INPUT_ERRORS as e:
            self._log_attempt(source_label or source, sha, "rejected", str(e))
            raise
        except BaseException as e:  # includes KeyboardInterrupt
            self._log_attempt(source_label or source, sha, "failed", f"{type(e).__name__}: {e}")
            raise

    def _log_attempt(self, source: str, sha: str | None, outcome: str, detail: str) -> None:
        """Best effort, on its own connection: never masks the original error."""
        try:
            with db.connect(self.settings.database_url) as conn:
                version = repo.find_version(conn, sha) if sha else None
                repo.log_request(
                    conn,
                    source_uri=source,
                    sha256=sha,
                    outcome=outcome,
                    document_id=version["document_id"] if version else None,
                    version_id=version["id"] if version else None,
                    detail=detail[:4000],
                )
        except Exception:
            log.exception("could not record ingest attempt for %s", source)

    def _ingest_open(
        self,
        fetched: FetchedPdf,
        pdf_doc: pdfium.PdfDocument,
        document_key: str | None,
        title: str | None,
        rebuild: bool,
        allow_degraded: bool,
    ) -> IngestResult:
        page_count = len(pdf_doc)
        if page_count == 0 or page_count > self.settings.max_pages:
            raise FetchError(f"page count {page_count} outside 1..{self.settings.max_pages}")
        try:
            meta = {k: v for k, v in pdf_doc.get_metadata_dict(skip_empty=True).items()}
        except Exception:
            meta = {}

        with db.connect(self.settings.database_url) as conn:
            version = repo.find_version(conn, fetched.sha256)
            created = False
            note = ""
            if version is None:
                doc, note = self._document_for_new_bytes(
                    conn, fetched, document_key, title or meta.get("Title")
                )
                skey = source_key(fetched.sha256)
                if not self.store.exists(skey):  # content-addressed: upload once
                    self.store.put(skey, fetched.path.read_bytes(), "application/pdf")
                version, created = repo.insert_version(
                    conn,
                    doc["id"],
                    fetched.sha256,
                    fetched.byte_size,
                    page_count,
                    skey,
                    fetched.source_uri,
                    meta,
                )
            doc_id, doc_key = version["document_id"], self._doc_key(conn, version)
            if document_key and document_key != doc_key:
                note = f" (bytes already registered as '{doc_key}'; --document-key ignored)"

            fingerprint = self.fingerprint()
            if not created and not rebuild:
                prior = conn.execute(
                    "SELECT id, status, pipeline_fingerprint FROM builds"
                    " WHERE document_version_id = %s"
                    " AND status IN ('active', 'superseded', 'ready')"
                    " ORDER BY (status = 'active') DESC, started_at DESC LIMIT 1",
                    (version["id"],),
                ).fetchone()
                if prior is not None:
                    same = prior["pipeline_fingerprint"] == fingerprint
                    outcome = "duplicate" if same else "stale_pipeline"
                    msg = (
                        f"{outcome}: version {fetched.sha256[:12]} already has"
                        f" {prior['status']} build {prior['id']}"
                        + (
                            ""
                            if same
                            else f" from a different pipeline ({prior['pipeline_fingerprint']}"
                            f" vs current {fingerprint}); run with --rebuild to re-extract"
                        )
                        + note
                    )
                    has_index = conn.execute(
                        "SELECT 1 FROM active_indexes WHERE document_id = %s", (doc_id,)
                    ).fetchone()
                    if not has_index:  # e.g. a build made before stage 2
                        msg += (
                            f"; no active index: run `figurefootnote enrich --document {doc_key}`"
                        )
                    repo.log_request(
                        conn,
                        source_uri=fetched.source_uri,
                        sha256=fetched.sha256,
                        outcome=outcome,
                        document_id=doc_id,
                        version_id=version["id"],
                        build_id=prior["id"],
                        detail=msg,
                    )
                    return IngestResult(
                        outcome,
                        doc_key,
                        doc_id,
                        version["id"],
                        fetched.sha256,
                        prior["id"],
                        prior["status"],
                        msg,
                    )

            result = self._build(
                conn, fetched, pdf_doc, version, doc_id, fingerprint, allow_degraded
            )
            if result.build_status == "active":
                result.outcome = "new_version" if created else "rebuilt"
            elif result.build_status == "ready":
                result.outcome = "ready"
            else:
                result.outcome = "failed"
            result.document_key = doc_key
            result.message += note
            repo.log_request(
                conn,
                source_uri=fetched.source_uri,
                sha256=fetched.sha256,
                outcome=result.outcome,
                document_id=doc_id,
                version_id=version["id"],
                build_id=result.build_id,
                detail=result.message,
            )
            return result

    @staticmethod
    def _document_for_new_bytes(
        conn: psycopg.Connection, fetched: FetchedPdf, document_key: str | None, title: str | None
    ) -> tuple[dict, str]:
        """Choose the document that new (never seen) bytes belong to.

        An explicit --document-key means "a new version of that document". A key derived
        from the file name never attaches to an existing document: names like main.pdf
        or 1706.xxxxx collide across unrelated PDFs, so we add a hash suffix instead.
        """
        if document_key:
            return repo.upsert_document(conn, document_key, title), ""
        key = slugify(fetched.name_hint, f"doc-{fetched.sha256[:12]}")
        doc = repo.insert_document_if_absent(conn, key, title)
        if doc is not None:
            return doc, ""
        suffixed = f"{key}-{fetched.sha256[:8]}"
        note = f" (default key '{key}' belongs to another document; using '{suffixed}')"
        return repo.upsert_document(conn, suffixed, title), note

    @staticmethod
    def _doc_key(conn: psycopg.Connection, version: dict) -> str:
        if "document_key" in version:
            return version["document_key"]
        return conn.execute(
            "SELECT key FROM documents WHERE id = %s", (version["document_id"],)
        ).fetchone()["key"]

    # ------------------------------------------------------------------------------------
    def _build(
        self,
        conn: psycopg.Connection,
        fetched: FetchedPdf,
        pdf_doc: pdfium.PdfDocument,
        version: dict,
        doc_id: UUID,
        fingerprint: str,
        allow_degraded: bool,
    ) -> IngestResult:
        version_lock = repo.lock_key("version", version["id"])
        if not repo.try_advisory_lock(conn, version_lock):
            raise RuntimeError(f"another build of version {version['id']} is in progress")
        build_id = uuid4()
        build_lock = repo.lock_key("build", build_id)
        # Lock before the row exists, so a reaper can never see it unlocked while we live.
        repo.try_advisory_lock(conn, build_lock)
        try:
            repo.create_build(
                conn,
                build_id,
                version["id"],
                pipeline_version=PIPELINE_VERSION,
                fingerprint=fingerprint,
                parser_name=self.parser.name,
                parser_version=self.parser.version,
                options={
                    "parser": self.parser.options(),
                    "render_dpi": self.settings.render_dpi,
                    "crop_padding_pt": self.settings.crop_padding_pt,
                    "bbox_tolerance_pt": self.settings.bbox_tolerance_pt,
                },
                ocr_engine=self.parser.ocr_engine,
            )
            log.info("build %s staging for %s", build_id, fetched.source_uri)
            try:
                parsed, stats = self._stage(conn, build_id, fetched.path, pdf_doc)
                progress.report("validate")
                report = validate_build(
                    conn,
                    self.store,
                    build_id,
                    expected_pages=len(pdf_doc),
                    tolerance_pt=self.settings.bbox_tolerance_pt,
                    parser_failed=parsed.failed,
                    max_dropped_bbox_rate=self.settings.max_dropped_bbox_rate,
                )
                summary = repo.build_summary(conn, build_id)
                if not report.ok:
                    repo.mark_failed(conn, build_id, "validation failed", report.as_dict())
                    return IngestResult(
                        "failed",
                        "",
                        doc_id,
                        version["id"],
                        fetched.sha256,
                        build_id,
                        "failed",
                        "validation failed: " + "; ".join(report.errors[:5]),
                        report.as_dict(),
                        summary,
                    )
                repo.mark_validated(conn, build_id, report.as_dict())
                prep = self.indexer.prepare(conn, build_id)
                summary["enrichment"] = prep.enrichment
                summary["index"] = {
                    "index_version_id": str(prep.index.index_version_id),
                    **prep.index.stats,
                }
                if not prep.ok:
                    errs = prep.index.validation.get("errors", [])
                    repo.mark_failed(
                        conn,
                        build_id,
                        "index validation failed: " + "; ".join(errs[:5]),
                        {**report.as_dict(), "index": prep.index.validation},
                    )
                    return IngestResult(
                        "failed",
                        "",
                        doc_id,
                        version["id"],
                        fetched.sha256,
                        build_id,
                        "failed",
                        "index validation failed: " + "; ".join(errs[:5]),
                        {**report.as_dict(), "index": prep.index.validation},
                        summary,
                    )
                progress.report("activate")
                act = repo.activate_checked(
                    conn,
                    build_id,
                    prep.index.index_version_id,
                    allow_degraded=allow_degraded,
                    tolerance=self.settings.gate_tolerance,
                )
            except BaseException as e:  # includes KeyboardInterrupt
                try:
                    repo.mark_failed(conn, build_id, f"{type(e).__name__}: {e}")
                except Exception:
                    log.exception("could not mark build %s failed", build_id)
                raise
            if act.activated:
                msg = f"build {build_id} active" + (
                    f" (replaced {act.previous_build_id})" if act.previous_build_id else ""
                )
            else:
                msg = f"build {build_id} {act.status}: {act.reason}"
            return IngestResult(
                "",
                "",
                doc_id,
                version["id"],
                fetched.sha256,
                build_id,
                act.status,
                msg,
                {**report.as_dict(), "gate": act.gate},
                {**summary, **stats},
            )
        finally:
            for key in (build_lock, version_lock):
                with contextlib.suppress(Exception):
                    repo.advisory_unlock(conn, key)

    # ------------------------------------------------------------------------------------
    def _stage(
        self, conn: psycopg.Connection, build_id: UUID, path: Path, pdf_doc: pdfium.PdfDocument
    ) -> tuple[ParsedDocument, dict]:
        t0 = time.monotonic()
        progress.report("parse", None, len(pdf_doc))
        parsed = self.parser.parse(path)
        parse_s = time.monotonic() - t0
        resolved = getattr(self.parser, "resolved_models", None)
        models_resolved = resolved() if callable(resolved) else None
        repo.heartbeat(conn, build_id)

        by_page: dict[int, list[ParsedElement]] = defaultdict(list)
        for el in parsed.elements:
            by_page[el.page_no].append(el)
        unknown_pages = sorted(set(by_page) - set(range(1, len(pdf_doc) + 1)))

        ref_ids: dict[str, UUID] = {}
        seq = 0
        crops = fallbacks = dropped = 0
        t1 = time.monotonic()
        for page_no in range(1, len(pdf_doc) + 1):
            progress.report("pages", page_no - 1, len(pdf_doc))
            page = pdf_doc[page_no - 1]
            try:
                geom = page_geometry(page, page_no)
                try:
                    raw_text = page_text_layer(page)
                except Exception:
                    raw_text = ""
                text_chars = sum(1 for ch in raw_text if not ch.isspace())

                render_id, img, render_err = None, None, None
                try:
                    img = render_page(page, self.settings.render_dpi)
                    png = png_bytes(img)
                    key = page_render_key(build_id, page_no)
                    self.store.put(key, png, "image/png")
                    render_id = repo.insert_artifact(
                        conn,
                        build_id=build_id,
                        kind="page_render",
                        object_key=key,
                        content_type="image/png",
                        byte_size=len(png),
                        sha256=_sha(png),
                        width_px=img.width,
                        height_px=img.height,
                    )
                except Exception as e:
                    render_err = f"{type(e).__name__}: {e}"
                    log.warning("page %d render failed: %s", page_no, render_err)

                pp = parsed.pages.get(page_no)
                els = by_page.get(page_no, [])
                status, detail = self._page_status(parsed, pp, els, text_chars, render_err)
                sx = sy = 1.0
                if pp and pp.width_pt and pp.height_pt:
                    sx, sy = geom.width_pt / pp.width_pt, geom.height_pt / pp.height_pt
                    if abs(sx - 1) > 0.002 or abs(sy - 1) > 0.002:
                        detail = (detail + "; " if detail else "") + (
                            f"parser page size {pp.width_pt:.1f}x{pp.height_pt:.1f} differs "
                            f"from rendered {geom.width_pt:.1f}x{geom.height_pt:.1f}; bboxes scaled"
                        )
                ocr_cells = pp.ocr_cells if pp else 0
                txt_cells = (pp.text_cells - ocr_cells) if pp else 0
                text_source = (
                    "mixed"
                    if ocr_cells and txt_cells
                    else "ocr"
                    if ocr_cells
                    else "pdf_text"
                    if txt_cells or text_chars
                    else "none"
                )

                with conn.transaction():
                    page_id = repo.insert_page(
                        conn,
                        {
                            "build_id": build_id,
                            "page_no": page_no,
                            "width_pt": geom.width_pt,
                            "height_pt": geom.height_pt,
                            "rotation": geom.rotation,
                            "mediabox": list(geom.mediabox),
                            "text_layer_chars": text_chars,
                            "raw_text": raw_text,
                            "parser_text_cells": pp.text_cells if pp else 0,
                            "parser_ocr_cells": ocr_cells,
                            "text_source": text_source,
                            "extraction_status": status,
                            "status_detail": detail,
                            "render_artifact_id": render_id,
                            "render_dpi": self.settings.render_dpi if render_id else None,
                        },
                    )
                    for el in els:
                        bbox = _scale(el.bbox, sx, sy)
                        if bbox is not None and not bbox_within(
                            bbox, geom.width_pt, geom.height_pt, self.settings.bbox_tolerance_pt
                        ):
                            log.warning(
                                "page %d: dropping out-of-page bbox for %s", page_no, el.ref
                            )
                            el.payload = {**el.payload, "dropped_bbox": bbox.as_list()}
                            bbox = None
                            dropped += 1
                        element_id = uuid4()
                        crop_id, crop_status = None, "not_applicable"
                        if el.kind in VISUAL_KINDS:
                            crop_id, crop_status = self._crop(conn, build_id, element_id, img, bbox)
                            crops += crop_status == "cropped"
                        repo.insert_element(
                            conn,
                            {
                                "id": element_id,
                                "build_id": build_id,
                                "page_id": page_id,
                                "seq": seq,
                                "kind": el.kind,
                                "source_label": el.source_label,
                                "source_ref": el.ref,
                                "part_index": el.part_index,
                                "content_layer": el.content_layer,
                                "bbox_l": bbox.l if bbox else None,
                                "bbox_t": bbox.t if bbox else None,
                                "bbox_r": bbox.r if bbox else None,
                                "bbox_b": bbox.b if bbox else None,
                                "text": el.text,
                                "payload": el.payload,
                                "extraction_method": el.method,
                                "crop_artifact_id": crop_id,
                                "crop_status": crop_status,
                            },
                        )
                        ref_ids.setdefault(el.ref, element_id)
                        seq += 1
                    if status == "parser_failed" and text_chars:
                        # Keep the page's own text layer as page-level evidence.
                        repo.insert_element(
                            conn,
                            {
                                "build_id": build_id,
                                "page_id": page_id,
                                "seq": seq,
                                "kind": "page_text",
                                "source_label": None,
                                "source_ref": None,
                                "bbox_l": 0.0,
                                "bbox_t": 0.0,
                                "bbox_r": geom.width_pt,
                                "bbox_b": geom.height_pt,
                                "text": raw_text,
                                "extraction_method": "pdfium.text_layer",
                                "crop_status": "page_fallback",
                            },
                        )
                        seq += 1
                        fallbacks += 1
            finally:
                page.close()
            repo.heartbeat(conn, build_id)
        render_s = time.monotonic() - t1

        n_links = 0
        for lk in parsed.links:
            a, b = ref_ids.get(lk.from_ref), ref_ids.get(lk.to_ref)
            if a and b:
                repo.insert_link(conn, build_id, a, b, lk.relation, lk.method)
                n_links += 1

        if parsed.raw_output:
            key = parser_output_key(build_id, parsed.raw_output_name)
            self.store.put(key, parsed.raw_output, "application/gzip")
            repo.insert_artifact(
                conn,
                build_id=build_id,
                kind="parser_json",
                object_key=key,
                content_type="application/gzip",
                byte_size=len(parsed.raw_output),
                sha256=_sha(parsed.raw_output),
            )

        stats = {
            "pages": len(pdf_doc),
            "elements": seq,
            "links": n_links,
            "crops": crops,
            "text_layer_fallbacks": fallbacks,
            "dropped_bboxes": dropped,
            "models_resolved": models_resolved,
            "parser_status": parsed.status,
            "parser_errors": parsed.errors[:50],
            "elements_on_unknown_pages": unknown_pages,
            "parse_seconds": round(parse_s, 2),
            "render_store_seconds": round(render_s, 2),
        }
        manifest = json.dumps(
            {
                "build_id": str(build_id),
                "pipeline_version": PIPELINE_VERSION,
                "parser": parsed.parser_version,
                "ocr_engine": parsed.ocr_engine,
                **stats,
            },
            indent=2,
        ).encode()
        mkey = manifest_key(build_id)
        self.store.put(mkey, manifest, "application/json")
        repo.insert_artifact(
            conn,
            build_id=build_id,
            kind="manifest",
            object_key=mkey,
            content_type="application/json",
            byte_size=len(manifest),
            sha256=_sha(manifest),
        )
        repo.finish_staging(conn, build_id, parsed.status, stats)
        return parsed, stats

    @staticmethod
    def _page_status(parsed, pp, els, text_chars, render_err) -> tuple[str, str | None]:
        if render_err:
            return "render_failed", render_err
        if parsed.failed:
            return "parser_failed", "parser failed on the document: " + "; ".join(parsed.errors)
        if pp is not None and pp.error:
            return "parser_failed", pp.error
        if not els and text_chars:
            return "parser_failed", (
                f"parser returned no elements but the text layer has {text_chars} chars"
            )
        if not els:
            return "empty", "no text layer and no parser elements (blank or unreadable page)"
        return "ok", None

    def _crop(self, conn, build_id, element_id, img, bbox) -> tuple[UUID | None, str]:
        if img is None:
            return None, "failed"
        if bbox is None:
            return None, "page_fallback"
        box = crop_box_px(
            bbox, self.settings.render_dpi, self.settings.crop_padding_pt, img.width, img.height
        )
        if box is None:
            return None, "page_fallback"
        key = crop_key(build_id, element_id)
        try:  # only image/storage errors; SQL errors must abort the page transaction
            crop = img.crop(box)
            data = png_bytes(crop)
            self.store.put(key, data, "image/png")
        except Exception:  # validation turns crop_status=failed into a build failure
            log.exception("crop failed for element %s", element_id)
            return None, "failed"
        art = repo.insert_artifact(
            conn,
            build_id=build_id,
            kind="crop",
            object_key=key,
            content_type="image/png",
            byte_size=len(data),
            sha256=_sha(data),
            width_px=crop.width,
            height_px=crop.height,
        )
        return art, "cropped"


def _scale(bbox: BBox | None, sx: float, sy: float) -> BBox | None:
    if bbox is None or (sx == 1.0 and sy == 1.0):
        return bbox
    return BBox(bbox.l * sx, bbox.t * sy, bbox.r * sx, bbox.b * sy)
