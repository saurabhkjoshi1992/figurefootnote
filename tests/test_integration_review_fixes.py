"""Integration tests for fixes found in the stage-1 code review."""

from __future__ import annotations

import shutil

import pytest
from fastapi.testclient import TestClient

from figurefootnote.api.app import create_app
from figurefootnote.ingest import repository as repo
from figurefootnote.ingest.fetch import FetchError
from figurefootnote.ingest.pipeline import Ingestor
from figurefootnote.pdf import BBox

pytestmark = [pytest.mark.integration, pytest.mark.models]


def active_build(conn, key):
    row = conn.execute(
        "SELECT a.build_id FROM active_builds a JOIN documents d ON d.id = a.document_id"
        " WHERE d.key = %s",
        (key,),
    ).fetchone()
    return row["build_id"] if row else None


def outcomes(conn) -> list[str]:
    return [r["outcome"] for r in conn.execute("SELECT outcome FROM ingest_requests ORDER BY id")]


# -- document keys -------------------------------------------------------------------------


def test_colliding_default_keys_never_merge_documents(ingestor, conn, pdfs, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = tmp_path / "a" / "main.pdf"
    second = tmp_path / "b" / "main.pdf"
    shutil.copy(pdfs["report"], first)
    shutil.copy(pdfs["scan"], second)

    r1 = ingestor.ingest(str(first))
    r2 = ingestor.ingest(str(second))
    assert r1.document_key == "main"
    assert r2.document_key == f"main-{r2.sha256[:8]}"
    assert "belongs to another document" in r2.message
    assert r1.document_id != r2.document_id
    assert active_build(conn, "main") == r1.build_id  # untouched by the second PDF
    assert active_build(conn, r2.document_key) == r2.build_id


def test_explicit_key_adds_a_version_and_invalid_key_is_rejected(ingestor, conn, pdfs):
    v1 = ingestor.ingest(str(pdfs["report"]), document_key="quarterly")
    v2 = ingestor.ingest(str(pdfs["scan"]), document_key="quarterly")
    assert v1.document_id == v2.document_id and v2.outcome == "new_version"
    assert active_build(conn, "quarterly") == v2.build_id

    with pytest.raises(FetchError, match="invalid --document-key"):
        ingestor.ingest(str(pdfs["report"]), document_key="My Doc")
    assert outcomes(conn)[-1] == "rejected"


def test_non_pdf_input_is_recorded_as_rejected(ingestor, conn, tmp_path):
    bogus = tmp_path / "notes.pdf"
    bogus.write_text("not a pdf")
    with pytest.raises(FetchError):
        ingestor.ingest(str(bogus))
    row = conn.execute("SELECT * FROM ingest_requests ORDER BY id DESC LIMIT 1").fetchone()
    assert row["outcome"] == "rejected" and "not a PDF" in row["detail"]


# -- activation order ----------------------------------------------------------------------


def test_rebuilding_an_older_version_does_not_roll_the_document_back(ingestor, conn, pdfs):
    v1 = ingestor.ingest(str(pdfs["report"]), document_key="doc")
    v2 = ingestor.ingest(str(pdfs["scan"]), document_key="doc")
    old = ingestor.ingest(str(pdfs["report"]), rebuild=True)

    assert (old.outcome, old.build_status) == ("ready", "ready")
    assert "older version" in old.message
    assert active_build(conn, "doc") == v2.build_id
    # Reaper must leave a finished 'ready' build alone.
    assert repo.reap_abandoned(conn) == []
    # Explicit operator rollback still works.
    repo.activate(conn, old.build_id)
    assert active_build(conn, "doc") == old.build_id
    assert v1.build_id != old.build_id


# -- validation sees silent degradation ----------------------------------------------------


class OutOfPageParser:
    """Real parse, then every bbox shifted off the page (a broken coordinate convention)."""

    def __init__(self, inner):
        self.inner, self.name, self.version = inner, inner.name, inner.version
        self.ocr_engine = inner.ocr_engine

    def options(self):
        return self.inner.options()

    def parse(self, path):
        parsed = self.inner.parse(path)
        for el in parsed.elements:
            if el.bbox is not None:
                b = el.bbox
                el.bbox = BBox(b.l + 5000, b.t, b.r + 5000, b.b)
        return parsed


def test_dropped_bboxes_fail_validation_even_on_a_first_build(
    service_settings, store, docling_parser, indexer, conn, pdfs, clean
):
    bad = Ingestor(service_settings, store, OutOfPageParser(docling_parser), indexer)
    r = bad.ingest(str(pdfs["report"]))
    assert r.outcome == "failed"
    assert any("coordinate convention" in e for e in r.validation["errors"])
    assert r.summary["elements_by_kind"]  # rows were staged, just never activated
    assert active_build(conn, "report") is None


def test_crop_storage_failure_fails_the_rebuild(ingestor, conn, store, pdfs, monkeypatch):
    good = ingestor.ingest(str(pdfs["report"]))
    real_put = store.put

    def put(key, data, content_type):
        if "/crops/" in key:
            raise ConnectionError("simulated S3 outage on crops")
        return real_put(key, data, content_type)

    monkeypatch.setattr(store, "put", put)
    bad = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert bad.outcome == "failed"
    assert any("crop(s) failed" in e for e in bad.validation["errors"])
    statuses = conn.execute(
        "SELECT DISTINCT crop_status FROM elements WHERE build_id = %s"
        " AND kind IN ('table', 'picture')",
        (bad.build_id,),
    ).fetchall()
    assert {s["crop_status"] for s in statuses} == {"failed"}
    assert active_build(conn, "report") == good.build_id


# -- stale pipeline ------------------------------------------------------------------------


def test_changed_pipeline_is_stale_not_duplicate(ingestor, conn, store, pdfs, docling_parser):
    first = ingestor.ingest(str(pdfs["report"]))
    before = conn.execute("SELECT count(*) AS n FROM builds").fetchone()["n"]
    changed = Ingestor(
        ingestor.settings.model_copy(update={"bbox_tolerance_pt": 5.0}),
        store,
        docling_parser,
        ingestor.indexer,
    )
    r = changed.ingest(str(pdfs["report"]))
    assert r.outcome == "stale_pipeline" and r.build_id == first.build_id
    assert "--rebuild" in r.message
    assert conn.execute("SELECT count(*) AS n FROM builds").fetchone()["n"] == before
    assert ingestor.ingest(str(pdfs["report"])).outcome == "duplicate"  # same pipeline


# -- reaper, indexes -----------------------------------------------------------------------


def test_reaper_reports_only_builds_it_changed(ingestor, conn, pdfs, monkeypatch):
    r = ingestor.ingest(str(pdfs["report"]))
    conn.execute("UPDATE builds SET status = 'staging' WHERE id = %s", (r.build_id,))
    real_lock = repo.try_advisory_lock

    def lock_after_owner_finished(c, key):
        # The owner finishes between the reaper's SELECT and its lock attempt.
        conn.execute("UPDATE builds SET status = 'active' WHERE id = %s", (r.build_id,))
        return real_lock(c, key)

    monkeypatch.setattr(repo, "try_advisory_lock", lock_after_owner_finished)
    assert repo.reap_abandoned(conn) == []
    status = conn.execute("SELECT status FROM builds WHERE id = %s", (r.build_id,)).fetchone()
    assert status["status"] == "active"


def test_review_indexes_exist(conn, clean):
    names = {r["indexname"] for r in conn.execute("SELECT indexname FROM pg_indexes")}
    assert {
        "element_links_build_id_idx",
        "element_links_to_element_id_idx",
        "elements_crop_artifact_id_idx",
        "pages_render_artifact_id_idx",
    } <= names


# -- artifact proxy ------------------------------------------------------------------------


def test_missing_artifact_object_is_404_not_a_broken_200(ingestor, store, service_settings, pdfs):
    ingestor.ingest(str(pdfs["report"]))
    with TestClient(create_app(service_settings, store)) as client:
        page = client.get("/api/documents/report/pages/1").json()
        art = page["page"]["render_artifact_id"]
        assert client.get(f"/artifacts/{art}").status_code == 200
        key = page["page"]["render_artifact_id"]
        with client.app.state.pool.connection() as c:
            obj = c.execute("SELECT object_key FROM artifacts WHERE id = %s", (key,)).fetchone()
        store.client.delete_object(Bucket=store.bucket, Key=obj["object_key"])
        r = client.get(f"/artifacts/{art}")
        assert r.status_code == 404 and "immutable" not in r.headers.get("cache-control", "")
