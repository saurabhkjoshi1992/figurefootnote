"""End-to-end ingestion against Compose Postgres + SeaweedFS with real Docling."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from figurefootnote.ingest import repository as repo
from figurefootnote.storage import build_prefix

pytestmark = [pytest.mark.integration, pytest.mark.models]

COUNT_SQL = {
    "documents": "SELECT count(*) AS n FROM documents",
    "versions": "SELECT count(*) AS n FROM document_versions",
    "builds": "SELECT count(*) AS n FROM builds",
    "pages": "SELECT count(*) AS n FROM pages",
    "elements": "SELECT count(*) AS n FROM elements",
    "artifacts": "SELECT count(*) AS n FROM artifacts",
}


def counts(conn, store) -> dict[str, int]:
    out = {k: conn.execute(q).fetchone()["n"] for k, q in COUNT_SQL.items()}
    out["objects"] = len(store.list_keys(""))
    return out


def active_build(conn, key):
    row = conn.execute(
        "SELECT a.build_id FROM active_builds a JOIN documents d ON d.id = a.document_id"
        " WHERE d.key = %s",
        (key,),
    ).fetchone()
    return row["build_id"] if row else None


# -- evidence ------------------------------------------------------------------------------


def test_report_becomes_evidence_with_provenance(ingestor, conn, store, pdfs, expected):
    r = ingestor.ingest(str(pdfs["report"]))
    assert (r.outcome, r.build_status, r.document_key) == ("new_version", "active", "report")
    assert store.exists(f"sources/sha256/{r.sha256[:2]}/{r.sha256}.pdf")

    pages = conn.execute(
        "SELECT page_no, rotation, width_pt, height_pt, extraction_status, text_source,"
        " render_artifact_id FROM pages WHERE build_id = %s ORDER BY page_no",
        (r.build_id,),
    ).fetchall()
    assert [p["extraction_status"] for p in pages] == ["ok", "ok", "ok"]
    assert all(p["render_artifact_id"] for p in pages)
    assert pages[2]["rotation"] == 90 and pages[2]["width_pt"] > pages[2]["height_pt"]

    table = conn.execute(
        "SELECT e.*, p.page_no, a.object_key FROM elements e JOIN pages p ON p.id = e.page_id"
        " LEFT JOIN artifacts a ON a.id = e.crop_artifact_id"
        " WHERE e.build_id = %s AND e.kind = 'table'",
        (r.build_id,),
    ).fetchone()
    assert table["page_no"] == 1 and table["crop_status"] == "cropped"
    assert store.get(table["object_key"])[:8] == b"\x89PNG\r\n\x1a\n"
    headers = [c["text"] for c in table["payload"]["cells"] if c["column_header"]]
    assert sorted(headers) == sorted(expected.TABLE_HEADER)

    picture = conn.execute(
        "SELECT e.*, p.page_no FROM elements e JOIN pages p ON p.id = e.page_id"
        " WHERE e.build_id = %s AND e.kind = 'picture'",
        (r.build_id,),
    ).fetchone()
    assert picture["page_no"] == 2 and picture["crop_status"] == "cropped"

    linked = conn.execute(
        "SELECT f.kind, l.relation, t.text, l.method FROM element_links l"
        " JOIN elements f ON f.id = l.from_element_id JOIN elements t ON t.id = l.to_element_id"
        " WHERE l.build_id = %s",
        (r.build_id,),
    ).fetchall()
    got = {(x["kind"], x["relation"], x["text"]) for x in linked}
    assert ("table", "caption", expected.TABLE_CAPTION) in got
    assert ("table", "footnote", expected.TABLE_FOOTNOTE) in got
    assert ("picture", "caption", expected.FIGURE_CAPTION) in got

    build = conn.execute("SELECT * FROM builds WHERE id = %s", (r.build_id,)).fetchone()
    assert build["parser_version"].startswith("docling ")
    assert build["pipeline_options"]["parser"]["components"]["docling"]
    assert store.exists(f"{build_prefix(r.build_id)}parser/docling.json.gz")
    assert store.exists(f"{build_prefix(r.build_id)}manifest.json")


def test_scanned_page_uses_ocr_path(ingestor, conn, pdfs):
    r = ingestor.ingest(str(pdfs["scan"]))
    assert r.build_status == "active"
    page = conn.execute("SELECT * FROM pages WHERE build_id = %s", (r.build_id,)).fetchone()
    assert page["text_layer_chars"] == 0
    assert page["text_source"] == "ocr" and page["parser_ocr_cells"] > 0
    assert page["extraction_status"] == "ok"
    els = conn.execute(
        "SELECT text, extraction_method FROM elements WHERE build_id = %s", (r.build_id,)
    ).fetchall()
    text = " ".join(e["text"] for e in els).lower()
    assert "inspection notice" in text and "pass" in text
    assert {e["extraction_method"] for e in els} == {"docling.layout+ocr"}


# -- duplicates ----------------------------------------------------------------------------


def test_duplicate_imports_are_noops(ingestor, conn, store, pdfs, tmp_path):
    first = ingestor.ingest(str(pdfs["report"]))
    after_first = counts(conn, store)
    renamed = tmp_path / "Copy of quarterly report (2).pdf"
    shutil.copy(pdfs["report"], renamed)
    results = [ingestor.ingest(str(pdfs["report"])) for _ in range(3)]
    results.append(ingestor.ingest(str(renamed), document_key="some-other-key"))

    assert [x.outcome for x in results] == ["duplicate"] * 4
    assert {x.build_id for x in results} == {first.build_id}
    assert all(x.document_key == "report" for x in results)
    assert "already registered as 'report'" in results[-1].message
    assert counts(conn, store) == after_first
    outcomes = conn.execute(
        "SELECT outcome, count(*) AS n FROM ingest_requests GROUP BY outcome"
    ).fetchall()
    assert {o["outcome"]: o["n"] for o in outcomes} == {"new_version": 1, "duplicate": 4}


def test_explicit_rebuild_switches_atomically_and_rollback_works(ingestor, conn, pdfs):
    first = ingestor.ingest(str(pdfs["report"]))
    second = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert second.outcome == "rebuilt" and second.build_id != first.build_id
    assert active_build(conn, "report") == second.build_id
    status = conn.execute("SELECT status FROM builds WHERE id = %s", (first.build_id,)).fetchone()
    assert status["status"] == "superseded"
    repo.activate(conn, first.build_id)  # rollback
    assert active_build(conn, "report") == first.build_id


# -- failures ------------------------------------------------------------------------------


class ExplodingParser:
    def __init__(self, inner):
        self.inner, self.name, self.version = inner, inner.name, inner.version
        self.ocr_engine = inner.ocr_engine

    def options(self):
        return self.inner.options()

    def parse(self, path):
        raise RuntimeError("simulated parser crash")


def test_parser_crash_on_rebuild_keeps_previous_build(ingestor, conn, store, pdfs):
    from figurefootnote.ingest.pipeline import Ingestor
    from figurefootnote.parsing.model import ParsedDocument

    good = ingestor.ingest(str(pdfs["report"]))

    class TotalFailure(ExplodingParser):
        def parse(self, path):  # the adapter's contract: report failure, don't raise
            return ParsedDocument.total_failure(self.name, self.version, "boom", None)

    bad = Ingestor(
        ingestor.settings, store, TotalFailure(ingestor.parser), ingestor.indexer
    ).ingest(str(pdfs["report"]), rebuild=True)
    assert bad.outcome == "failed" and bad.build_status == "failed"
    assert "regression gate" in bad.message and bad.validation["gate"]["regressions"]
    assert active_build(conn, "report") == good.build_id
    # The failed build still preserved renders and the text layer for every page.
    pages = conn.execute(
        "SELECT extraction_status, render_artifact_id FROM pages WHERE build_id = %s",
        (bad.build_id,),
    ).fetchall()
    assert len(pages) == 3 and all(p["render_artifact_id"] for p in pages)
    assert {p["extraction_status"] for p in pages} == {"parser_failed"}
    fallbacks = conn.execute(
        "SELECT count(*) AS n FROM elements WHERE build_id = %s AND kind = 'page_text'",
        (bad.build_id,),
    ).fetchone()["n"]
    assert fallbacks == 3


def test_first_build_of_unparseable_document_is_still_inspectable(
    conn, store, pdfs, clean, service_settings, docling_parser, indexer
):
    from figurefootnote.ingest.pipeline import Ingestor
    from figurefootnote.parsing.model import ParsedDocument

    class TotalFailure(ExplodingParser):
        def parse(self, path):
            return ParsedDocument.total_failure(self.name, self.version, "boom", None)

    r = Ingestor(service_settings, store, TotalFailure(docling_parser), indexer).ingest(
        str(pdfs["report"])
    )
    assert r.build_status == "active"  # no previous build to protect
    assert r.validation["warnings"]


def test_exception_mid_build_marks_failed_and_keeps_previous(
    ingestor, conn, store, pdfs, monkeypatch
):
    good = ingestor.ingest(str(pdfs["report"]))
    calls = {"n": 0}
    real = repo.insert_element

    def flaky(c, row):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt  # e.g. Ctrl-C after some rows were written
        return real(c, row)

    monkeypatch.setattr(repo, "insert_element", flaky)
    with pytest.raises(KeyboardInterrupt):
        ingestor.ingest(str(pdfs["report"]), rebuild=True)
    monkeypatch.undo()
    failed = conn.execute(
        "SELECT id, status, error FROM builds WHERE id <> %s", (good.build_id,)
    ).fetchone()
    assert failed["status"] == "failed" and "KeyboardInterrupt" in failed["error"]
    assert active_build(conn, "report") == good.build_id


def test_storage_outage_during_rebuild_fails_validation(ingestor, conn, store, pdfs, monkeypatch):
    good = ingestor.ingest(str(pdfs["report"]))
    real_put = store.put

    def put(key, data, content_type):
        if "/pages/0002" in key:
            raise ConnectionError("simulated S3 outage")
        return real_put(key, data, content_type)

    monkeypatch.setattr(store, "put", put)
    bad = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert bad.outcome == "failed"
    assert any("page 2: render failed" in e for e in bad.validation["errors"])
    assert active_build(conn, "report") == good.build_id


# -- interrupted process -------------------------------------------------------------------


def test_killed_rebuild_leaves_previous_active_and_is_reaped(
    ingestor, conn, store, pdfs, service_settings
):
    good = ingestor.ingest(str(pdfs["report"]))
    before = counts(conn, store)
    env = {
        **os.environ,
        "FF_DATABASE_URL": service_settings.database_url,
        "FF_S3_BUCKET": service_settings.s3_bucket,
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "figurefootnote.cli", "ingest", str(pdfs["report"]), "--rebuild"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 180
        staging = None
        while time.monotonic() < deadline and proc.poll() is None:
            staging = conn.execute("SELECT id FROM builds WHERE status = 'staging'").fetchone()
            if staging:
                break
            time.sleep(0.1)
        assert staging, "child never reached staging"
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()

    killed = staging["id"]
    assert (
        conn.execute("SELECT status FROM builds WHERE id = %s", (killed,)).fetchone()["status"]
        == "staging"
    )
    assert active_build(conn, "report") == good.build_id

    assert repo.reap_abandoned(conn) == [killed]
    assert (
        conn.execute("SELECT status FROM builds WHERE id = %s", (killed,)).fetchone()["status"]
        == "abandoned"
    )
    store.delete_prefix(build_prefix(killed))
    repo.delete_build_rows(conn, killed)
    assert counts(conn, store) == before
    assert active_build(conn, "report") == good.build_id


def test_reaper_does_not_touch_a_live_build(conn, store, ingestor, pdfs):
    r = ingestor.ingest(str(pdfs["report"]))
    # Simulate a live owner: another session holds the build lock while status=staging.
    conn.execute("UPDATE builds SET status = 'staging' WHERE id = %s", (r.build_id,))
    from figurefootnote import db

    with db.connect(ingestor.settings.database_url) as owner:
        assert repo.try_advisory_lock(owner, repo.lock_key("build", r.build_id))
        assert repo.reap_abandoned(conn) == []
    conn.execute("UPDATE builds SET status = 'active' WHERE id = %s", (r.build_id,))
