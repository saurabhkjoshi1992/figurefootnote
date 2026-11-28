"""Stage 2 end to end: enrich → index → activate, reindex, rollback, GC, cache, policy,
search over the fixtures, HNSW vs exact, the eval CLI and the search API.

Uses the real pinned BGE model, a fake figure classifier and a fake describer, so no
test needs network access or provider keys.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from figurefootnote import evaluation, retrieval
from figurefootnote.api.app import create_app
from figurefootnote.enrich.classifier import FakeFigureClassifier
from figurefootnote.enrich.describer import FakeDescriber, OpenAIDescriber
from figurefootnote.index.service import BuildIndexer
from figurefootnote.ingest import repository as repo
from figurefootnote.ingest.pipeline import Ingestor

pytestmark = [pytest.mark.integration, pytest.mark.models]


def pointers(conn, key):
    return conn.execute(
        "SELECT ab.build_id, ai.index_version_id, iv.build_id AS index_build, iv.status"
        " FROM documents d JOIN active_builds ab ON ab.document_id = d.id"
        " LEFT JOIN active_indexes ai ON ai.document_id = d.id"
        " LEFT JOIN index_versions iv ON iv.id = ai.index_version_id WHERE d.key = %s",
        (key,),
    ).fetchone()


def count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()["n"]


# -- activation -----------------------------------------------------------------------------


def test_ingest_enriches_indexes_and_activates_both_pointers(ingestor, conn, pdfs, describer):
    r = ingestor.ingest(str(pdfs["report"]))
    assert r.build_status == "active"
    p = pointers(conn, "report")
    assert p["build_id"] == r.build_id and p["index_build"] == r.build_id
    assert p["status"] == "active"
    assert r.summary["index"]["by_kind"].keys() >= {"prose_chunk", "table_rows", "page_text"}
    assert r.summary["enrichment"]["description"] == {"ok": 1}
    assert describer.calls == 1

    # Every page and every table/picture is covered; one embedding per representation.
    iv = p["index_version_id"]
    reps = count(conn, "SELECT count(*) AS n FROM representations WHERE index_version_id = %s", iv)
    embs = count(conn, "SELECT count(*) AS n FROM embeddings_768 WHERE index_version_id = %s", iv)
    assert reps == embs > 0
    visual = conn.execute(
        "SELECT text, derived_from_model FROM representations"
        " WHERE index_version_id = %s AND kind = 'visual'",
        (iv,),
    ).fetchone()
    assert visual["derived_from_model"] == "fake-describer, fake-classifier"
    assert "Figure: Figure 1: Quarterly revenue by region" in visual["text"]


def test_failed_index_validation_keeps_previous_build_and_index(ingestor, conn, pdfs, indexer):
    first = ingestor.ingest(str(pdfs["report"]))
    before = pointers(conn, "report")

    class BrokenEmbedder:  # vectors far from unit norm fail validation
        def __init__(self, inner):
            self.inner = inner
            self.model, self.revision, self.dim = inner.model, inner.revision, inner.dim
            self.query_instruction = inner.query_instruction

        @property
        def tokenizer(self):
            return self.inner.tokenizer

        def embed_passages(self, texts):
            return self.inner.embed_passages(texts) * 3.0

        def embed_query(self, text):
            return self.inner.embed_query(text)

    broken = BuildIndexer(
        indexer.settings, indexer.store, BrokenEmbedder(indexer.embedder), None, None
    )
    r = Ingestor(ingestor.settings, ingestor.store, ingestor.parser, broken).ingest(
        str(pdfs["report"]), rebuild=True
    )
    assert r.build_status == "failed" and "index validation failed" in r.message
    assert pointers(conn, "report") == before
    assert first.build_id == before["build_id"]
    st = conn.execute(
        "SELECT status FROM index_versions WHERE build_id = %s", (r.build_id,)
    ).fetchone()
    assert st["status"] == "failed"


def test_reindex_swaps_only_the_index(ingestor, conn, pdfs, indexer):
    from figurefootnote.cli import _index_and_activate

    ingestor.ingest(str(pdfs["report"]))
    before = pointers(conn, "report")
    out = _index_and_activate(conn, indexer, before["build_id"])
    after = pointers(conn, "report")
    assert out["activation"]["activated"]
    assert after["build_id"] == before["build_id"]
    assert after["index_version_id"] != before["index_version_id"]
    old = conn.execute(
        "SELECT status FROM index_versions WHERE id = %s", (before["index_version_id"],)
    ).fetchone()
    assert old["status"] == "superseded"


def test_rollback_needs_an_index_and_swaps_both_pointers(ingestor, conn, pdfs):
    first = ingestor.ingest(str(pdfs["report"]))
    second = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert pointers(conn, "report")["build_id"] == second.build_id

    repo.activate(conn, first.build_id)  # its index is 'superseded', so it comes back too
    p = pointers(conn, "report")
    assert p["build_id"] == first.build_id and p["index_build"] == first.build_id

    conn.execute("DELETE FROM active_indexes")  # simulate an index-less build
    with conn.transaction():
        for iv in conn.execute(
            "SELECT id FROM index_versions WHERE build_id = %s", (second.build_id,)
        ).fetchall():
            repo.delete_index_rows(conn, iv["id"])
    with pytest.raises(ValueError, match="reindex --build"):
        repo.activate(conn, second.build_id)
    assert pointers(conn, "report")["build_id"] == first.build_id


def test_gc_removes_index_rows_but_keeps_the_annotation_cache(ingestor, conn, pdfs, store):
    ingestor.ingest(str(pdfs["report"]))
    second = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    cache_before = count(conn, "SELECT count(*) AS n FROM annotation_results")
    conn.execute("UPDATE builds SET status = 'failed' WHERE id = %s", (second.build_id,))
    conn.execute("DELETE FROM active_indexes")
    conn.execute("DELETE FROM active_builds")
    repo.delete_build_rows(conn, second.build_id)
    for table in ("index_versions", "element_annotations"):
        n = count(conn, f"SELECT count(*) AS n FROM {table} WHERE build_id = %s", second.build_id)
        assert n == 0, table
    assert count(conn, "SELECT count(*) AS n FROM annotation_results") == cache_before > 0


def test_reaper_abandons_a_dead_staging_index(conn, ingestor, pdfs):
    r = ingestor.ingest(str(pdfs["report"]))
    conn.execute(
        "INSERT INTO index_versions (id, build_id, status, chunker_version, embedding_model,"
        " embedding_revision, dim, query_instruction, fts_config)"
        " VALUES (gen_random_uuid(), %s, 'staging', 'x', 'm', 'r', 768, '', 'english')",
        (r.build_id,),
    )
    reaped = repo.reap_abandoned(conn)
    assert len(reaped) == 1
    assert repo.gc_index_versions(conn) == reaped


# -- enrichment policy and cache ------------------------------------------------------------


class RaisingTransport(httpx.BaseTransport):
    def handle_request(self, request):
        raise AssertionError(f"outbound call attempted: {request.url}")


def test_local_only_makes_no_outbound_call(ingestor, conn, pdfs, service_settings, store, bge):
    settings = service_settings.model_copy(
        update={"local_only": True, "openai_api_key": "sk-test-SECRET"}
    )
    hosted = OpenAIDescriber(
        "sk-test-SECRET", "m", client=httpx.Client(transport=RaisingTransport())
    )
    indexer = BuildIndexer(settings, store, bge, FakeFigureClassifier(), hosted)
    r = Ingestor(settings, store, ingestor.parser, indexer).ingest(str(pdfs["report"]))
    assert r.summary["enrichment"]["description"] == {"skipped_policy": 1}
    assert r.summary["enrichment"]["classification"] == {"ok": 1}
    row = conn.execute(
        "SELECT status, detail FROM element_annotations WHERE task = 'description'"
    ).fetchone()
    assert (row["status"], row["detail"]) == ("skipped_policy", "FF_LOCAL_ONLY=true")


def test_rebuild_hits_the_cache_and_pays_nothing(ingestor, conn, pdfs, describer):
    ingestor.ingest(str(pdfs["report"]))
    assert describer.calls == 1
    r = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert describer.calls == 1  # zero new describer calls
    assert r.summary["enrichment"]["cache_hits"] == {"classification": 1, "description": 1}
    assert count(conn, "SELECT count(*) AS n FROM annotation_results") == 2


def test_budget_exhaustion_skips_but_build_completes(conn, pdfs, service_settings, store, bge,
                                                     ingestor):  # fmt: skip
    settings = service_settings.model_copy(update={"vlm_max_calls_per_run": 0})
    indexer = BuildIndexer(settings, store, bge, FakeFigureClassifier(), FakeDescriber())
    r = Ingestor(settings, store, ingestor.parser, indexer).ingest(str(pdfs["report"]))
    assert r.build_status == "active"
    assert r.summary["enrichment"]["description"] == {"skipped_budget": 1}


def test_invented_printed_value_is_stored_as_estimated(conn, pdfs, service_settings, store, bge,
                                                        ingestor):  # fmt: skip
    indexer = BuildIndexer(
        service_settings, store, bge, FakeFigureClassifier(), FakeDescriber(invent_printed=999)
    )
    Ingestor(service_settings, store, ingestor.parser, indexer).ingest(str(pdfs["report"]))
    out = conn.execute(
        "SELECT output FROM annotation_results WHERE task = 'description'"
    ).fetchone()["output"]
    pts = {p["x"]: p for p in out["chart"]["series"][0]["points"]}
    assert pts["invented"]["value_status"] == "estimated"
    assert pts["invented"]["downgraded_from"] == "printed"
    assert out["provenance"]["printed_verified"] == out["provenance"]["printed_claimed"] - 1


# -- retrieval ------------------------------------------------------------------------------


@pytest.fixture
def library(ingestor, pdfs):
    ingestor.ingest(str(pdfs["report"]))
    ingestor.ingest(str(pdfs["scan"]))
    return ingestor


def test_units_question_finds_the_table_and_chart_question_the_figure(
    library, conn, bge, service_settings
):
    s = retrieval.search(conn, bge, service_settings, "What was the margin in percent for East?")
    top = s["results"][0]
    assert top["kind"] == "table" and top["document_key"] == "report" and top["page_no"] == 1
    assert top["matched_rows"] and top["crop_url"]
    assert {"lexical_rank", "dense_rank"} <= set(top["scores"])

    s = retrieval.search(conn, bge, service_settings, "quarterly revenue chart North South")
    kinds = [(r["kind"], r["page_no"]) for r in s["results"][:3]]
    assert ("figure", 2) in kinds
    fig = next(r for r in s["results"] if r["kind"] == "figure")
    assert fig["derived_from_model"] == ["fake-describer, fake-classifier"]
    assert fig["context"]["images"] == [{"url": fig["crop_url"], "required": True}]

    scan = retrieval.search(
        conn, bge, service_settings, "pressure valve inspection result", documents=["scan"]
    )
    assert scan["results"] and all(r["document_key"] == "scan" for r in scan["results"])
    assert scan["scope"][0]["document_key"] == "scan"


def test_no_visual_excludes_figure_cards(library, conn, bge, service_settings):
    s = retrieval.search(
        conn, bge, service_settings, "quarterly revenue chart", exclude_kinds=["visual"]
    )
    assert all(r["kind"] != "figure" for r in s["results"])


def test_hnsw_and_exact_agree_on_small_fixtures_with_superseded_rows(
    library, conn, bge, service_settings, indexer, pdfs
):
    from figurefootnote.cli import _index_and_activate

    b = pointers(conn, "report")["build_id"]
    _index_and_activate(conn, indexer, b)  # leaves a superseded index sharing the table
    _index_and_activate(conn, indexer, b)
    scope = retrieval.resolve_scope(conn, None)
    ivs = [s["index_version_id"] for s in scope]
    q = bge.embed_query("revenue by region")
    hnsw = retrieval.dense(conn, q, ivs, 10, 100, [], exact=False)
    exact = retrieval.dense(conn, q, ivs, 10, 100, [], exact=True)
    assert len(hnsw) == 10 and hnsw == exact


def test_eval_cli_runs_end_to_end(library, conn, bge, service_settings, tmp_path):
    ds = tmp_path / "tiny.jsonl"
    rows = [
        {"id": "t1", "question": "Headcount in the West region",
         "gold": [{"document": "report", "page": 1, "bbox": [59.7, 179.8, 470.0, 281.7],
                   "kind": "table"}]},
        {"id": "t2", "question": "When is the next valve inspection due?",
         "gold": [{"document": "scan", "page": 1, "kind": "scan"}]},
    ]  # fmt: skip
    ds.write_text("\n".join(json.dumps(r) for r in rows))
    out = evaluation.run(
        conn, bge, service_settings, ds, modes=["lexical", "dense", "hybrid"],
        no_visual=False, out_root=tmp_path / "runs",
    )  # fmt: skip
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["questions"] == 2 and len(metrics["dataset_sha256"]) == 64
    assert metrics["modes"]["hybrid"]["overall"]["page_recall@5"] == 1.0
    assert set(metrics["index_versions"]) == {"report", "scan"}
    assert "pipeline_fingerprint" in metrics["index_versions"]["report"]
    assert len((out / "per_question.jsonl").read_text().splitlines()) == 6
    assert "## Overall" in (out / "report.md").read_text()


def test_search_api_and_inspector_panels(library, service_settings, store, bge):
    app = create_app(service_settings, store, embedder=bge)
    with TestClient(app) as client:
        r = client.get("/api/search", params={"q": "Headcount West", "document": "report"})
        assert r.status_code == 200
        body = r.json()
        assert body["results"][0]["kind"] == "table"
        assert body["scope"][0]["index_version_id"]
        assert client.get("/api/search", params={"q": " "}).status_code == 400
        assert client.get("/api/search", params={"q": "x", "mode": "bad"}).status_code == 400

        html = client.get("/search", params={"q": "quarterly revenue"}).text
        assert "derived: fake-describer, fake-classifier" in html

        page = client.get("/documents/report/pages/2").text
        assert "generated by <b>fake/fake-describer</b>" in page
        assert "vs-printed" in page and "Representations (" in page

        api_page = client.get("/api/documents/report/pages/2").json()
        fig = next(e for e in api_page["elements"] if e["kind"] == "picture")
        el = client.get(f"/api/elements/{fig['id']}").json()
        tasks = {d["task"]: d for d in el["derived"]}
        assert tasks["description"]["model"] == "fake-describer"
        assert any(rep["kind"] == "visual" for rep in el["representations"])


def test_rerun_never_downgrades_ok_and_cache_is_served_in_local_only(
    ingestor, conn, pdfs, service_settings, store, bge
):
    r = ingestor.ingest(str(pdfs["report"]))  # description ok via the fake describer
    starved = service_settings.model_copy(update={"vlm_max_calls_per_run": 0})
    indexer = BuildIndexer(starved, store, bge, FakeFigureClassifier(), FakeDescriber(fail=True))
    from figurefootnote.enrich.describer import CallBudget

    stats = indexer.enrich(conn, r.build_id, budget=CallBudget(0))  # same model identity
    assert stats["description"] == {"ok": 1}  # same fake model identity: served from cache

    other = FakeDescriber()
    other.model = "another-model"
    indexer = BuildIndexer(starved, store, bge, FakeFigureClassifier(), other)
    stats = indexer.enrich(conn, r.build_id, budget=CallBudget(0))
    assert stats["description"] == {"kept_ok (skipped_budget)": 1}
    st = conn.execute(
        "SELECT status FROM element_annotations WHERE task = 'description' AND build_id = %s",
        (r.build_id,),
    ).fetchone()
    assert st["status"] == "ok"

    local = service_settings.model_copy(update={"local_only": True})
    hosted = OpenAIDescriber(
        "k", "fake-describer", client=httpx.Client(transport=RaisingTransport())
    )
    hosted.provider, hosted.prompt_version = "fake", FakeDescriber.prompt_version
    hosted.model_revision = FakeDescriber.model_revision
    indexer = BuildIndexer(local, store, bge, FakeFigureClassifier(), hosted)
    stats = indexer.enrich(conn, r.build_id, budget=CallBudget(5))
    assert stats["description"] == {"ok": 1} and stats["cache_hits"]["description"] == 1


def test_nul_in_a_failure_detail_does_not_fail_the_build(conn, pdfs, service_settings, store, bge,
                                                         ingestor):  # fmt: skip
    from figurefootnote.enrich.describer import DescriberError

    class Refuses(FakeDescriber):
        def describe(self, png, context, budget):
            budget.try_acquire()
            raise DescriberError("invalid_output", "refusal: no\x00pe", attempts=1)

    indexer = BuildIndexer(service_settings, store, bge, FakeFigureClassifier(), Refuses())
    r = Ingestor(service_settings, store, ingestor.parser, indexer).ingest(str(pdfs["report"]))
    assert r.build_status == "active"
    assert r.summary["enrichment"]["description"] == {"failed": 1}
    detail = conn.execute(
        "SELECT detail FROM element_annotations WHERE task = 'description'"
    ).fetchone()["detail"]
    assert detail == "refusal: nope"
