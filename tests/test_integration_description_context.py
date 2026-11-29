"""Stage 3, step 0 (decision B): the description cache is keyed on the prompt context.

A changed caption, heading or printed text is a cache miss for that figure only. When no
new call can be made, the previous description stays attached as `ok_stale_context`, and
every reader (figure cards, answer context, inspector) keeps showing it with a marker.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from figurefootnote import retrieval
from figurefootnote.api.app import create_app
from figurefootnote.enrich.classifier import FakeFigureClassifier
from figurefootnote.enrich.describer import CallBudget, FakeDescriber, OpenAIDescriber
from figurefootnote.enrich.enrich import backfill_context
from figurefootnote.index.service import BuildIndexer
from figurefootnote.ingest import repository as repo

pytestmark = [pytest.mark.integration, pytest.mark.models]


class RaisingTransport(httpx.BaseTransport):
    def handle_request(self, request):
        raise AssertionError(f"outbound call attempted: {request.url}")


def figure_caption(conn, build_id):
    """The picture element of a build and its linked caption element."""
    return conn.execute(
        "SELECT p.id AS picture, c.id AS caption, c.text FROM elements p"
        " JOIN element_links l ON l.from_element_id = p.id AND l.relation = 'caption'"
        " JOIN elements c ON c.id = l.to_element_id"
        " WHERE p.build_id = %s AND p.kind = 'picture'",
        (build_id,),
    ).fetchone()


def description(conn, element_id):
    return conn.execute(
        "SELECT ea.status, ea.detail, ea.result_id, r.output->>'description' AS text,"
        " r.context_sha256, r.context FROM element_annotations ea"
        " LEFT JOIN annotation_results r ON r.id = ea.result_id"
        " WHERE ea.element_id = %s AND ea.task = 'description'",
        (element_id,),
    ).fetchone()


def change_caption(conn, build_id, text):
    """Simulate a rebuild whose linker produced a different caption. Elements of a real
    build never change, so the figure starts without a description link, as in a fresh
    build; an existing `ok` link would (rightly) never be downgraded to stale."""
    fc = figure_caption(conn, build_id)
    conn.execute("UPDATE elements SET text = %s WHERE id = %s", (text, fc["caption"]))
    conn.execute(
        "DELETE FROM element_annotations WHERE element_id = %s AND task = 'description'",
        (fc["picture"],),
    )
    return fc


def test_ok_is_never_downgraded_to_stale_on_the_same_element(ingestor, conn, pdfs):
    r = ingestor.ingest(str(pdfs["report"]))
    fc = figure_caption(conn, r.build_id)
    conn.execute("UPDATE elements SET text = 'Figure 1: changed' WHERE id = %s", (fc["caption"],))
    stats = ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(0))
    assert stats["description"] == {"kept_ok (ok_stale_context)": 1}
    assert description(conn, fc["picture"])["status"] == "ok"


def test_results_store_their_context_and_a_same_context_rebuild_pays_nothing(
    ingestor, conn, pdfs, describer
):
    r = ingestor.ingest(str(pdfs["report"]))
    fc = figure_caption(conn, r.build_id)
    d = description(conn, fc["picture"])
    assert d["status"] == "ok" and len(d["context_sha256"]) == 64
    assert d["context"]["caption"] == " ".join(fc["text"].split())
    assert d["context"]["page_no"] == 2
    cls = conn.execute(
        "SELECT context_sha256, context FROM annotation_results WHERE task = 'classification'"
    ).fetchone()
    assert (cls["context_sha256"], cls["context"]) == ("", None)  # image-only

    second = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert describer.calls == 1
    assert second.summary["enrichment"]["context_changed"] == 0


def test_changed_caption_redescribes_that_figure_only(ingestor, conn, pdfs, describer):
    r = ingestor.ingest(str(pdfs["report"]))
    ingestor.ingest(str(pdfs["scan"]))
    calls = describer.calls
    change_caption(conn, r.build_id, "Figure 1: Quarterly revenue by region (corrected)")
    stats = ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(5))
    assert describer.calls == calls + 1
    assert stats["description"] == {"ok": 1} and stats["context_changed"] == 1
    assert stats["context_changes"][0]["outcome"] == "redescribed"
    assert "corrected" in stats["context_changes"][0]["change"]
    d = description(conn, figure_caption(conn, r.build_id)["picture"])
    assert d["status"] == "ok" and "corrected" in d["text"]
    assert d["context"]["caption"].endswith("(corrected)")

    # Unchanged figures elsewhere, and the re-described one, now all hit the cache.
    before = describer.calls
    for row in conn.execute("SELECT build_id FROM active_builds").fetchall():
        ingestor.indexer.enrich(conn, row["build_id"], budget=CallBudget(5))
    assert describer.calls == before


def test_changed_caption_without_budget_keeps_the_previous_description_as_stale(
    ingestor, conn, pdfs, describer, service_settings, store, bge
):
    r = ingestor.ingest(str(pdfs["report"]))
    fc = figure_caption(conn, r.build_id)
    old = description(conn, fc["picture"])
    change_caption(conn, r.build_id, "Figure 1: Something else entirely")

    stats = ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(0))
    assert stats["description"] == {"ok_stale_context": 1}
    assert (stats["context_changed"], stats["stale_fallback"]) == (1, 1)
    d = description(conn, fc["picture"])
    assert d["status"] == "ok_stale_context" and d["result_id"] == old["result_id"]
    assert d["detail"].startswith("skipped_budget")
    assert "caption: " in d["detail"] and "Something else" in d["detail"]

    # Local-only mode: the same fallback, with zero outbound calls.
    local = service_settings.model_copy(update={"local_only": True, "openai_api_key": "k"})
    hosted = OpenAIDescriber(
        "k", FakeDescriber.model, client=httpx.Client(transport=RaisingTransport())
    )
    hosted.provider, hosted.prompt_version = "fake", FakeDescriber.prompt_version
    hosted.model_revision = FakeDescriber.model_revision
    st = BuildIndexer(local, store, bge, FakeFigureClassifier(), hosted).enrich(
        conn, r.build_id, budget=CallBudget(5)
    )
    assert st["description"] == {"ok_stale_context": 1}

    # A stale description is never replaced by a skip or a failure ...
    other = FakeDescriber()
    other.model = "another-model"
    st = BuildIndexer(service_settings, store, bge, FakeFigureClassifier(), other).enrich(
        conn, r.build_id, budget=CallBudget(0)
    )
    assert st["description"] == {"kept_ok_stale_context (skipped_budget)": 1}
    assert description(conn, fc["picture"])["status"] == "ok_stale_context"

    # ... and a later run with budget replaces it with a fresh ok.
    st = ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(5), only_missing=True)
    assert st["description"] == {"ok": 1}
    d = description(conn, fc["picture"])
    assert d["status"] == "ok" and "Something else" in d["text"]


def test_stale_description_stays_visible_in_cards_answer_context_and_inspector(
    ingestor, conn, pdfs, service_settings, store, bge
):
    from figurefootnote.cli import _index_and_activate

    r = ingestor.ingest(str(pdfs["report"]))
    change_caption(conn, r.build_id, "Figure 1: Quarterly revenue (relinked)")
    ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(0))
    assert _index_and_activate(conn, ingestor.indexer, r.build_id)["ok"]

    card = conn.execute(
        "SELECT rep.text FROM representations rep JOIN active_indexes ai"
        " ON ai.index_version_id = rep.index_version_id WHERE rep.kind = 'visual'"
    ).fetchone()["text"]
    assert "Description (generated by fake-describer for an earlier caption or context)" in card

    res = retrieval.search(conn, bge, service_settings, "quarterly revenue chart",
                           documents=["report"], expand=True)  # fmt: skip
    fig = next(x for x in res["results"] if x["kind"] == "figure")
    assert "written for an earlier caption or context" in " ".join(fig["context"]["text"])

    with TestClient(create_app(service_settings, store, embedder=bge)) as client:
        page = client.get("/documents/report/pages/2").text
        assert "context changed" in page and "generated by <b>fake/fake-describer</b>" in page


def test_backfill_makes_the_next_rebuild_a_pure_cache_hit(ingestor, conn, pdfs, describer):
    first = ingestor.ingest(str(pdfs["report"]))
    second = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    # Simulate a pre-stage-3 result: no context, and its producing build garbage-collected.
    conn.execute(
        "UPDATE annotation_results SET context_sha256 = '', context = NULL"
        " WHERE task = 'description'"
    )
    conn.execute("UPDATE builds SET status = 'failed' WHERE id = %s", (first.build_id,))
    repo.delete_build_rows(conn, first.build_id)

    report = backfill_context(conn)
    assert report == {"results": 1, "backfilled": 1, "unlinked": [], "contexts_disagree": [],
                      "superseded": []}  # fmt: skip
    assert backfill_context(conn)["results"] == 0  # idempotent

    calls = describer.calls
    third = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    assert describer.calls == calls
    assert third.summary["enrichment"]["cache_hits"]["description"] == 1
    assert third.summary["enrichment"]["context_changed"] == 0
    assert second.build_status == "active"


def test_unlinked_result_is_reported_and_still_serves_as_a_fallback(ingestor, conn, pdfs):
    r = ingestor.ingest(str(pdfs["report"]))
    fc = figure_caption(conn, r.build_id)
    conn.execute(
        "UPDATE annotation_results SET context_sha256 = '', context = NULL"
        " WHERE task = 'description'"
    )
    conn.execute("DELETE FROM element_annotations WHERE task = 'description'")
    report = backfill_context(conn)
    assert report["backfilled"] == 0 and len(report["unlinked"]) == 1

    stats = ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(0))
    assert stats["description"] == {"ok_stale_context": 1}
    d = description(conn, fc["picture"])
    assert "context unknown" in d["detail"]


def test_classification_is_unaffected_and_gc_keeps_the_cache(ingestor, conn, pdfs):
    r = ingestor.ingest(str(pdfs["report"]))
    change_caption(conn, r.build_id, "Figure 1: changed")
    stats = ingestor.indexer.enrich(conn, r.build_id, budget=CallBudget(5))
    assert stats["cache_hits"].get("classification") == 1
    n = conn.execute("SELECT count(*) AS n FROM annotation_results").fetchone()["n"]
    assert n == 3  # 1 classification + 2 descriptions (two contexts)
    conn.execute("UPDATE builds SET status = 'failed' WHERE id = %s", (r.build_id,))
    conn.execute("DELETE FROM active_indexes")
    conn.execute("DELETE FROM active_builds")
    repo.delete_build_rows(conn, r.build_id)
    assert conn.execute("SELECT count(*) AS n FROM annotation_results").fetchone()["n"] == 3


# -- review fixes ---------------------------------------------------------------------------


class HostedFake(FakeDescriber):
    """A fake describer that is policy-wise a hosted OpenAI model."""

    provider, hosted = "openai", True


def test_local_only_blocks_a_hosted_describer_and_keeps_the_stale_description(
    ingestor, conn, pdfs, service_settings, store, bge
):
    from figurefootnote.ingest.pipeline import Ingestor

    keyed = service_settings.model_copy(update={"openai_api_key": "sk-test"})
    hosted = HostedFake()
    indexer = BuildIndexer(keyed, store, bge, FakeFigureClassifier(), hosted)
    r = Ingestor(keyed, store, ingestor.parser, indexer).ingest(str(pdfs["report"]))
    assert hosted.calls == 1
    fc = change_caption(conn, r.build_id, "Figure 1: relinked")
    local = keyed.model_copy(update={"local_only": True})
    st = BuildIndexer(local, store, bge, FakeFigureClassifier(), hosted).enrich(
        conn, r.build_id, budget=CallBudget(5)
    )
    assert st["description"] == {"ok_stale_context": 1} and hosted.calls == 1
    assert "skipped_policy: FF_LOCAL_ONLY=true" in description(conn, fc["picture"])["detail"]


def test_backfill_skips_results_whose_new_key_already_exists(ingestor, conn, pdfs, describer):
    ingestor.ingest(str(pdfs["report"]))
    # A pre-stage-3 result R, plus an enrich run that already stored R' for the same context.
    old = conn.execute("SELECT * FROM annotation_results WHERE task = 'description'").fetchone()
    conn.execute(  # the linked R becomes a pre-stage-3 result ...
        "UPDATE annotation_results SET context_sha256 = '', context = NULL WHERE id = %s",
        (old["id"],),
    )
    conn.execute(  # ... and an unlinked R' already holds the current context
        "INSERT INTO annotation_results (input_sha256, task, provider, model, model_revision,"
        " prompt_version, context_sha256, context, status, output)"
        " SELECT input_sha256, task, provider, model, model_revision, prompt_version,"
        "  %s, %s, status, output FROM annotation_results WHERE id = %s",
        (old["context_sha256"], Jsonb(old["context"]), old["id"]),
    )
    r = backfill_context(conn)
    assert r["superseded"] == [str(old["id"])] and r["backfilled"] == 0  # no UniqueViolation


def test_backfill_ignores_stale_links(ingestor, conn, pdfs):
    r = ingestor.ingest(str(pdfs["report"]))
    fc = figure_caption(conn, r.build_id)
    conn.execute("UPDATE annotation_results SET context_sha256 = '', context = NULL"
                 " WHERE task = 'description'")  # fmt: skip
    conn.execute(
        "UPDATE element_annotations SET status = 'ok_stale_context'"
        " WHERE element_id = %s AND task = 'description'",
        (fc["picture"],),
    )
    rep = backfill_context(conn)
    assert rep["backfilled"] == 0 and len(rep["unlinked"]) == 1
