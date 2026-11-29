"""Stage 3: collections as a scope, answer storage, and (later steps) cited answers end to
end with the fake provider. No network access or provider keys are needed."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from figurefootnote import collections_repo as coll
from figurefootnote import retrieval
from figurefootnote.answer import repository as answers
from figurefootnote.api.app import create_app
from figurefootnote.ingest import repository as repo

pytestmark = [pytest.mark.integration, pytest.mark.models]


@pytest.fixture
def library(ingestor, pdfs):
    ingestor.ingest(str(pdfs["report"]))
    ingestor.ingest(str(pdfs["scan"]))
    return ingestor


# -- collections ----------------------------------------------------------------------------


def test_collections_create_add_remove_list(library, conn):
    assert coll.create(conn, "demo", "Demo set") is True
    assert coll.create(conn, "demo") is False
    assert coll.add(conn, "demo", ["report", "scan"]) == 2
    assert coll.add(conn, "demo", ["report"]) == 0  # idempotent
    assert coll.remove(conn, "demo", ["scan"]) == 1
    [row] = coll.list_all(conn)
    assert (row["key"], row["title"], row["documents"]) == ("demo", "Demo set", ["report"])
    with pytest.raises(coll.UnknownScope, match="unknown collection: nope"):
        coll.add(conn, "nope", ["report"])
    with pytest.raises(coll.UnknownScope, match="unknown document"):
        coll.add(conn, "demo", ["missing-doc"])
    with pytest.raises(ValueError, match="invalid collection key"):
        coll.create(conn, "Bad Key")


def test_collection_scope_restricts_search_and_empty_is_not_the_library(
    library, conn, bge, service_settings
):
    coll.create(conn, "only-report")
    coll.add(conn, "only-report", ["report"])
    res = retrieval.search(conn, bge, service_settings, "revenue", collection="only-report")
    assert res["results"] and {r["document_key"] for r in res["results"]} == {"report"}
    assert [s["document_key"] for s in res["scope"]] == ["report"]
    assert res["collection"] == "only-report"

    union = retrieval.resolve_scope(conn, ["scan"], "only-report")
    assert [s["key"] for s in union] == ["report", "scan"]

    coll.create(conn, "empty")
    res = retrieval.search(conn, bge, service_settings, "revenue", collection="empty")
    assert res["results"] == [] and res["scope"] == []
    assert "collection 'empty' has no documents" in res["warnings"]

    with pytest.raises(coll.UnknownScope):
        retrieval.search(conn, bge, service_settings, "revenue", collection="nope")


def test_search_api_accepts_a_collection(library, conn, service_settings, store, bge):
    coll.create(conn, "demo")
    coll.add(conn, "demo", ["scan"])
    with TestClient(create_app(service_settings, store, embedder=bge)) as client:
        r = client.get("/api/search", params={"q": "inspection", "collection": "demo"})
        assert r.status_code == 200
        assert {x["document_key"] for x in r.json()["results"]} <= {"scan"}
        r = client.get("/api/search", params={"q": "inspection", "collection": "nope"})
        assert r.status_code == 404 and "unknown collection" in r.json()["detail"]


# -- answer storage -------------------------------------------------------------------------


def _record(conn, source="eval", status="answered", question="What is East headcount?"):
    doc = conn.execute(
        "SELECT d.id, ab.build_id FROM documents d JOIN active_builds ab"
        " ON ab.document_id = d.id WHERE d.key = 'report'"
    ).fetchone()
    table = conn.execute(
        "SELECT id, page_id FROM elements WHERE build_id = %s AND kind = 'table'",
        (doc["build_id"],),
    ).fetchone()
    evidence = [{"id": "E1", "kind": "table", "element_ids": [str(table["id"])]}]
    settings = {"top_k": 8, "images": True}
    rec = {
        "question": question,
        "question_norm_sha256": answers.question_sha256(question),
        "scope": {"documents": ["report"], "collection": None},
        "mode": "hybrid",
        "source": source,
        "pinned": {"report": {"build_id": str(doc["build_id"])}},
        "evidence": evidence,
        "evidence_sha256": answers.json_sha256(evidence),
        "provider": "fake",
        "model": "fake-answerer",
        "prompt_version": "answer-v1",
        "answer_settings": settings,
        "answer_settings_sha256": answers.json_sha256(settings),
        "status": status,
        "answer_text": "East has 41 people [E1].\x00",
        "attempts": 1,
    }
    cit = {
        "claim_ord": 0,
        "marker": "E1",
        "evidence_ord": 0,
        "element_id": table["id"],
        "document_id": doc["id"],
        "build_id": doc["build_id"],
        "page_no": 1,
        "bbox": [10.0, 20.0, 300.0, 200.0],
        "kind": "table",
        "derived": False,
        "quote": "East 41",
        "quote_verified": True,
        "numbers_supported": True,
    }
    return rec, cit, doc


def test_answer_is_stored_with_citations_and_read_back(library, conn):
    rec, cit, _ = _record(conn, source="cli")
    aid = answers.insert(conn, rec, [cit])
    got = answers.get(conn, aid)
    assert got["status"] == "answered" and got["answer_text"] == "East has 41 people [E1]."
    assert got["cached"] is False  # CLI answers are never cache entries
    [c] = got["citations"]
    assert (c["marker"], c["document_key"], c["bbox"], c["quote_verified"]) == (
        "E1",
        "report",
        [10.0, 20.0, 300.0, 200.0],
        True,
    )
    assert answers.get(conn, "00000000-0000-0000-0000-000000000000") is None


def test_eval_cache_serves_completed_answers_only(library, conn):
    rec, cit, _ = _record(conn, source="eval")
    first = answers.insert(conn, rec, [cit])
    key = {k: rec[k] for k in answers.CACHE_KEY}
    assert answers.find_cached(conn, key)["id"] == first
    assert answers.insert(conn, rec, [cit]) == first  # not stored twice

    other = dict(rec, answer_settings_sha256=answers.json_sha256({"images": False}))
    assert answers.find_cached(conn, {k: other[k] for k in answers.CACHE_KEY}) is None

    err, _, _ = _record(conn, source="eval", status="provider_error", question="Other?")
    a, b = answers.insert(conn, err, []), answers.insert(conn, err, [])
    assert a != b  # errors are never cached, so they are retried
    assert answers.find_cached(conn, {k: err[k] for k in answers.CACHE_KEY}) is None
    assert answers.question_sha256("  What is EAST headcount? ") == rec["question_norm_sha256"]


def test_gc_of_a_build_keeps_the_answer_and_nulls_the_element(library, conn, pdfs):
    rec, cit, doc = _record(conn, source="api")
    aid = answers.insert(conn, rec, [cit])
    library.ingest(str(pdfs["report"]), rebuild=True)  # the old build is now superseded
    conn.execute("UPDATE builds SET status = 'failed' WHERE id = %s", (doc["build_id"],))
    repo.delete_build_rows(conn, doc["build_id"])
    got = answers.get(conn, aid)
    assert got is not None and got["citations"][0]["element_id"] is None
    assert got["citations"][0]["build_id"] == doc["build_id"]


# -- ask end to end (fake provider) ---------------------------------------------------------

from figurefootnote.answer.providers import FakeAnswerProvider, OpenAIAnswerProvider  # noqa: E402
from figurefootnote.answer.service import ask  # noqa: E402
from figurefootnote.providers.base import CallBudget  # noqa: E402


def _ask(conn, store, bge, settings, provider, q, **kw):
    return ask(conn, store, bge, settings, provider, q, **kw)


def test_ask_cites_the_table_for_headcount_and_the_figure_for_q4_revenue(
    library, conn, store, bge, service_settings
):
    fake = FakeAnswerProvider()
    a = _ask(conn, store, bge, service_settings, fake,
             "What is the headcount in the East region?", documents=["report"])  # fmt: skip
    assert a["status"] == "answered", a["validation"]
    assert a["evidence"][0]["kind"] == "table" and a["citations"][0]["kind"] == "table"
    assert "East" in a["evidence"][0]["text"] and "1,110" in a["evidence"][0]["text"]
    assert a["citations"][0]["quote_verified"] is True
    assert a["pinned"]["report"]["build_id"] == a["evidence"][0]["build_id"]
    assert a["evidence_sha256"] and a["source"] == "cli" and a["attempts"] == 1

    figure_fake = FakeAnswerProvider(prefer_kind="figure")
    a = _ask(conn, store, bge, service_settings, figure_fake,
             "Quarterly revenue chart for North in Q4", documents=["report"])  # fmt: skip
    assert a["status"] == "answered", a["validation"]
    fig = next(e for e in a["evidence"] if e["kind"] == "figure")
    assert a["citations"][0]["kind"] == "figure" and a["citations"][0]["marker"] == fig["id"]
    assert fig["image_artifact_id"] and fig["image_kind"] == "crop" and fig["image_priority"] == 0
    assert fig["derived"].startswith("Description generated by fake-describer (not evidence)")
    assert "Description generated" not in fig["text"]  # derived text never in evidence text
    req, _ = figure_fake.requests[-1]
    sent = next(e for e in req.evidence if e.kind == "figure")
    assert sent.image[:8] == b"\x89PNG\r\n\x1a\n"


def test_stored_answer_matches_the_response(library, conn, store, bge, service_settings):
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider(),
             "East headcount", documents=["report"])  # fmt: skip
    stored = answers.get(conn, a["id"])
    assert stored["answer_text"] == a["answer_text"]
    assert [c["marker"] for c in stored["citations"]] == [c["marker"] for c in a["citations"]]
    assert stored["citations"][0]["element_id"] is not None
    assert stored["evidence"] == a["evidence"]


def test_repair_then_answered_and_failed_twice_is_citation_failed(
    library, conn, store, bge, service_settings
):
    once = FakeAnswerProvider("invalid_once")
    a = _ask(conn, store, bge, service_settings, once, "East headcount", documents=["report"])
    assert a["status"] == "answered" and once.calls == 2
    assert a["validation"]["repaired"] is True
    assert "E99" in once.requests[1][1].errors[0]

    bad = FakeAnswerProvider("invalid_citation")
    a = _ask(conn, store, bge, service_settings, bad, "East headcount", documents=["report"])
    assert a["status"] == "citation_failed" and bad.calls == 2
    assert a["answer_text"].endswith("[E99]") and a["citations"] == []
    assert any("E99" in e for e in a["validation"]["hard_errors"])


def test_local_only_is_policy_blocked_with_no_outbound_call(
    library, conn, store, bge, service_settings
):
    import httpx

    class Raising(httpx.BaseTransport):
        def handle_request(self, request):
            raise AssertionError(f"outbound call attempted: {request.url}")

    local = service_settings.model_copy(update={"local_only": True, "openai_api_key": "sk-x"})
    hosted = OpenAIAnswerProvider("", "gpt-test", client=httpx.Client(transport=Raising()))
    a = _ask(conn, store, bge, local, hosted, "East headcount", documents=["report"])
    assert (a["status"], a["error"], a["attempts"]) == ("policy_blocked", "FF_LOCAL_ONLY=true", 0)
    a = _ask(conn, store, bge, service_settings, None, "East headcount")
    assert a["status"] == "policy_blocked" and "FF_ANSWER_PROVIDER" in a["error"]


def test_empty_scope_is_no_evidence_without_a_provider_call(
    library, conn, store, bge, service_settings
):
    coll.create(conn, "empty")
    fake = FakeAnswerProvider()
    a = _ask(conn, store, bge, service_settings, fake, "East headcount", collection="empty")
    assert a["status"] == "no_evidence" and fake.calls == 0 and a["evidence"] == []


def test_collection_scope_restricts_the_evidence(library, conn, store, bge, service_settings):
    coll.create(conn, "scan-only")
    coll.add(conn, "scan-only", ["scan"])
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "revenue by region",
             collection="scan-only")  # fmt: skip
    assert {e["document_key"] for e in a["evidence"]} <= {"scan"}
    assert a["scope"] == {"documents": None, "collection": "scan-only"}


def test_budget_and_provider_errors_are_statuses_not_crashes(
    library, conn, store, bge, service_settings
):
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "East headcount",
             documents=["report"], budget=CallBudget(0))  # fmt: skip
    assert a["status"] == "budget_exceeded"
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider("error"), "East headcount",
             documents=["report"])  # fmt: skip
    assert a["status"] == "provider_error" and "transport" in a["error"]
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider("refuse"), "East headcount",
             documents=["report"])  # fmt: skip
    assert a["status"] == "insufficient_evidence"


def test_eval_answers_are_cached_and_cli_answers_never_are(
    library, conn, store, bge, service_settings
):
    fake = FakeAnswerProvider()
    first = _ask(conn, store, bge, service_settings, fake, "East headcount",
                 documents=["report"], source="eval", use_cache=True)  # fmt: skip
    again = _ask(conn, store, bge, service_settings, fake, "  east   HEADCOUNT ",
                 documents=["report"], source="eval", use_cache=True)  # fmt: skip
    assert fake.calls == 1 and again["cache_hit"] and again["id"] == first["id"]
    no_img = _ask(conn, store, bge, service_settings, fake, "East headcount",
                  documents=["report"], source="eval", use_cache=True, images=False)  # fmt: skip
    assert fake.calls == 2 and not no_img["cache_hit"]  # image settings are in the key
    _ask(conn, store, bge, service_settings, fake, "East headcount", documents=["report"])
    assert fake.calls == 3


def test_superseded_build_keeps_the_citation_link(library, conn, store, bge, service_settings,
                                                  pdfs):  # fmt: skip
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "East headcount",
             documents=["report"])  # fmt: skip
    old_build = a["citations"][0]["build_id"]
    library.ingest(str(pdfs["report"]), rebuild=True)
    assert repo.list_builds(conn, "report")[0]["status"] in ("active", "superseded")
    with TestClient(create_app(service_settings, store, embedder=bge)) as client:
        url = a["evidence"][0]["region_url"]
        assert f"build={old_build}" in url
        page = client.get(url.split("#")[0])
        assert page.status_code == 200 and f'id="el-{a["citations"][0]["element_id"]}"' in page.text


def test_image_budget_prefers_figure_crops_over_table_crops(
    library, conn, store, bge, service_settings
):
    one = service_settings.model_copy(update={"context_images": 1})
    a = _ask(conn, store, bge, one, FakeAnswerProvider(), "revenue by region table and chart",
             documents=["report"])  # fmt: skip
    with_image = [e for e in a["evidence"] if e["image_artifact_id"]]
    kinds = {e["kind"] for e in a["evidence"]}
    assert {"table", "figure"} <= kinds, kinds
    assert [e["kind"] for e in with_image] == ["figure"]
    assert any("over the image budget" in o for o in a["validation"]["omitted"])
    assert [e["id"] for e in a["evidence"]] == [f"E{i}" for i in range(1, len(a["evidence"]) + 1)]


# -- API and UI -----------------------------------------------------------------------------


class Injecting(FakeAnswerProvider):
    """Answers with markup and an invalid marker, to check escaping and rendering."""

    def answer(self, req, budget, repair=None):
        res = super().answer(req, budget, repair)
        res.output["answer"] = "<script>alert(1)</script> East [E1] and [E42]"
        return res


def test_answers_api_status_codes_and_storage(library, conn, service_settings, store, bge):
    app = create_app(service_settings, store, embedder=bge, answer_provider=FakeAnswerProvider())
    with TestClient(app) as client:
        r = client.post(
            "/api/answers", json={"question": "East headcount", "documents": ["report"]}
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "answered" and body["source"] == "api"
        assert client.get(f"/api/answers/{body['id']}").json()["id"] == body["id"]
        assert client.get("/api/answers/00000000-0000-0000-0000-000000000000").status_code == 404
        assert client.get("/api/answers/not-a-uuid").status_code == 422
        assert client.post("/api/answers", json={"question": "  "}).status_code == 400
        long_q = {"question": "x" * (service_settings.answer_max_question_chars + 1)}
        assert client.post("/api/answers", json=long_q).status_code == 400
        r = client.post("/api/answers", json={"question": "q", "collection": "nope"})
        assert r.status_code == 404
        r = client.post("/api/answers", json={"question": "q", "documents": ["missing"]})
        assert r.status_code == 404
    assert answers.get(conn, body["id"])["citations"]

    busy = service_settings.model_copy(update={"answer_max_concurrent": 0})
    app = create_app(busy, store, embedder=bge, answer_provider=FakeAnswerProvider())
    with TestClient(app) as client:
        assert client.post("/api/answers", json={"question": "East headcount"}).status_code == 503


def test_api_read_pool_stays_read_only(library, service_settings, store, bge):
    app = create_app(service_settings, store, embedder=bge, answer_provider=None)
    with (
        TestClient(app),
        app.state.pool.connection() as c,
        pytest.raises(Exception, match="read-only"),
    ):
        c.execute("INSERT INTO collections (key) VALUES ('x')")


def test_ask_and_answer_pages_escape_model_text_and_link_citations(
    library, conn, service_settings, store, bge
):
    app = create_app(service_settings, store, embedder=bge, answer_provider=Injecting())
    with TestClient(app) as client:
        page = client.get("/ask")
        assert page.status_code == 200 and "fake/fake-answerer" in page.text
        r = client.post("/ask", content="q=East+headcount&document=report",
                        headers={"content-type": "application/x-www-form-urlencoded"},
                        follow_redirects=False)  # fmt: skip
        assert r.status_code == 303 and r.headers["location"].startswith("/answers/")
        html = client.get(r.headers["location"]).text
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
        a = answers.get(conn, r.headers["location"].rsplit("/", 1)[1])
        el = a["evidence"][0]["element_ids"][0]
        assert 'class="chip" href="/documents/report/pages/1?build=' in html
        assert f"#el-{el}" in html
        assert "[E42?]" in html and "chip invalid" in html  # invalid marker shown as invalid
        assert "generated by <b>fake/fake-answerer</b>" in html

        form = {"content-type": "application/x-www-form-urlencoded"}
        bad = client.post("/ask", content="q=", headers=form)
        assert bad.status_code == 400 and "empty question" in bad.text
        assert "/ask" in client.get("/search").text  # nav link


def test_eval_answers_cli_end_to_end_with_cache_hits_on_rerun(
    library, conn, store, bge, service_settings, tmp_path
):
    import json as _json

    from figurefootnote.answer import evaluation as answer_eval

    ds = tmp_path / "ds.jsonl"
    gold = {"document": "report", "page": 1, "bbox": [50, 300, 560, 420], "kind": "table"}
    lines = [
        {"id": "a1", "question": "What is the headcount in the East region?",
         "scope": {"documents": ["report"]}, "gold": [gold], "key_facts": ["1110"]},
        {"id": "u1", "question": "What is the headcount in Central?", "scope":
         {"documents": ["report"]}, "gold": [], "key_facts": [], "answerable": False},
    ]  # fmt: skip
    ds.write_text("".join(_json.dumps(x) + "\n" for x in lines))
    fake = FakeAnswerProvider()
    out = answer_eval.run(conn, store, bge, service_settings, fake, ds, out_root=tmp_path / "r")
    m = _json.loads((out / "metrics.json").read_text())
    assert m["questions"] == 2 and m["run"]["http_attempts"] == 2 and fake.calls == 2
    assert m["overall"]["citation_validity"]["final"]["rate"] == 1.0
    assert "## Per question" in (out / "report.md").read_text()
    rows = [_json.loads(x) for x in (out / "per_question.jsonl").read_text().splitlines()]
    assert {r["id"] for r in rows} == {"a1", "u1"}

    out2 = answer_eval.run(conn, store, bge, service_settings, fake, ds, out_root=tmp_path / "r")
    m2 = _json.loads((out2 / "metrics.json").read_text())
    assert fake.calls == 2 and m2["overall"]["cache_hits"] == 2 and m2["run"]["http_attempts"] == 0
    assert m2["overall"]["status"] == m["overall"]["status"]


# -- review fixes: service paths, concurrency, cross-origin ----------------------------------


class InvalidThenError(FakeAnswerProvider):
    """First request: an unsupplied citation; the repair request: a transport failure."""

    def __init__(self):
        super().__init__("invalid_citation")

    def answer(self, req, budget, repair=None):
        if repair is not None:
            budget.try_acquire()
            from figurefootnote.providers.base import ProviderError

            raise ProviderError("transport", "boom on repair", attempts=1)
        return super().answer(req, budget, repair)


class DropsImages(FakeAnswerProvider):
    """Claims the model rejected images (capability fallback) and cites the figure
    without a quote."""

    def answer(self, req, budget, repair=None):
        res = super().answer(req, budget, repair)
        fig = next(e for e in req.evidence if e.kind == "figure")
        res.output = {"status": "answered", "answer": f"North rose [{fig.id}].",
                      "claims": [{"text": "North rose", "citations": [fig.id], "quotes": []}],
                      "missing": None}  # fmt: skip
        res.images_dropped = True
        return res


class Crashes(FakeAnswerProvider):
    def answer(self, req, budget, repair=None):
        raise RuntimeError("provider bug")


def test_failed_repair_keeps_the_first_answer_as_citation_failed(
    library, conn, store, bge, service_settings
):
    a = _ask(conn, store, bge, service_settings, InvalidThenError(), "East headcount",
             documents=["report"])  # fmt: skip
    assert a["status"] == "citation_failed" and a["answer_text"].endswith("[E99]")
    assert "repair request failed: boom on repair" in a["error"]
    assert a["attempts"] == 2 and len(a["validation"]["requests"]) == 2


def test_after_an_image_fallback_figures_are_validated_as_text_only(
    library, conn, store, bge, service_settings
):
    a = _ask(conn, store, bge, service_settings, DropsImages(),
             "Quarterly revenue chart for North in Q4", documents=["report"])  # fmt: skip
    assert "retried text-only" in a["validation"]["images_dropped"]
    assert a["status"] == "answered_with_warnings"
    assert any("no quote given for text evidence" in w for w in a["validation"]["warnings"])


def test_an_unexpected_provider_exception_is_a_provider_error(
    library, conn, store, bge, service_settings
):
    a = _ask(conn, store, bge, service_settings, Crashes(), "East headcount",
             documents=["report"])  # fmt: skip
    assert a["status"] == "provider_error" and "provider bug" in a["error"]


def test_semaphore_returns_503_while_an_answer_is_in_flight(library, service_settings, store, bge):
    import threading

    started, release = threading.Event(), threading.Event()

    class Slow(FakeAnswerProvider):
        def answer(self, req, budget, repair=None):
            started.set()
            release.wait(10)
            return super().answer(req, budget, repair)

    one = service_settings.model_copy(update={"answer_max_concurrent": 1})
    app = create_app(one, store, embedder=bge, answer_provider=Slow())
    body = {"question": "East headcount", "documents": ["report"]}
    with TestClient(app) as client:
        result = {}
        t = threading.Thread(target=lambda: result.update(r=client.post("/api/answers", json=body)))
        t.start()
        assert started.wait(30)
        assert client.post("/api/answers", json=body).status_code == 503
        release.set()
        t.join(30)
        assert result["r"].status_code == 200
        assert client.post("/api/answers", json=body).status_code == 200  # slot released


def test_cross_origin_form_post_is_refused(library, service_settings, store, bge):
    fake = FakeAnswerProvider()
    app = create_app(service_settings, store, embedder=bge, answer_provider=fake)
    form = {"content-type": "application/x-www-form-urlencoded"}
    with TestClient(app) as client:
        r = client.post("/ask", content="q=East+headcount",
                        headers={**form, "origin": "https://evil.example"})  # fmt: skip
        assert r.status_code == 403 and fake.calls == 0
        r = client.post("/ask", content="q=East+headcount", follow_redirects=False,
                        headers={**form, "origin": "http://testserver"})  # fmt: skip
        assert r.status_code == 303
