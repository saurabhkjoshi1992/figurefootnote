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


def test_a_full_answer_queue_returns_429_with_retry_after(library, service_settings, store, bge):
    import threading

    started, release = threading.Event(), threading.Event()

    class Slow(FakeAnswerProvider):
        def answer(self, req, budget, repair=None):
            started.set()
            release.wait(10)
            return super().answer(req, budget, repair)

    one = service_settings.model_copy(update={"answer_max_concurrent": 1,
                                              "answer_max_waiting": 0})  # fmt: skip
    app = create_app(one, store, embedder=bge, answer_provider=Slow())
    body = {"question": "East headcount", "documents": ["report"]}
    with TestClient(app) as client:
        result = {}
        t = threading.Thread(target=lambda: result.update(r=client.post("/api/answers", json=body)))
        t.start()
        try:
            assert started.wait(30)
            busy = client.post("/api/answers", json=body)
            assert busy.status_code == 429 and "queue is full" in busy.json()["detail"]
            assert 1 <= int(busy.headers["retry-after"]) <= 30
        finally:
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


# -- stage 5, part A: a local backend plugs in through the registry only --------------------

from figurefootnote.enrich.describer import FakeDescriber  # noqa: E402
from figurefootnote.providers import registry  # noqa: E402
from figurefootnote.providers.registry import ProviderProfile  # noqa: E402


class LocalAnswerer(FakeAnswerProvider):
    provider, model = "ollama", "local-test-model"
    hosted, supports_images = False, False


class LocalDescriber(FakeDescriber):
    provider, model = "ollama", "local-test-vlm"
    hosted = False


@pytest.fixture
def local_backend(service_settings):
    """What a stage-4 Ollama adapter will do: register a profile and factories. Nothing
    else in the code base changes."""
    registry.register(
        ProviderProfile("ollama", hosted=False, supports_images=False, max_evidence_tokens=600),
        answerer=lambda settings, client: LocalAnswerer(),
        describer=lambda settings, client: LocalDescriber(),
    )
    yield service_settings.model_copy(update={
        "answer_provider": "ollama", "answer_model": "local-test-model",
        "vlm_provider": "ollama", "vlm_model": "local-test-vlm",
        "local_only": True,  # a local backend is allowed in local-only mode
    })  # fmt: skip
    registry.unregister("ollama")


def test_a_local_backend_answers_in_local_only_mode_with_text_only_packing(
    library, conn, store, bge, local_backend
):
    from figurefootnote.answer.providers import answer_provider_from_settings

    provider = answer_provider_from_settings(local_backend)
    assert isinstance(provider, LocalAnswerer)
    a = _ask(conn, store, bge, local_backend, provider, "Quarterly revenue chart for North in Q4",
             documents=["report"])  # fmt: skip
    assert a["status"] in ("answered", "answered_with_warnings"), a["validation"]
    assert (a["provider"], a["model"], a["attempts"]) == ("ollama", "local-test-model", 1)
    assert not any(e["image_artifact_id"] for e in a["evidence"])  # no images packed
    assert a["validation"]["images_dropped"] == "ollama does not take images"
    assert a["answer_settings"]["images"] is False
    assert a["answer_settings"]["context_text_tokens"] == 600


def test_a_local_backend_works_through_the_api_and_the_eval_unchanged(
    library, conn, store, bge, local_backend, tmp_path
):
    import json as _json

    from figurefootnote.answer import evaluation as answer_eval
    from figurefootnote.answer.providers import answer_provider_from_settings

    app = create_app(local_backend, store, embedder=bge)  # provider built from settings
    with TestClient(app) as client:
        r = client.post("/api/answers", json={"question": "East headcount",
                                              "documents": ["report"]})  # fmt: skip
        assert r.status_code == 200 and r.json()["provider"] == "ollama"
        assert "ollama/local-test-model" in client.get("/ask").text

    ds = tmp_path / "ds.jsonl"
    ds.write_text(_json.dumps({"id": "a1", "question": "What is the headcount in the East region?",
                               "scope": {"documents": ["report"]}, "gold": [],
                               "key_facts": [], "answerable": True}) + "\n")  # fmt: skip
    out = answer_eval.run(conn, store, bge, local_backend,
                          answer_provider_from_settings(local_backend), ds,
                          out_root=tmp_path / "r")  # fmt: skip
    m = _json.loads((out / "metrics.json").read_text())
    assert m["provider"] == "ollama" and m["settings"]["images"] is False


def test_a_local_describer_runs_in_local_only_mode(ingestor, conn, pdfs, store, bge,
                                                   local_backend):  # fmt: skip
    from figurefootnote.enrich.classifier import FakeFigureClassifier
    from figurefootnote.enrich.describer import describer_from_settings
    from figurefootnote.index.service import BuildIndexer

    describer = describer_from_settings(local_backend)
    assert isinstance(describer, LocalDescriber)
    r = ingestor.ingest(str(pdfs["report"]))
    stats = BuildIndexer(local_backend, store, bge, FakeFigureClassifier(), describer).enrich(
        conn, r.build_id, budget=CallBudget(5)
    )
    assert stats["description"] == {"ok": 1} and describer.calls == 1  # not skipped_policy


# -- stage 5, part B: admission control, deadline, disconnects, daily cap ------------------


class Blocking(FakeAnswerProvider):
    """Holds its slot until released; counts provider calls."""

    def __init__(self):
        super().__init__()
        self.started, self.release = threading.Event(), threading.Event()
        self.entered = 0  # provider calls started (calls counts finished ones)

    def answer(self, req, budget, repair=None):
        self.entered += 1
        self.started.set()
        self.release.wait(20)
        return super().answer(req, budget, repair)


import threading  # noqa: E402

BODY = {"question": "East headcount", "documents": ["report"]}


def test_a_queued_request_gets_429_when_its_wait_times_out(library, service_settings, store,
                                                            bge):  # fmt: skip
    s = service_settings.model_copy(update={"answer_max_concurrent": 1, "answer_max_waiting": 1,
                                            "answer_queue_timeout_s": 0.5})  # fmt: skip
    slow = Blocking()
    app = create_app(s, store, embedder=bge, answer_provider=slow)
    with TestClient(app) as client:
        t = threading.Thread(target=lambda: client.post("/api/answers", json=BODY))
        t.start()
        try:
            assert slow.started.wait(30)
            r = client.post("/api/answers", json=BODY)
            assert r.status_code == 429 and "no slot within 0.5 s" in r.json()["detail"]
            assert r.headers["retry-after"]
        finally:
            slow.release.set()
            t.join(30)
        assert slow.calls == 1


def test_a_client_that_disconnects_while_queued_causes_no_provider_call(
    library, service_settings, store, bge
):
    import asyncio
    import json as _json
    import time as _time

    s = service_settings.model_copy(update={"answer_max_concurrent": 1, "answer_max_waiting": 2,
                                            "answer_queue_timeout_s": 15})  # fmt: skip
    slow = Blocking()
    app = create_app(s, store, embedder=bge, answer_provider=slow)
    with TestClient(app) as client:
        t = threading.Thread(target=lambda: client.post("/api/answers", json=BODY))
        t.start()
        try:
            assert slow.started.wait(30)

            async def disconnecting_request() -> list[dict]:
                body = _json.dumps(BODY).encode()
                state = {"sent": False, "at": None}

                async def receive():
                    if not state["sent"]:
                        state["sent"], state["at"] = True, _time.monotonic()
                        return {"type": "http.request", "body": body, "more_body": False}
                    if _time.monotonic() - state["at"] > 0.5:  # the client hangs up
                        return {"type": "http.disconnect"}
                    await asyncio.sleep(3600)

                sent: list[dict] = []

                async def send(message):
                    sent.append(message)

                scope = {
                    "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                    "method": "POST", "scheme": "http", "path": "/api/answers",
                    "raw_path": b"/api/answers", "query_string": b"", "root_path": "",
                    "headers": [(b"content-type", b"application/json"), (b"host", b"testserver")],
                    "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
                }  # fmt: skip
                await app(scope, receive, send)
                return sent

            t0 = _time.monotonic()
            sent = asyncio.run(disconnecting_request())
            assert _time.monotonic() - t0 < 10  # left the queue, did not wait 15 s
            assert sent[0]["status"] == 499
            assert slow.entered == 1  # only the request holding the slot
        finally:
            slow.release.set()
            t.join(30)


def test_ask_aborts_before_the_provider_call_and_stores_nothing(
    library, conn, store, bge, service_settings
):
    from figurefootnote.answer.service import AnswerAborted

    fake = FakeAnswerProvider()
    before = conn.execute("SELECT count(*) AS n FROM answers").fetchone()["n"]
    with pytest.raises(AnswerAborted):
        _ask(conn, store, bge, service_settings, fake, "East headcount", documents=["report"],
             abort=lambda: True)  # fmt: skip
    assert fake.calls == 0
    assert conn.execute("SELECT count(*) AS n FROM answers").fetchone()["n"] == before


def test_the_request_deadline_ends_provider_calls(library, conn, store, bge, service_settings):
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "East headcount",
             documents=["report"], budget=CallBudget(5, deadline_s=0))  # fmt: skip
    assert a["status"] == "provider_error" and a["error"].startswith("deadline:")


def test_the_daily_call_cap_counts_this_backends_api_calls_only(
    library, conn, store, bge, service_settings
):
    capped = service_settings.model_copy(update={"answer_max_calls_per_day": 12})  # = worst case
    app = create_app(capped, store, embedder=bge, answer_provider=FakeAnswerProvider())
    # An eval answer by the same backend does not count against the API's daily cap.
    _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "South headcount",
         documents=["report"], source="eval", use_cache=True)  # fmt: skip
    with TestClient(app) as client:
        assert client.post("/api/answers", json=BODY).status_code == 200
        r = client.post("/api/answers", json=BODY)
        assert r.status_code == 429 and "daily answer budget used (1/12" in r.json()["detail"]
        assert 60 <= int(r.headers["retry-after"]) <= 3600


def test_eval_cache_survives_a_rebuild_because_the_evidence_key_is_content_only(
    library, conn, store, bge, service_settings, pdfs
):
    fake = FakeAnswerProvider()
    first = _ask(conn, store, bge, service_settings, fake, "Quarterly revenue chart for North",
                 documents=["report"], source="eval", use_cache=True)  # fmt: skip
    assert any(e.get("image_sha256") for e in first["evidence"])
    library.ingest(str(pdfs["report"]), rebuild=True)  # new build, element and artifact IDs
    again = _ask(conn, store, bge, service_settings, fake, "Quarterly revenue chart for North",
                 documents=["report"], source="eval", use_cache=True)  # fmt: skip
    assert again["cache_hit"] and fake.calls == 1


# -- stage 5, parts D/E: readiness, caches across installs, backups --------------------------


def test_readiness_and_readyz(library, conn, service_settings, store, bge, monkeypatch):
    from figurefootnote import db as dbmod
    from figurefootnote import ops

    report = ops.readiness(conn, store, service_settings)
    assert report["ready"], report
    assert set(report["checks"]) >= {"database", "migrations", "object_store", "indexes", "models"}
    app = create_app(service_settings, store, embedder=bge, answer_provider=FakeAnswerProvider())
    with TestClient(app) as client:
        r = client.get("/readyz")
        assert r.status_code == 200 and r.json()["checks"]["answer_backend"]["detail"] == (
            "fake/fake-answerer"
        )
        real = dbmod._migration_files
        monkeypatch.setattr(dbmod, "_migration_files", lambda: [*real(), ("9999_future", "")])
        r = client.get("/readyz")
        assert (
            r.status_code == 503
            and "pending: 9999_future" in r.json()["checks"]["migrations"]["detail"]
        )
        assert client.get("/healthz").status_code == 200  # liveness is unaffected


def test_a_cached_eval_answer_is_served_in_local_only_mode(
    library, conn, store, bge, service_settings
):
    first = _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "East headcount",
                 documents=["report"], source="eval", use_cache=True)  # fmt: skip
    local = service_settings.model_copy(update={"local_only": True})
    hosted = OpenAIAnswerProvider("", FakeAnswerProvider.model)
    hosted.provider, hosted.prompt_version = "fake", FakeAnswerProvider.prompt_version
    again = _ask(conn, store, bge, local, hosted, "East headcount", documents=["report"],
                 source="eval", use_cache=True)  # fmt: skip
    assert again["cache_hit"] and again["id"] == first["id"]


def test_caches_move_to_a_fresh_install_with_zero_model_calls(
    ingestor, conn, store, bge, service_settings, pdfs, describer, tmp_path
):
    from figurefootnote import portable

    ingestor.ingest(str(pdfs["report"]))
    fake = FakeAnswerProvider()
    _ask(conn, store, bge, service_settings, fake, "Quarterly revenue chart for North",
         documents=["report"], source="eval", use_cache=True)  # fmt: skip
    manifest = portable.export_caches(conn, tmp_path / "caches")
    assert manifest["files"]["eval_answers.jsonl"]["rows"] == 1

    # A "fresh install": no documents, builds, answers or cached results at all.
    conn.execute(
        "TRUNCATE answer_citations, answers, embeddings_768, representation_evidence,"
        " representations, active_indexes, index_versions, element_annotations,"
        " annotation_results, element_links, elements, pages, artifacts, active_builds,"
        " builds, document_versions, ingest_requests, documents CASCADE"
    )
    store.delete_prefix("")
    assert portable.import_caches(conn, tmp_path / "caches", only="annotations")[
        "annotation_results"] == 2  # fmt: skip
    calls = describer.calls
    ingestor.ingest(str(pdfs["report"]))
    assert describer.calls == calls  # the description came from the imported cache
    assert portable.import_caches(conn, tmp_path / "caches", only="answers")["eval_answers"] == 1
    again = _ask(conn, store, bge, service_settings, fake, "Quarterly revenue chart for North",
                 documents=["report"], source="eval", use_cache=True)  # fmt: skip
    assert again["cache_hit"] and fake.calls == 1
    local_build = conn.execute("SELECT build_id FROM active_builds").fetchone()["build_id"]
    assert again["pinned"]["report"]["build_id"] == str(local_build)  # this install's build
    assert all(f"build={local_build}" in e["region_url"] for e in again["evidence"])
    assert again["validation"]["imported"] is True
    assert portable.import_caches(conn, tmp_path / "caches")["skipped"] == 3  # idempotent


def test_object_backup_restores_into_another_bucket(library, store, service_settings, tmp_path):
    import uuid

    from figurefootnote import portable
    from figurefootnote.storage import S3ObjectStore

    summary = portable.backup_objects(store, tmp_path / "bk")
    assert summary["objects"] > 0
    other = S3ObjectStore.from_settings(
        service_settings.model_copy(update={"s3_bucket": f"ff-test-{uuid.uuid4().hex[:10]}"})
    )
    try:
        assert portable.restore_objects(other, tmp_path / "bk")["objects"] == summary["objects"]
        import json as _json

        key = next(iter(_json.loads((tmp_path / "bk" / "objects.json").read_text())["entries"]))
        assert other.get(key) == store.get(key)
        (tmp_path / "bk" / "objects" / key).write_bytes(b"tampered")
        with pytest.raises(ValueError, match="sha256 does not match"):
            portable.restore_objects(other, tmp_path / "bk")
    finally:
        other.delete_prefix("")
        other.client.delete_bucket(Bucket=other.bucket)


# -- end-user fixes: deleting a document, library links, /ask pre-selection ------------------


def _count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()["n"]


def test_deleting_a_document_removes_everything_about_it(
    library, conn, store, bge, service_settings
):
    a = _ask(conn, store, bge, service_settings, FakeAnswerProvider(), "East headcount",
             documents=["report"])  # fmt: skip
    coll.create(conn, "both")
    coll.add(conn, "both", ["report", "scan"])
    builds = [r["id"] for r in conn.execute(
        "SELECT b.id FROM builds b JOIN document_versions v ON v.id = b.document_version_id"
        " JOIN documents d ON d.id = v.document_id WHERE d.key = 'report'")]  # fmt: skip
    assert repo.delete_document(conn, store, "report", dry_run=True)["answers"] >= 1
    assert _count(conn, "SELECT count(*) AS n FROM documents WHERE key = 'report'") == 1
    res = repo.delete_document(conn, store, "report")
    assert res["builds"] == len(builds) and res["objects"] > 0 and res["cached_results"] == 2
    for sql in ("SELECT count(*) AS n FROM documents WHERE key = 'report'",
                "SELECT count(*) AS n FROM builds WHERE id = ANY(%s)",
                "SELECT count(*) AS n FROM answers WHERE id = %s"):  # fmt: skip
        arg = () if "key" in sql else ((builds,) if "ANY" in sql else (a["id"],))
        assert _count(conn, sql, *arg) == 0, sql
    from figurefootnote.storage import build_prefix

    assert not any(store.list_keys(build_prefix(b)) for b in builds)
    assert coll.list_all(conn)[0]["documents"] == ["scan"]
    assert _count(conn, "SELECT count(*) AS n FROM annotation_results") == 0  # report's only
    res = retrieval.search(conn, bge, service_settings, "pressure valve inspection")
    assert res["results"] and {r["document_key"] for r in res["results"]} == {"scan"}
    with pytest.raises(LookupError):
        repo.delete_document(conn, store, "report")


def test_delete_with_keep_cache_makes_the_reingest_free(ingestor, conn, store, pdfs, describer):
    ingestor.ingest(str(pdfs["report"]))
    calls = describer.calls
    assert repo.delete_document(conn, store, "report", keep_cache=True)["cached_results"] == 0
    ingestor.ingest(str(pdfs["report"]), document_key="report")
    assert describer.calls == calls


def test_library_links_and_ask_preselection(library, service_settings, store, bge):
    with TestClient(create_app(service_settings, store, embedder=bge,
                               answer_provider=FakeAnswerProvider())) as client:  # fmt: skip
        home = client.get("/").text
        assert 'href="/ask?document=report"' in home and 'href="/search?document=report"' in home
        assert "cited answers from your PDFs" in home
        page = client.get("/ask", params={"document": "report"}).text
        assert '<option value="report" selected>' in page
        assert "Answering…" in page  # the submit button's busy label
