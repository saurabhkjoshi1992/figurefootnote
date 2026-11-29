"""0.2.0: library changes from the browser. Upload (raw-body PUT), the ingest worker and
its progress, job actions, and delete. No provider calls: the test settings configure no
hosted provider and the indexer uses a fake describer."""

from __future__ import annotations

import datetime as dt

import pytest
from fastapi.testclient import TestClient

from figurefootnote import progress
from figurefootnote.api.app import create_app
from figurefootnote.ingest import jobs, worker

pytestmark = [pytest.mark.integration, pytest.mark.models]

PDF_HEADERS = {"Content-Type": "application/pdf"}


@pytest.fixture
def client(service_settings, store, bge, clean):
    with TestClient(create_app(service_settings, store, embedder=bge)) as c:
        yield c


def _upload(client, path, **params):
    return client.put(
        "/api/uploads",
        params={"filename": path.name, **params},
        content=path.read_bytes(),
        headers=PDF_HEADERS,
    )


def _run_worker(service_settings, store, ingestor) -> None:
    worker.run(service_settings, store, ingestor_factory=lambda s, st: ingestor, once=True)


# -- upload -----------------------------------------------------------------------------------


def test_upload_is_stored_and_queued(client, conn, store, pdfs):
    r = _upload(client, pdfs["report"], key="my-report", title="Q4", describe="0")
    assert r.status_code == 202, r.text
    job = r.json()["job"]
    assert job["status"] == "queued" and job["document_key"] == "my-report"
    assert job["page_count"] >= 1 and job["describe_figures"] is False
    assert store.get(job["upload_object_key"]) == pdfs["report"].read_bytes()
    # The same bytes again, while queued: refused, no second job.
    assert _upload(client, pdfs["report"]).status_code == 409
    assert conn.execute("SELECT count(*) AS n FROM ingest_jobs").fetchone()["n"] == 1


@pytest.mark.parametrize(
    ("body", "params", "headers", "status"),
    [
        (b"hello, not a pdf", {}, {}, 400),
        (b"", {}, {}, 400),
        (b"%PDF-1.4 truncated", {}, {}, 400),  # has the magic bytes, but pdfium cannot open it
        (b"%PDF-1.4", {"key": "Bad Key!"}, {}, 400),
        (b"%PDF-1.4", {}, {"Origin": "https://evil.example"}, 403),
    ],
)
def test_upload_refusals(client, conn, body, params, headers, status):
    r = client.put("/api/uploads", params={"filename": "x.pdf", **params}, content=body,
                   headers={**PDF_HEADERS, **headers})  # fmt: skip
    assert r.status_code == status, r.text
    assert conn.execute("SELECT count(*) AS n FROM ingest_jobs").fetchone()["n"] == 0


def test_upload_size_limit(service_settings, store, bge, clean, pdfs):
    small = service_settings.model_copy(update={"upload_max_mb": 0})
    with TestClient(create_app(small, store, embedder=bge)) as c:
        assert _upload(c, pdfs["report"]).status_code == 413


def test_changes_can_be_switched_off(service_settings, store, bge, clean, pdfs, ingestor):
    ingestor.ingest(str(pdfs["report"]))
    off = service_settings.model_copy(update={"ui_allow_changes": False})
    with TestClient(create_app(off, store, embedder=bge)) as c:
        assert _upload(c, pdfs["scan"]).status_code == 403
        assert c.post("/documents/report/delete", data={"confirm": "report"}).status_code == 403
        assert c.post("/models", data={"provider": "openai", "model": "x"}).status_code == 403
        assert 'action="/models"' not in c.get("/models").text
        page = c.get("/").text
        assert 'id="upload"' not in page and "/documents/report/delete" not in page


# -- worker and progress ------------------------------------------------------------------------


def test_progress_phases_in_order(ingestor, pdfs):
    seen: list[str] = []

    def record(phase, done, total):
        if not seen or seen[-1] != phase:
            seen.append(phase)

    with progress.listening(record):
        ingestor.ingest(str(pdfs["report"]))
    assert seen[:3] == ["parse", "pages", "validate"]
    assert seen[-2:] == ["index", "activate"]
    assert "figures" in seen  # the report fixture has a chart
    # Nobody listening: reporting is a no-op.
    progress.report("parse")


def test_worker_ingests_an_upload_and_the_library_shows_it(
    client, conn, store, pdfs, ingestor, service_settings
):
    job = _upload(client, pdfs["report"], key="my-report", describe="0").json()["job"]
    describer = ingestor.indexer.describer
    _run_worker(service_settings, store, ingestor)
    assert ingestor.indexer.describer is describer  # restored after a no-describe job

    done = jobs.get(conn, job["id"])
    assert done["status"] == "done", done["error"]
    assert done["result"]["document_key"] == "my-report"
    assert done["phase"] == "activate" and done["started_at"] and done["finished_at"]
    assert not store.exists(job["upload_object_key"])  # deleted once ingested
    src = conn.execute(
        "SELECT source_uri FROM document_versions v JOIN documents d ON d.id = v.document_id"
        " WHERE d.key = 'my-report'"
    ).fetchone()
    assert src["source_uri"] == "upload:report.pdf"
    # No description was requested: no figure got one.
    n = conn.execute(
        "SELECT count(*) AS n FROM element_annotations WHERE task = 'description' AND status = 'ok'"
    ).fetchone()["n"]
    assert n == 0

    page = client.get("/").text
    assert "my-report" in page and "done" in page
    assert client.get("/library/jobs").status_code == 200
    # Now in the library: the same bytes are refused with the owner's key.
    r = _upload(client, pdfs["report"])
    assert r.status_code == 409 and "my-report" in r.json()["detail"]
    jobs_html = client.get("/library/jobs").text
    assert " KB" in jobs_html and "0.0 MB" not in jobs_html  # small files in KB

    # Deleted later: the finished job row no longer links to the document.
    assert 'href="/documents/my-report/pages/1"' in jobs_html
    client.post("/documents/my-report/delete", data={"confirm": "my-report"})
    jobs_html = client.get("/library/jobs").text
    assert "my-report (since deleted)" in jobs_html
    assert 'href="/documents/my-report/pages/1"' not in jobs_html


def test_failed_job_keeps_its_upload_and_can_be_retried(
    client, conn, store, pdfs, ingestor, service_settings
):
    job = _upload(client, pdfs["report"]).json()["job"]

    class Broken:
        indexer = ingestor.indexer

        def ingest(self, *a, **k):
            raise RuntimeError("parser exploded")

    worker.run(service_settings, store, ingestor_factory=lambda s, st: Broken(), once=True)
    failed = jobs.get(conn, job["id"])
    assert failed["status"] == "failed" and "parser exploded" in failed["error"]
    assert store.exists(job["upload_object_key"])

    assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    _run_worker(service_settings, store, ingestor)
    assert jobs.get(conn, job["id"])["status"] == "done"
    assert client.post(f"/api/jobs/{job['id']}/dismiss").status_code == 200
    assert jobs.get(conn, job["id"]) is None


def test_cancel_only_while_queued_and_stale_jobs_are_interrupted(client, conn, store, pdfs):
    job = _upload(client, pdfs["report"]).json()["job"]
    assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 409  # not failed
    assert client.post(f"/api/jobs/{job['id']}/explode").status_code == 404
    r = client.post(f"/api/jobs/{job['id']}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert not store.exists(job["upload_object_key"])
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 409

    # A running job whose worker stopped heart-beating 5 minutes ago.
    job2 = _upload(client, pdfs["scan"]).json()["job"]
    claimed = jobs.claim(conn, "gone:1")
    assert str(claimed["id"]) == job2["id"]
    conn.execute(
        "UPDATE ingest_jobs SET heartbeat_at = %s WHERE id = %s",
        (dt.datetime.now(dt.UTC) - dt.timedelta(minutes=5), job2["id"]),
    )
    view = client.get("/api/jobs").json()
    assert next(j for j in view["jobs"] if j["id"] == job2["id"])["stale"] is True
    assert jobs.mark_interrupted(conn) == [claimed["id"]]
    assert jobs.get(conn, job2["id"])["status"] == "interrupted"


# -- delete -----------------------------------------------------------------------------------


def test_delete_needs_the_typed_key_then_removes_everything(client, conn, store, pdfs, ingestor):
    ingestor.ingest(str(pdfs["report"]), document_key="my-report")
    page = client.get("/documents/my-report/delete")
    assert page.status_code == 200 and "Type <b>my-report</b>" in page.text
    assert client.get("/documents/nope/delete").status_code == 404

    wrong = client.post("/documents/my-report/delete", data={"confirm": "my-repor"})
    assert wrong.status_code == 409 and "type the document key" in wrong.text
    assert conn.execute("SELECT 1 FROM documents WHERE key = 'my-report'").fetchone()

    cross = client.post("/documents/my-report/delete", data={"confirm": "my-report"},
                        headers={"Origin": "https://evil.example"})  # fmt: skip
    assert cross.status_code == 403

    ok = client.post("/documents/my-report/delete", data={"confirm": "my-report"},
                     follow_redirects=False)  # fmt: skip
    assert ok.status_code == 303 and ok.headers["location"] == "/?deleted=my-report"
    assert conn.execute("SELECT 1 FROM documents WHERE key = 'my-report'").fetchone() is None
    assert "Deleted <b>my-report</b>" in client.get("/?deleted=my-report").text


def test_delete_is_refused_while_an_upload_for_it_is_queued(client, conn, pdfs, ingestor):
    ingestor.ingest(str(pdfs["report"]), document_key="my-report")
    assert _upload(client, pdfs["scan"], key="my-report").status_code == 202
    r = client.post("/documents/my-report/delete", data={"confirm": "my-report"})
    assert r.status_code == 409 and "queued or being ingested" in r.text
    assert conn.execute("SELECT 1 FROM documents WHERE key = 'my-report'").fetchone()


# -- answer model picker ----------------------------------------------------------------------


@pytest.fixture
def second_backend(service_settings):
    """A second, local backend offered next to the default (as Anthropic or Gemini would be;
    those are covered with mocked HTTP in test_unit_hosted_answerers.py)."""
    from figurefootnote.answer.providers import FakeAnswerProvider
    from figurefootnote.providers import registry
    from figurefootnote.providers.registry import ProviderProfile

    built: list = []

    def factory(settings, client):
        a = FakeAnswerProvider()
        a.provider, a.model, a.hosted = "alt", settings.answer_model, False
        built.append(a)
        return a

    registry.register(ProviderProfile("alt", hosted=False), answerer=factory)
    yield service_settings.model_copy(update={"answer_models": "alt:alt-1,gemini:gem-x"}), built
    registry.unregister("alt")


def test_a_request_can_pick_an_offered_model(ingestor, pdfs, store, bge, conn, second_backend):
    from figurefootnote.answer.providers import FakeAnswerProvider

    settings, built = second_backend
    ingestor.ingest(str(pdfs["report"]))
    app = create_app(settings, store, embedder=bge, answer_provider=FakeAnswerProvider())
    with TestClient(app) as c:
        q = {"question": "East headcount", "documents": ["report"]}
        default = c.post("/api/answers", json=q).json()
        assert (default["provider"], default["model"]) == ("fake", "fake-answerer")

        picked = c.post("/api/answers", json={**q, "model": "alt:alt-1"})
        assert picked.status_code == 200, picked.text
        assert (picked.json()["provider"], picked.json()["model"]) == ("alt", "alt-1")
        c.post("/api/answers", json={**q, "model": "alt:alt-1"})
        assert len(built) == 1  # the adapter is built once and reused

        r = c.post("/api/answers", json={**q, "model": "openai:gpt-anything"})
        assert r.status_code == 400 and "not offered" in r.json()["detail"]
        r = c.post("/api/answers", json={**q, "model": "gemini:gem-x"})
        assert r.status_code == 400 and "no FF_GEMINI_API_KEY" in r.json()["detail"]

        # The form: provider and model pickers, the unusable entry disabled.
        page = c.get("/ask").text
        assert 'id="provider-pick"' in page and 'value="alt:alt-1"' in page
        assert "gem-x (no FF_GEMINI_API_KEY)" in page
        form = c.post("/ask", data={"q": "East headcount", "document": "report",
                                    "model": "alt:alt-1"}, follow_redirects=False)  # fmt: skip
        assert form.status_code == 303
        stored = conn.execute(
            "SELECT provider, model FROM answers ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        assert (stored["provider"], stored["model"]) == ("alt", "alt-1")


def test_models_page_adds_and_removes_offered_models(
    ingestor, pdfs, store, bge, conn, second_backend
):
    from figurefootnote.answer.providers import FakeAnswerProvider

    settings, _ = second_backend
    ingestor.ingest(str(pdfs["report"]))
    app = create_app(settings, store, embedder=bge, answer_provider=FakeAnswerProvider())
    with TestClient(app) as c:
        page = c.get("/models").text
        assert "alt-1" in page and "gem-x" in page and "no FF_GEMINI_API_KEY" in page
        assert 'name="provider"' in page and '<option value="anthropic"' in page

        q = {"question": "East headcount", "documents": ["report"], "model": "alt:alt-2"}
        assert c.post("/api/answers", json=q).status_code == 400  # not offered yet

        added = c.post("/models", data={"provider": "alt", "model": "alt-2"},
                       follow_redirects=False)  # fmt: skip
        assert added.status_code == 303 and added.headers["location"] == "/models?added=alt:alt-2"
        assert "Added alt:alt-2." in c.get(added.headers["location"]).text
        assert 'value="alt:alt-2"' in c.get("/ask").text
        r = c.post("/api/answers", json=q)
        assert r.status_code == 200 and r.json()["model"] == "alt-2"

        # Refusals: duplicates, unknown providers, malformed IDs, cross-site posts.
        for data, msg in [
            ({"provider": "alt", "model": "alt-2"}, "already offered"),
            ({"provider": "alt", "model": "alt-1"}, "already offered"),  # from .env
            ({"provider": "nope", "model": "m"}, "unknown provider"),
            ({"provider": "alt", "model": "has space"}, "a model ID is"),
            ({"provider": "alt", "model": "a,b"}, "a model ID is"),
        ]:
            r = c.post("/models", data=data)
            assert r.status_code == 400 and msg in r.text, (data, r.text[:200])
        cross = c.post("/models", data={"provider": "alt", "model": "alt-3"},
                       headers={"Origin": "https://evil.example"})  # fmt: skip
        assert cross.status_code == 403

        # .env models cannot be removed here; added ones can, and stop being offered.
        r = c.post("/models/remove", data={"provider": "alt", "model": "alt-1"})
        assert r.status_code == 409 and "changed in .env" in r.text
        r = c.post("/models/remove", data={"provider": "alt", "model": "alt-2"},
                   follow_redirects=False)  # fmt: skip
        assert r.status_code == 303
        r = c.post("/api/answers", json=q)
        assert r.status_code == 400 and "not offered" in r.json()["detail"]
        assert conn.execute("SELECT count(*) AS n FROM answer_models").fetchone()["n"] == 0


def test_a_provider_without_usable_models_is_disabled_on_ask(
    ingestor, pdfs, store, bge, second_backend
):
    from figurefootnote.answer.providers import FakeAnswerProvider

    settings, _ = second_backend  # gemini:gem-x has no key
    app = create_app(settings, store, embedder=bge, answer_provider=FakeAnswerProvider())
    with TestClient(app) as c:
        page = c.get("/ask").text
        assert '<option value="gemini" disabled>gemini (no FF_GEMINI_API_KEY)</option>' in page
        assert '<option value="alt">alt</option>' in page
