"""Inspection UI/API against real services (TestClient, read-only DB connections)."""

import pytest
from fastapi.testclient import TestClient

from figurefootnote.api.app import create_app

pytestmark = [pytest.mark.integration, pytest.mark.models]


@pytest.fixture
def client(service_settings, store):
    with TestClient(create_app(service_settings, store)) as c:
        yield c


def test_page_shows_extracted_content_beside_render(ingestor, client, pdfs, expected):
    ingestor.ingest(str(pdfs["report"]))
    r = client.get("/documents/report/pages/1")
    assert r.status_code == 200
    html = r.text
    assert 'class="sheet"' in html and "/artifacts/" in html  # render + overlay
    for h in expected.TABLE_HEADER:
        assert h in html  # table rendered from structured cells
    assert expected.TABLE_CAPTION in html and "heuristic.adjacent_label" in html

    data = client.get("/api/documents/report/pages/1").json()
    render = client.get(f"/artifacts/{data['page']['render_artifact_id']}")
    assert render.status_code == 200 and render.content[:4] == b"\x89PNG"
    assert render.headers["content-type"] == "image/png"

    table = next(e for e in data["elements"] if e["kind"] == "table")
    prov = client.get(f"/api/elements/{table['id']}").json()
    assert prov["page_no"] == 1 and prov["document_key"] == "report"
    assert prov["page_url"].endswith(f"#el-{table['id']}")
    assert client.get(f"/artifacts/{prov['crop_artifact_id']}").content[:4] == b"\x89PNG"


def test_requests_pin_a_build_even_after_a_newer_one_is_activated(ingestor, client, pdfs):
    old = ingestor.ingest(str(pdfs["report"]))
    new = ingestor.ingest(str(pdfs["report"]), rebuild=True)
    pinned = client.get(f"/api/documents/report/pages/2?build={old.build_id}").json()
    current = client.get("/api/documents/report/pages/2").json()
    assert pinned["build_id"] == str(old.build_id) and pinned["build_status"] == "superseded"
    assert current["build_id"] == str(new.build_id)
    page = client.get(f"/documents/report/pages/2?build={old.build_id}").text
    assert "not the active build" in page


def test_not_found_paths(client, clean):
    assert client.get("/documents/nope/pages/1").status_code == 404
    assert client.get("/artifacts/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/api/elements/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/").status_code == 200
    assert client.get("/healthz").json() == {"ok": True}


def test_api_connections_are_read_only(client, service_settings):
    pool = client.app.state.pool
    with pool.connection() as c:
        assert (
            c.execute("SHOW default_transaction_read_only").fetchone()[
                "default_transaction_read_only"
            ]
            == "on"
        )
