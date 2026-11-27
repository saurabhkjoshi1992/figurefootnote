import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from figurefootnote.ingest.fetch import FetchError, fetch_pdf, slugify

pytestmark = pytest.mark.unit
LIMIT = dict(max_bytes=5_000_000, timeout_s=10)


def test_local_pdf_is_hashed(pdfs):
    f = fetch_pdf(str(pdfs["report"]), **LIMIT)
    assert f.sha256 == hashlib.sha256(pdfs["report"].read_bytes()).hexdigest()
    assert f.byte_size == pdfs["report"].stat().st_size
    assert f.name_hint == "report" and not f.temporary


def test_non_pdf_is_rejected(tmp_path):
    p = tmp_path / "notes.pdf"
    p.write_text("just text")
    with pytest.raises(FetchError, match="not a PDF"):
        fetch_pdf(str(p), **LIMIT)


def test_size_cap(pdfs):
    with pytest.raises(FetchError, match="outside"):
        fetch_pdf(str(pdfs["scan"]), max_bytes=1000, timeout_s=10)


def test_unsupported_scheme():
    with pytest.raises(FetchError, match="scheme"):
        fetch_pdf("ftp://example.invalid/x.pdf", **LIMIT)


@pytest.fixture
def http_server(pdfs):
    handler = partial(SimpleHTTPRequestHandler, directory=str(pdfs["report"].parent))
    handler.log_message = lambda *a, **k: None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_url_download(http_server, pdfs):
    f = fetch_pdf(f"{http_server}/report.pdf", **LIMIT)
    try:
        assert f.temporary and f.source_uri.endswith("/report.pdf")
        assert f.sha256 == hashlib.sha256(pdfs["report"].read_bytes()).hexdigest()
    finally:
        f.cleanup()
    assert not f.path.exists()


def test_url_download_size_cap_and_404(http_server):
    with pytest.raises(FetchError):
        fetch_pdf(f"{http_server}/scan.pdf", max_bytes=1000, timeout_s=10)
    with pytest.raises(FetchError, match="download failed"):
        fetch_pdf(f"{http_server}/missing.pdf", **LIMIT)


def test_slugify():
    assert slugify("Annual Report 2024 (Final)", "x") == "annual-report-2024-final"
    assert slugify("Ünïcödé—Guide", "x") == "unicode-guide"
    assert slugify("???", "fallback") == "fallback"
