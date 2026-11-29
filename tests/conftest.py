"""Shared fixtures.

* PDFs are generated deterministically into tests/fixtures/generated (see make_fixtures.py).
* Integration tests use a separate database (`<db>_test`) and a throwaway bucket on the
  Compose services; they are skipped with a clear reason when the services are down.
* A session-wide caching parser avoids re-running Docling on identical bytes; tests that
  need a misbehaving parser wrap it.
* Stage 2: integration tests index with the real pinned BGE model, a fake figure
  classifier and a fake describer. Test settings disable the hosted provider, so no test
  can reach a provider even when .env configures one.
"""

from __future__ import annotations

import copy
import hashlib
import sys
import uuid
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest

from figurefootnote import db
from figurefootnote.config import Settings
from figurefootnote.storage import S3ObjectStore

FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIXTURES))
import make_fixtures  # noqa: E402


@pytest.fixture(scope="session")
def pdfs() -> dict[str, Path]:
    return make_fixtures.generate(FIXTURES / "generated")


@pytest.fixture(scope="session")
def expected():
    """Fixture ground truth lives in tests/, never in runtime code."""
    return make_fixtures


# -- models ------------------------------------------------------------------------------


class CachingParser:
    """Wraps a real parser; memoises results per file content."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.name, self.version, self.ocr_engine = inner.name, inner.version, inner.ocr_engine
        self._cache: dict[str, object] = {}

    def options(self):
        return self.inner.options()

    def prepare(self):
        self.inner.prepare()

    def parse(self, path: Path):
        key = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if key not in self._cache:
            self._cache[key] = self.inner.parse(path)
        return copy.deepcopy(self._cache[key])


@pytest.fixture(scope="session")
def docling_parser():
    from figurefootnote.parsing.docling_parser import DoclingParser

    return CachingParser(DoclingParser(Settings()))


# -- services ----------------------------------------------------------------------------


def _with_db(url: str, name: str) -> str:
    u = urlparse(url)
    return urlunparse(u._replace(path=f"/{name}"))


def _drop_stale_test_buckets(base: Settings, older_than_s: float = 1800) -> None:
    """A killed test session cannot delete its temporary bucket, and each leftover bucket
    holds SeaweedFS volumes until writes fail ("Not enough data nodes"). Remove ff-test-*
    buckets older than 30 minutes; never any other bucket."""
    import datetime as dt

    try:
        client = S3ObjectStore.from_settings(base).client
        now = dt.datetime.now(dt.UTC)
        for b in client.list_buckets()["Buckets"]:
            if (
                b["Name"].startswith("ff-test-")
                and (now - b["CreationDate"]).total_seconds() > older_than_s
            ):
                stale = S3ObjectStore.from_settings(
                    base.model_copy(update={"s3_bucket": b["Name"]})
                )
                stale.delete_prefix("")
                client.delete_bucket(Bucket=b["Name"])
    except Exception:  # the store may be down; the bucket check below reports that
        pass


@pytest.fixture(scope="session")
def service_settings() -> Settings:
    base = Settings()
    try:
        with psycopg.connect(base.database_url, autocommit=True, connect_timeout=3) as admin:
            test_db = urlparse(base.database_url).path.lstrip("/") + "_test"
            admin.execute(f'DROP DATABASE IF EXISTS "{test_db}" WITH (FORCE)')
            admin.execute(f'CREATE DATABASE "{test_db}"')
    except psycopg.OperationalError as e:
        pytest.skip(f"Postgres unavailable ({e}); run: docker compose up -d postgres seaweedfs")
    settings = base.model_copy(
        update={
            "database_url": _with_db(base.database_url, test_db),
            "s3_bucket": f"ff-test-{uuid.uuid4().hex[:10]}",
            "vlm_provider": None,
            "vlm_model": None,
            "answer_provider": None,
            "answer_model": None,
            "answer_models": "",  # FF_ANSWER_MODELS in .env must not leak in
            "ui_allow_changes": True,
            # Tests set their own budgets; caps exported in the shell must not leak in.
            "vlm_max_calls_per_run": 150,
            "vlm_max_cost_per_run": None,
            "answer_max_calls_per_run": 150,
            "answer_max_cost_per_run": None,
            "answer_max_concurrent": 2,
            "local_only": False,
            "openai_api_key": None,
            "anthropic_api_key": None,
            "gemini_api_key": None,
        }
    )
    store = S3ObjectStore.from_settings(settings)
    _drop_stale_test_buckets(base)
    try:
        store.ensure_bucket()
    except Exception as e:
        pytest.skip(f"S3 store unavailable ({e}); run: docker compose up -d seaweedfs")
    with db.connect(settings.database_url) as conn:
        db.migrate(conn)
    yield settings
    store.delete_prefix("")
    store.client.delete_bucket(Bucket=settings.s3_bucket)


@pytest.fixture
def store(service_settings) -> S3ObjectStore:
    return S3ObjectStore.from_settings(service_settings)


@pytest.fixture
def conn(service_settings):
    with db.connect(service_settings.database_url) as c:
        yield c


@pytest.fixture
def clean(service_settings, store, conn):
    """Empty tables and bucket so content-addressed imports start fresh in every test."""
    conn.execute(
        "TRUNCATE answer_citations, answers, collection_documents, collections,"
        " embeddings_768, representation_evidence, representations, active_indexes,"
        " index_versions, element_annotations, annotation_results,"
        " element_links, elements, pages, artifacts, active_builds, builds,"
        " document_versions, ingest_requests, ingest_jobs, answer_models, documents CASCADE"
    )
    store.delete_prefix("")
    yield


@pytest.fixture(scope="session")
def bge():
    from figurefootnote.index.embedding import BgeEmbedder

    return BgeEmbedder.from_settings(Settings())


@pytest.fixture
def describer():
    from figurefootnote.enrich.describer import FakeDescriber

    return FakeDescriber()


@pytest.fixture
def indexer(service_settings, store, bge, describer):
    from figurefootnote.enrich.classifier import FakeFigureClassifier
    from figurefootnote.index.service import BuildIndexer

    return BuildIndexer(service_settings, store, bge, FakeFigureClassifier(), describer)


@pytest.fixture
def ingestor(service_settings, store, docling_parser, indexer, clean):
    from figurefootnote.ingest.pipeline import Ingestor

    return Ingestor(service_settings, store, docling_parser, indexer)
