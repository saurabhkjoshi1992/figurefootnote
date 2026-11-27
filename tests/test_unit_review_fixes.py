"""Unit tests for fixes found in the stage-1 code review."""

import pytest
from pydantic import SecretStr

from figurefootnote.config import Settings
from figurefootnote.ingest.fetch import FetchError, name_hint, slugify, validate_document_key
from figurefootnote.parsing.relations import CAPTION_RE
from figurefootnote.storage import MemoryObjectStore, ObjectMissing

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("1706.03762v7", "1706.03762v7"),  # Path.stem would give "1706"
        ("1706.01234", "1706.01234"),
        ("Annual Report.PDF", "annual-report"),
        ("v2.1.final.pdf", "v2.1.final"),
    ],
)
def test_default_key_keeps_dotted_names(name, key):
    assert slugify(name_hint(name), "x") == key


def test_document_key_validation():
    assert validate_document_key("annual-report_2024.v2") == "annual-report_2024.v2"
    for bad in ("My Doc", "-leading", "UPPER", "", "x" * 129):
        with pytest.raises(FetchError, match="invalid --document-key"):
            validate_document_key(bad)


@pytest.mark.parametrize(
    "text", ["Graphic designers prefer serif fonts.", "Chart a new course for growth."]
)
def test_caption_rule_ignores_ordinary_sentences(text):
    assert not CAPTION_RE.match(text)


@pytest.mark.parametrize("text", ["Table 3b: x", "Fig. IV. x", "FIGURE 2.—Notation", "Exhibit A"])
def test_caption_rule_still_matches_labels(text):
    assert CAPTION_RE.match(text)


def test_provider_keys_are_secret_and_respect_local_only():
    s = Settings(openai_api_key="sk-test-123", anthropic_api_key="sk-ant-test-456")
    dumped = repr(s) + str(s.model_dump())
    assert "sk-test-123" not in dumped and "sk-ant-test-456" not in dumped
    assert isinstance(s.key_for("openai"), SecretStr)
    assert s.key_for("openai").get_secret_value() == "sk-test-123"
    assert s.key_for("gemini") is None  # not set
    assert s.key_for("ollama") is None  # local provider: no key
    local = Settings(openai_api_key="sk-test-123", local_only=True)
    assert local.key_for("openai") is None


def test_empty_env_values_mean_unset(monkeypatch):
    monkeypatch.setenv("FF_VLM_PROVIDER", "")
    monkeypatch.setenv("FF_OPENAI_API_KEY", "")
    s = Settings(_env_file=None)
    assert s.vlm_provider is None and s.openai_api_key is None


def test_store_open_raises_before_streaming():
    store = MemoryObjectStore()
    with pytest.raises(ObjectMissing):
        store.open("nope")
    store.put("k", b"abcdef", "text/plain")
    assert b"".join(store.open("k", chunk_size=4)) == b"abcdef"
