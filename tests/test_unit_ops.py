"""Stage 5, part D/E: pinned-model verification and the library manifest."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from figurefootnote import ops
from figurefootnote.config import TABLE_MODEL_COMMIT, TABLE_MODEL_REF, Settings

pytestmark = pytest.mark.unit


def _fake_cache(root: Path, settings: Settings, tag_commit: str = TABLE_MODEL_COMMIT) -> None:
    for pin in ops.required_models(settings):
        d = root / ("models--" + pin.repo.replace("/", "--"))
        snap = d / "snapshots" / pin.commit
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")
        (snap / "model.safetensors").write_bytes(b"weights")
        if pin.revision != pin.commit:
            (d / "refs").mkdir()
            (d / "refs" / pin.revision).write_text(tag_commit)


def test_verify_models_checks_commits_and_that_tags_have_not_moved(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    s = Settings(_env_file=None)
    assert not any(m["ok"] for m in ops.verify_models(s).values())  # empty cache
    _fake_cache(tmp_path, s)
    res = ops.verify_models(s)
    assert all(m["ok"] for m in res.values()) and len(res) == 4
    assert list(ops.verify_models(s, need=("api",))) == [s.embedding_model]
    bge = tmp_path / ("models--" + s.embedding_model.replace("/", "--")) / "snapshots"
    (bge / s.embedding_revision / "model.safetensors").unlink()  # an interrupted download
    assert "weights missing" in ops.verify_models(s)[s.embedding_model]["detail"]

    moved = tmp_path / "moved"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(moved))
    _fake_cache(moved, s, tag_commit="0" * 40)
    table = ops.verify_models(s)["docling-project/docling-models"]
    assert not table["ok"] and f"tag {TABLE_MODEL_REF} -> {'0' * 40}" in table["detail"]


def _fetch_library_module():
    path = Path(__file__).parent.parent / "scripts" / "fetch_library.py"
    spec = importlib.util.spec_from_file_location("fetch_library", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_library_refuses_a_sha256_mismatch_and_pins_unpinned(tmp_path, monkeypatch, capsys):
    mod = _fetch_library_module()
    manifest = tmp_path / "library.json"
    doc = {
        "key": "report",
        "path": "data/fixtures/report.pdf",
        "source": {"generated": "tests/fixtures/make_fixtures.py", "file": "report.pdf"},
    }
    manifest.write_text(json.dumps({"documents": [dict(doc, sha256="0" * 64)]}))
    monkeypatch.setattr(mod, "MANIFEST", manifest)
    assert mod.main(["--root", str(tmp_path)]) == 2
    assert not (tmp_path / doc["path"]).exists()  # the mismatching file is not kept
    manifest.write_text(json.dumps({"documents": [dict(doc, sha256=None)]}))
    assert mod.main(["--root", str(tmp_path)]) == 0
    assert "UNPINNED report: sha256" in capsys.readouterr().out
