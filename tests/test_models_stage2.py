"""Stage-2 local models at their pinned revisions (no services needed)."""

from __future__ import annotations

import numpy as np
import pypdfium2 as pdfium
import pytest
from huggingface_hub import try_to_load_from_cache

from figurefootnote.config import BGE_BASE_COMMIT, FIGURE_CLASSIFIER_COMMIT, Settings
from figurefootnote.enrich.classifier import EfficientNetFigureClassifier
from figurefootnote.pdf import png_bytes

pytestmark = pytest.mark.models


def test_models_resolve_to_pinned_commits():
    for repo, commit in (
        ("BAAI/bge-base-en-v1.5", BGE_BASE_COMMIT),
        ("docling-project/DocumentFigureClassifier-v2.5", FIGURE_CLASSIFIER_COMMIT),
    ):
        path = try_to_load_from_cache(repo, "config.json", revision=commit)
        assert isinstance(path, str) and f"/snapshots/{commit}/" in path


def test_bge_vectors_are_normalised_and_queries_get_the_instruction(bge):
    assert (bge.model, bge.revision, bge.dim) == ("BAAI/bge-base-en-v1.5", BGE_BASE_COMMIT, 768)
    p = bge.embed_passages(["Revenue by region in USD m.", "A cat on a mat."])
    assert p.shape == (2, 768) and np.allclose(np.linalg.norm(p, axis=1), 1.0, atol=1e-5)
    q = bge.embed_query("regional revenue")
    manual = bge.embed_passages([bge.query_instruction + "regional revenue"])[0]
    assert np.allclose(q, manual, atol=1e-6)
    assert float(p[0] @ q) > float(p[1] @ q)
    assert bge.tokenizer.count("hello world") == 2


def test_figure_classifier_labels_the_fixture_chart(pdfs):
    pdf = pdfium.PdfDocument(str(pdfs["report"]))
    img = pdf[1].render(scale=144 / 72).to_pil()
    s = 144 / 72  # chart bbox from the stage-1 report, in points
    crop = img.crop((int(65.3 * s), int(177.3 * s), int(441.5 * s), int(377.1 * s)))
    out = EfficientNetFigureClassifier.from_settings(Settings()).classify(png_bytes(crop))
    assert out["label"] == "bar_chart" and out["confidence"] > 0.5
    assert len(out["top"]) == 3
