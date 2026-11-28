"""Figure-type classification on stored crop PNGs (local, CPU).

Runs docling-project/DocumentFigureClassifier-v2.5 (an EfficientNet image classifier)
directly through transformers, outside the Docling conversion: turning on Docling's
`do_picture_classification` would change the evidence pipeline fingerprint and force a
re-parse of every document. Here the result is a derived, cacheable record.
"""

from __future__ import annotations

import io
import threading
from typing import Protocol


class FigureClassifier(Protocol):
    provider: str
    model: str
    model_revision: str

    def classify(self, png: bytes) -> dict: ...  # {"label", "confidence", "top": [...]}


class EfficientNetFigureClassifier:
    provider = "local"

    def __init__(self, model: str, revision: str) -> None:
        self.model, self.model_revision = model, revision
        self._lock = threading.Lock()
        self._proc = None
        self._net = None

    @classmethod
    def from_settings(cls, settings) -> EfficientNetFigureClassifier:
        return cls(settings.figure_classifier_model, settings.figure_classifier_revision)

    def _load(self) -> None:
        with self._lock:
            if self._net is not None:
                return
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self._proc = AutoImageProcessor.from_pretrained(
                self.model, revision=self.model_revision
            )
            net = AutoModelForImageClassification.from_pretrained(
                self.model, revision=self.model_revision
            )
            net.eval()
            self._net = net

    def classify(self, png: bytes) -> dict:
        import torch
        from PIL import Image

        self._load()
        img = Image.open(io.BytesIO(png)).convert("RGB")
        inputs = self._proc(images=img, return_tensors="pt")
        with torch.inference_mode():
            probs = self._net(**inputs).logits.softmax(-1)[0]
        top = torch.topk(probs, k=min(3, probs.numel()))
        labels = self._net.config.id2label
        ranked = [
            {"label": labels[int(i)], "confidence": round(float(p), 4)}
            for p, i in zip(top.values, top.indices, strict=True)
        ]
        return {"label": ranked[0]["label"], "confidence": ranked[0]["confidence"], "top": ranked}


class FakeFigureClassifier:
    """Deterministic stand-in for tests: always returns the configured label."""

    provider, model, model_revision = "fake", "fake-classifier", "1"

    def __init__(self, label: str = "bar_chart") -> None:
        self.label = label
        self.calls = 0

    def classify(self, png: bytes) -> dict:
        self.calls += 1
        return {
            "label": self.label,
            "confidence": 1.0,
            "top": [{"label": self.label, "confidence": 1.0}],
        }
