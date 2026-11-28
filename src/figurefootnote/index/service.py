"""Enrich + index one build: the stage-2 steps that run before activation.

    validated build ─► enrich figures ─► chunk ─► embed ─► validate index ─► (activation)

`BuildIndexer.prepare` returns a ready index version or reports why there is none. The
caller (ingest, reindex, enrich) decides what to activate.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import psycopg

from figurefootnote.enrich.classifier import EfficientNetFigureClassifier, FigureClassifier
from figurefootnote.enrich.describer import CallBudget, VisionDescriber, describer_from_settings
from figurefootnote.enrich.enrich import enrich_build
from figurefootnote.index.builder import IndexResult, build_index
from figurefootnote.index.embedding import BgeEmbedder, Embedder
from figurefootnote.storage import ObjectStore


@dataclass
class PrepareResult:
    index: IndexResult
    enrichment: dict | None

    @property
    def ok(self) -> bool:
        return self.index.ok


class BuildIndexer:
    def __init__(
        self,
        settings,
        store: ObjectStore,
        embedder: Embedder,
        classifier: FigureClassifier | None,
        describer: VisionDescriber | None,
    ) -> None:
        self.settings, self.store = settings, store
        self.embedder, self.classifier, self.describer = embedder, classifier, describer

    @classmethod
    def from_settings(cls, settings, store: ObjectStore) -> BuildIndexer:
        return cls(
            settings,
            store,
            BgeEmbedder.from_settings(settings),
            EfficientNetFigureClassifier.from_settings(settings),
            describer_from_settings(settings),
        )

    def enrich(
        self,
        conn: psycopg.Connection,
        build_id: UUID,
        *,
        budget: CallBudget | None = None,
        only_missing: bool = False,
    ) -> dict:
        return enrich_build(
            conn,
            self.store,
            build_id,
            settings=self.settings,
            classifier=self.classifier,
            describer=self.describer,
            budget=budget,
            only_missing=only_missing,
        ).as_dict()

    def index(self, conn: psycopg.Connection, build_id: UUID) -> IndexResult:
        return build_index(conn, build_id, self.embedder, self.settings)

    def prepare(
        self, conn: psycopg.Connection, build_id: UUID, *, budget: CallBudget | None = None
    ) -> PrepareResult:
        enrichment = self.enrich(conn, build_id, budget=budget)
        return PrepareResult(self.index(conn, build_id), enrichment)
