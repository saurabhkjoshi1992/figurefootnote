# Stage plan

Each stage ends with executed checks and a report in `docs/reports/`. Claims of accuracy, throughput, concurrency or hardware support are made only from measurements taken in that stage.

| # | Stage | Delivers | Exit checks |
|---|-------|----------|-------------|
| 1 | **General PDF ingestion and inspectable evidence** (done, [report](reports/stage-1.md)) | Fetch path/URL with sha256; Compose (Postgres+pgvector, SeaweedFS); SQL migrations; Docling parsing with OCR where needed; versioned pages, elements, links, artifacts (renders, crops, parser JSON); staged → validated → atomic activation; duplicate-safe imports; reaper for killed builds; page inspector UI/API | unit + model + integration tests on generated fixtures (table, vector chart, rotated page, scanned page); duplicate counts; failed/killed rebuild keeps the previous build; real-PDF smoke with observed failures |
| 2 | **Visual enrichment, local embeddings, baseline retrieval eval** (done, [plan](stage-2-plan.md), [report](reports/stage-2.md)) | Figure labels/descriptions and chart data as *derived* records (printed vs estimated vs unknown); chunking (prose, header-aware table row groups, page text, visual descriptions); batched BGE embeddings with model revision + build ID; FTS; RRF hybrid retrieval grouped by evidence ID; evaluation CLI reading held-in questions from `eval/` | retrieval recall@k / MRR on a labelled dev set; per-kind breakdown |
| 3 | **Cited multimodal answers + evidence UI (one hosted provider)** (done, [plan](stage-3-plan.md), [report](reports/stage-3.md)) | Answer-service contract; context packing under text/image budgets; citation validation against supplied evidence IDs; answer status; page/region links in UI; collections | citation validity rate; answer status distribution on dev set |
| 4 | vLLM / Ollama profiles, bounded concurrency, streaming, load tests (**local adapters and streaming deferred until a GPU host exists**; the provider registry and capability profiles they plug into, and the provider-agnostic admission control, are built in stage 5: [plan](stage-5-plan.md)) | Adapters + capability profiles + smoke tests; local-only mode; per-backend active+waiting bounds, queue deadlines, 429 + Retry-After, timeouts, disconnect handling, streamed-token accounting; CPU work off the event loop | load tests for text and image requests separately, with measured hardware |
| 5 | **Held-out evaluation, operational checks, reproducible release** (implemented, [plan](stage-5-plan.md), [report](reports/stage-5.md), [release notes](releases/0.1.0.md); the held-out run awaits owner review) | Held-out eval run; health/readiness; backups; pinned images and lockfile; release notes | reproducible `compose up` + eval from a clean checkout |
| 6 | Optional: Qdrant / direct page-image retrieval | Only if stage-2/5 misses justify it | A/B against the baseline on the same eval |

## Stage 1 task list

1. ADR and this plan.
2. `pyproject` (uv, Python 3.12, Ruff, pytest markers) and Compose with pinned images.
3. Migration `0001_core.sql` and its runner.
4. `ObjectStore` (S3 + in-memory).
5. PDF primitives (geometry, render, text layer, crops).
6. Docling adapter, verified against the pinned version, plus generic caption/footnote linking.
7. Ingestor: fetch → version → staged build → validate → activate; duplicate no-op; failure handling.
8. CLI: `migrate`, `ingest`, `builds list|activate|reap --gc`, `inspect`, `serve`.
9. Inspection UI and JSON API, plus artifact proxy.
10. Deterministic fixtures and tests; real-PDF smoke; stage report.
