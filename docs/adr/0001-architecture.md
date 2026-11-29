# ADR 0001: Architecture for figurefootnote

- Status: accepted (stages 1–3 and 5 implemented; stage 4's local backends deferred)
- Date: 2026-11-27, updated 2026-11-28 for stage 2 and 2026-11-29 for stage 3

## Context

figurefootnote is a general-purpose multimodal RAG application over ordinary PDFs: reports, manuals, papers and scans. Every answer must point back to the page or region that supports it. Three things follow from that:

- Extraction has to preserve evidence, not just text.
- Rebuilding an index must never break what users are reading.
- The answer provider must be swappable without re-indexing.

The code has to stay framework-light and explainable. The first deployment is one API process with a shared, read-only demo library.

## Decisions

### 1. One Python package, three entry points

The package `figurefootnote` exposes:

- an offline ingestion CLI;
- an evaluation CLI (stage 2);
- a FastAPI app.

Shared code covers config, the DB, storage and parsing models. Ingestion runs offline, in its own process and on CPU, so it never competes with serving or with a GPU.

### 2. PostgreSQL + pgvector as the system of record

Postgres owns all metadata, the active-build and active-index pointers, full-text search and text embeddings (stage 2). One transactional store means a build and its index are activated together, by swapping two pointer rows in one transaction, and lexical and dense retrieval can never point at different builds.

Dense search is **exact by default** (stage 2): the active index versions' vectors are selected through a btree on `index_version_id` and sorted by distance, at about 8 ms per library-wide query on the current library. An HNSW index exists and can be used (`FF_DENSE_SEARCH=hnsw`), but stage 2 measured it losing recall once several index versions (with identical vectors from reindexes) share one graph (`docs/reports/stage-2.md` §6.3). A dedicated vector DB (Qdrant) stays a stage-6 experiment, justified only if measured retrieval misses or latency require it.

Image: `pgvector/pgvector:0.8.7-pg17-bookworm`.

### 3. SeaweedFS for objects (kept, with justification)

SeaweedFS (`chrislusf/seaweedfs:4.55`, Apache-2.0) runs as a single container (`server -s3`). It stores:

- source PDFs, content-addressed by sha256;
- page renders and crops;
- versioned parser output and build manifests.

Alternatives considered:

- **MinIO**: its community edition went into maintenance mode and stopped publishing free images and binaries in 2025, which is a supply risk for a reproducible stack.
- **Garage**: needs cluster-layout bootstrapping even for one node.
- **RustFS**: still young.
- **A plain filesystem**: would not match the S3 deployment target.

Access goes through a ~6-method `ObjectStore` protocol (boto3, path-style), so the backend can be swapped with a config change. Objects are never served directly. The API proxies them by artifact ID, so the store stays internal.

### 4. Docling for layout-aware parsing; pypdfium2 for pixels and the text layer

Docling 2.154.0 is pinned exactly, and so is its layout model: Docling's default revision for it is the moving ref `main`, so `FF_LAYOUT_MODEL_REVISION` pins a commit. Every build records the component versions (docling, docling-core, docling-ibm-models, docling-parse, rapidocr, onnxruntime, pypdfium2), the pipeline options, and a fingerprint of both. Features were verified against the pinned version (see `parsing/docling_parser.py`):

- bbox origin;
- rotated-page space;
- table cell header flags;
- picture child texts;
- per-page errors;
- OCR mode and cell `from_ocr` flags.

pypdfium2 renders every page ourselves, at a configured DPI, so vector-drawn figures are always visible pixels. It also extracts the PDF's own text layer, which is kept even when Docling fails.

### 5. OCR only where needed, with an explicit engine

Docling's default OCR mode (`pdf_aware_layout_regions`) OCRs only layout regions without PDF text cells. Docling's "auto" engine choice depends on what happens to be installed, so we configure **RapidOCR on onnxruntime** explicitly and record it per build. OCR attribution is kept per page (OCR vs text-layer cell counts) and per element (`extraction_method` ends in `+ocr` or `+pdf_text`).

### 6. Coordinates

Every bbox is stored in **PDF points, top-left origin, in displayed page space** (after `/Rotate`). This is the space of our renders and of Docling's output for rotated pages, which was verified with a landscape-in-portrait fixture.

Pages keep:

- the raw `/Rotate` value;
- the unrotated MediaBox;
- the displayed size;
- the convention name (`coord_space`).

If the parser's page size disagrees with pdfium's, bboxes are scaled and the page records why.

### 7. Data model: evidence first, derived later

```
documents ─< document_versions (sha256, source object) ─< builds ─< pages ─< elements
                                                           │                  └─ element_links
                                                           ├─< artifacts
                                                           ├─< element_annotations >─ annotation_results  (stage 2; cache, no build)
                                                           └─< index_versions ─< representations ─< representation_evidence >─ elements
                                                                               └< embeddings_768
active_builds:  document_id → build_id          the pointers readers follow,
active_indexes: document_id → index_version_id  swapped together
ingest_requests: audit of every import attempt
collections ─< collection_documents >─ documents                 (stage 3; a scope)
answers ─< answer_citations   (stage 3; evidence package and pinned versions in jsonb)
```

- **Evidence** consists of pages, elements and artifacts. Each element is one parser item × one region and stores:
  - kind, plus the parser's own label;
  - bbox;
  - verbatim text;
  - structured payload (table cells with header flags; text printed inside figures);
  - extraction method;
  - crop status.

  The parser revision lives on the build.
- **Derived values** (stage 2) live in separate tables and record their method and model revision. Chunks (`representations`) and embeddings belong to an index version of one build. Figure classifications, descriptions and chart data are stored once per crop in the build-independent cache `annotation_results` (keyed by the crop's sha256 and the model identity), and attached to each build's elements through `element_annotations`. Garbage collection never deletes the cache. Generated descriptions are never stored as evidence.

### 8. Builds are staged, validated and atomically activated

A build writes its rows under a fresh `build_id`, which no reader follows until activation.

- **Document identity.** Bytes are identified by sha256. An explicit `--document-key` means "a new version of that document". A key derived from the file name never attaches to an existing document; it gets a hash suffix instead, because names like `main.pdf` collide across unrelated PDFs.
- **Validation** checks structural invariants before activation:
  - every page rendered;
  - bboxes inside their pages, with an upper limit on how many may be dropped;
  - crops stored or explicitly falling back to the page;
  - parser output stored.
- **Activation** is one transaction holding the document row lock:
  1. Only the document's newest version is auto-activated. A build of an older version ends `ready` and needs an explicit `builds activate`.
  2. A regression gate compares degradation rates (failed pages, dropped bboxes, visual fallbacks) with the build being replaced. Because it runs under the lock, the baseline is never stale.
  3. The pointer `active_builds.build_id` is swapped and both statuses are updated.
- **Re-imports** of known bytes are no-ops. With the same pipeline fingerprint they are logged as `duplicate`; with a different one, as `stale_pipeline`, with a hint to `--rebuild`. Bad input is logged as `rejected`.
- **Failed builds** never touch the pointer.
- **Crashed builds** are detected without timeouts. The owner holds a session advisory lock on its build ID, so `builds reap` marks a staging build `abandoned` exactly when that lock is free. Since stage 2 the same applies to staging index versions (lock per index version).
- **Since stage 2, a build is activated only together with a validated index version** (enrich → chunk → embed → validate index → one transaction swapping `active_builds` and `active_indexes`). Rolling back to a build without a usable index is refused.
- **Superseded builds** stay available for pinned requests and rollback.

### 9. Secrets and provider keys

Provider API keys go in `.env`, which is gitignored:
- `FF_OPENAI_API_KEY`, `FF_ANTHROPIC_API_KEY`, `FF_GEMINI_API_KEY` (from stage 2 on);
- the per-stage provider and model are chosen by name (`FF_VLM_PROVIDER`, `FF_ANSWER_PROVIDER`).

They are loaded as `SecretStr`, so they never appear in logs, `repr` or CLI output. Compose passes `.env` to the app containers via `env_file`. Keys are never written into `compose.yaml`, the Dockerfile or the image; production injects the same variables from a secret store. `FF_LOCAL_ONLY=true` disables every hosted provider, even if a key is present.

### 10. API: one process, read-only, pinned per request

- Each request resolves the build ID once, then scopes every query to it.
- DB connections are pooled and read-only (`default_transaction_read_only=on`), and released before any object streaming.
- **Since stage 3, one exception:** a separate small write pool (at most 2 connections) used only by `answer/repository.py` to INSERT into `answers` and `answer_citations`. Every other API connection stays read-only. A dedicated DB role limited to those two tables is still pending.
- **Since 0.2.0, a second exception:** an admin pool of one writable connection for library changes made in the browser: queueing an upload (`ingest_jobs`), cancelling, retrying or dismissing a job, deleting a document (`repository.delete_document`, the same code as the CLI), and adding or removing an offered answer model (`answer_models`, see below). `FF_UI_ALLOW_CHANGES=false` turns these off; every change also needs a same-origin request.
- Handlers are sync functions in FastAPI's threadpool, so blocking I/O stays off the event loop.
- Limits (pool size) are per process.

### 10a. Browser uploads: a queue table and a separate worker (0.2.0)

- **Why a separate process:** ingestion runs Docling (several GB of RAM, every core, up to ~15 min for a long scan). In the web process it would slow every search and die with each restart. `figurefootnote worker` (the Compose `worker` service) runs the same `Ingestor` as the CLI.
- **Offered answer models are an allowlist**: the configured default, `FF_ANSWER_MODELS`, and rows of `answer_models` added on `/models`. A request for anything else is a 400, so the browser can never pick an arbitrary model. Rows only name a model; keys stay in `.env`, so a model added in the UI is usable only where its provider's key is configured.
- **The queue is a table**, `ingest_jobs`, claimed with `SELECT … FOR UPDATE SKIP LOCKED`: no broker to run, and several workers could share it. The upload itself goes to the object store (`uploads/{job}.pdf`), so the API and the worker share no volume. A failed job keeps its upload so it can be retried; a finished one deletes it.
- **Upload without multipart:** the browser sends the file as the raw `PUT` body, which needs no extra dependency and gives a real upload progress bar.
- **Progress** is reported from inside the pipeline through `figurefootnote/progress.py` (a context variable, a no-op unless someone listens): parse (no count: Docling parses in one call), pages, figures, descriptions, embedding, activate. The worker writes it to the job row on its own connection, at most once a second per phase; a heartbeat thread keeps it fresh during the parse. The parse estimate shown is the median parse time per page of this installation's earlier builds, labelled as an estimate. A worker that dies leaves a stale heartbeat, and the next worker marks the job `interrupted`; SIGTERM marks it at once.

### 11. Stages 2–3 (implemented) and later stages (planned)

- **Embeddings** (implemented): local BGE text embeddings (`bge-base-en-v1.5`, pinned by commit), batched after enrichment and chunking.
  - What gets embedded: prose chunks, header-aware table row groups, page text, and figure cards (caption, class, printed text, generated description).
  - Each index version records the chunker version, model and revision, and belongs to one build. Queries use the matching query encoder.
  - Changing the answer provider never re-indexes.
- **Retrieval** (implemented): lexical (FTS, OR of the question's terms) and dense (exact by default) results merged with RRF, grouped by evidence ID, with context expansion under text and image budgets.
- **Description cache keyed on context** (stage 3, implemented): a figure description is reused only for the same crop, model, prompt version and context (caption, nearest heading, printed text; not the page number). When the context changed and no call can be made, the previous description stays attached as `ok_stale_context`, marked in figure cards, answer context and the inspector.
- **Answer service** (stage 3, implemented for OpenAI and a deterministic fake; Anthropic and Gemini since 0.2.0; vLLM and Ollama are stage 4): one contract (`AnswerProvider.answer(request, budget, repair)`), a strict output schema, and deterministic validation of every citation, quote and number against the evidence package that was sent. One repair request on hard errors. Local-only mode or a missing key gives `policy_blocked` with no outbound call. The OpenAI transport (retries, call budget, NUL stripping) is shared with the describer in `providers/`.
- **Provider registry** (stage 5, part A, implemented): `providers/registry.py` lists each backend's profile (hosted or local, image support, image and evidence limits) and the factories for its answer and description adapters. A profile can only tighten the FF_* limits; a text-only backend gets text-only evidence packages. Adding vLLM or Ollama is one adapter class plus one `register(...)` call; a test registers a fake local backend and runs it through `ask`, the API, `eval answers` and enrichment in local-only mode with no other change.
- **More answer providers and the model picker** (0.2.0): Anthropic (Messages API, structured outputs, `anthropic-version: 2026-10-21`, server-side refusal fallback where the model supports it) and Gemini (`generateContent` with `responseJsonSchema`) are plain-httpx adapters that send the same prompt, evidence and schema as the OpenAI one, through the same validator. The retry, budget and deadline loop moved to `providers/http_json.py`, shared by all three; the OpenAI request bodies are unchanged. `/ask` may pick a model only from `FF_ANSWER_MODELS` (the default `FF_ANSWER_MODEL` first), so a browser cannot request an arbitrary model; adapters are built on first use and kept. Admission and the daily cap are already per backend. Only the default model is evaluated.
- **Concurrency** (stage 5, part B, implemented; streaming deferred with the local adapters): per-backend admission control (`providers/admission.py`) with a bounded number in flight, a bounded wait queue with a deadline, and 429 + `Retry-After` beyond it (503 only when answers are disabled). The `/api/answers` handler watches for client disconnects, so a client that leaves while queued or during retrieval never causes a provider call; a call already started completes and is stored, since it is paid. A per-answer deadline bounds the provider's attempts and retry waits. An optional daily cap on the API's provider calls is counted from the `answers` table, so it holds across restarts and API processes.
- **Answer storage** (stage 3, implemented): answers are derived records. Each stores the question, scope, the pinned build and index version per document, the evidence package exactly as sent (text hashes and artifact IDs, not image bytes), the provider, model and prompt version, the full validation report, usage and latency. Valid citations are rows in `answer_citations`; their `element_id` is set NULL if a build is garbage-collected, and the pinned build ID plus page and bbox keep the link meaningful while the build exists. Completed eval answers are cached on (question, evidence, provider, model, prompt, settings).
- **Operations and release** (stage 5, implemented): `/readyz` and `figurefootnote doctor` share one readiness check (database, migrations, object store, indexes, pinned models). Models are fetched once by commit (`models fetch`) and containers run with `HF_HUB_OFFLINE=1`; Docling's tag-addressed table model is checked against the commit it resolved to. Third-party images are pinned by digest. Backups are a pg_dump plus a sha256-manifested bucket mirror, proven by a restore drill into a separate Compose project. The eval answer cache is keyed on evidence *content* (no database IDs), so the shipped caches let a fresh install reproduce the measured metrics with 0 model calls (`scripts/reproduce.sh`).
- **Direct page-image embeddings**: a later, measured experiment only.

## Consequences

- One Postgres and one object store to operate, and no ORM or migration framework. Migrations are numbered SQL files applied by a ~40-line runner under an advisory lock.
- Parser upgrades are routine: bump the pin, the fingerprint changes, then `ingest --rebuild`. The validation gate protects the active build.
- Heuristic caption and footnote links are English-label based and marked `heuristic.*`. Unlinked captions are still stored as evidence.
- CPU-only parsing is slow for long documents. Stage 1 makes no throughput claims.
- torch and torchvision are declared as direct dependencies, sourced from the PyTorch CPU index on Linux. PyPI torch 2.15 pulls CUDA wheels even on aarch64, and the CPU index cut the image from 21.2 GB to 4.78 GB (measured). GPU serving in stage 4 runs in separate vLLM/Ollama processes, not in this package.
