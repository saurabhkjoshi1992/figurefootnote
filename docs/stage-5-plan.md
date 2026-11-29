# Stage 5 plan: held-out evaluation, operational checks, reproducible release

Status: approved 2026-11-29. **Part A implemented 2026-11-29** (verified: 193 tests pass; a 0-call `eval answers` re-run on dev gave 53 cache hits and identical metrics, so nothing observable changed for OpenAI). **Part B implemented 2026-11-29** (admission control, request deadline, disconnect handling, load test; plus an optional daily call cap for the API, `FF_ANSWER_MAX_CALLS_PER_DAY`, added to close the spending gap raised in the API-usage review; off by default, pending the owner's decision on a value). **Parts C–E implemented 2026-11-29**; the official held-out run waits for the owner's review of `eval/held_out.jsonl` (see docs/reports/stage-5.md).

Implementation note on A: the profile field for the text limit is `max_evidence_tokens` (evidence text per request) rather than a model context size, and `default_max_concurrent` was left out: per-backend concurrency belongs to part B.

## Context

The roadmap (`docs/stage-plan.md`) has:
- **Stage 4:** vLLM/Ollama adapters, plus provider-agnostic robustness (bounded queues, deadlines, 429 + Retry-After, disconnect handling, streaming, load tests).
- **Stage 5:** a held-out eval run, health/readiness, backups, pinned images and lockfile, release notes. Its exit check is a reproducible `compose up` plus eval from a clean checkout.

The owner's decisions (2026-11-29):
- **Stage 4's local adapters are deferred until a GPU instance exists.** Everything built now must let them plug in later without breaking anything.
- **Held-out questions:** I draft about 30, and the owner reviews them.
- **Documents:** the current library plus 1–2 new public PDFs (downloads approved in principle; exact URLs are confirmed before downloading).
- **Models:** a prefetch command, with containers running offline.

Stage 3 left three things that must land *before* the held-out run, because the held-out set measures the final system once:
1. elided-quote validation;
2. a content-addressed evidence hash (needed for reproducibility, see E);
3. owner review of u001–u008 and of the key facts.

## Order of work (freeze first, then measure)

1. **Part A + B + validator/evidence-hash changes.** These change the system. Re-run the dev answer eval once (paid, about 53 calls) as the new baseline.
2. **Library manifest, plus download, ingest and enrich the new PDFs** (enrichment: at most 150 `gpt-5.4-mini` calls).
3. **Draft the held-out set,** then owner review. The system is never run on these questions before they are frozen.
4. **Ops (D) and the reproducible release (E),** including the clean-checkout run.
5. **The official held-out run, once** (`eval retrieval` + `eval answers --allow-held-out`). After that, no tuning against it.
6. **Report, docs, independent review agent, fixes.**

---

## A. Adapter-ready provider layer (stage-4 deferral, no local adapters)

Goal: adding vLLM/Ollama later means writing one class plus one profile entry. No change to the service, API, eval or policy.

- **New `src/figurefootnote/providers/registry.py`.**
  - A `ProviderProfile` dataclass: `name`, `hosted`, `supports_images`, `max_images`, `max_image_px`, `context_tokens`, `default_max_concurrent`.
  - `answer_factories` and `describer_factories` (dicts: name → factory(settings, client) → adapter).
  - `profile(name)`.
  - Registered now: `openai`.
  - Unregistered names (`vllm`, `ollama`, `anthropic`, `gemini`) raise one clear error: "not implemented yet (stage 4: needs a GPU host)".
- **Replace** the hard-coded `!= "openai"` checks in `answer/providers.py:answer_provider_from_settings` and `enrich/describer.py:describer_from_settings` with registry lookups.
- **Policy** (`providers/policy.py:blocked`) keeps using `adapter.hosted`. Local adapters are allowed in `FF_LOCAL_ONLY` mode, already by construction: `key_for` only withholds hosted keys.
- **Packing** (`answer/package.py`) reads the image cap and image size from the provider profile when set, falling back to `FF_CONTEXT_IMAGES` / `FF_ANSWER_IMAGE_MAX_PX`. A small local model with no image input then gets text-only packages without special cases. The `supports_images=False` path already exists in `answer/service.py`.
- **The concurrency limit is keyed per backend name** (see B), so a local backend can get its own pool later.
- **Test:** a fake "local" adapter registered only in the test proves it works through `ask`, the API and `eval answers` with no other code change, and that `local_only` does not block it.

## B. Admission control (the provider-agnostic part of stage 4)

Replaces today's instant 503 in `api/app.py` (`answer_slots` / `answer_limit`).

- **`src/figurefootnote/providers/admission.py`:** a per-backend `Admission` object with
  - `max_active` (`FF_ANSWER_MAX_CONCURRENT`);
  - `max_waiting` (new, `FF_ANSWER_MAX_WAITING`, default 4);
  - a queue deadline (`FF_ANSWER_QUEUE_TIMEOUT_S`, default 10);
  - built on `threading.Condition`, with counters exposed for `/readyz`.
- **Outcomes:**
  - waiting queue full, or deadline reached → **429 with `Retry-After`** (seconds derived from the observed median answer latency, clamped to 1–30);
  - `503` is reserved for "not ready" (D).
- **Disconnects:** the `/api/answers` handler becomes `async`. It waits for a slot in the threadpool and checks `request.is_disconnected()` before the provider call starts. A disconnected client never causes a paid call. Once a call has started, it completes and is stored, since it is already paid; this is documented.
- **Deadline:** an overall deadline (`FF_ANSWER_DEADLINE_S`) caps the provider's attempts × timeout, recorded as a `provider_error: deadline`.
- **Streaming: not built** (deferred with local adapters). The contract stays non-streaming.
- **Load test (`scripts/loadtest.py`, free, no provider calls):**
  - starts `create_app` in-process under uvicorn with a fake provider that sleeps for a fixed or random latency;
  - drives concurrency 1/2/4/8/16 with httpx;
  - records p50/p95/max latency, 200/429 counts, queue waits, and whether a 429 carries `Retry-After`;
  - a second pass loads `/api/search` (CPU-bound BGE query encoding) on its own;
  - records host facts (CPU count, arch, no GPU) next to the numbers. These are measurements of this host only.
- **Tests:**
  - a full queue gives 429 with `Retry-After`;
  - a deadline gives 429;
  - a disconnect while queued gives no provider call;
  - slots are released on every path;
  - limits are per backend.

## C. Held-out evaluation

- **Library manifest, `eval/library.json` (committed).** For each document:
  - key, source URL, sha256, byte size, licence note;
  - how derived files are made: `naca-1135-image-only-p1-4` via `scripts/make_image_only.py`; `report` and `inspection-notice` via `tests/fixtures/make_fixtures.py`.
- **`scripts/fetch_library.py`** downloads into `data/`, refuses a sha256 mismatch, then rebuilds the derived files.
- **New documents (1–2), to confirm before downloading.** Candidates:
  - a born-digital arXiv paper with tables and plots, e.g. ResNet `1512.03385v1`;
  - a public-domain scanned technical report with charts (NASA NTRS or NIST).

  I show the exact URL and size first. Ingest and enrich are capped at 150 describer calls.
- **`eval/held_out.jsonl`, about 30 questions** (`split: held_out`, `reviewed: false`, the same schema as dev):
  - about 12 on the new documents;
  - about 12 new (non-paraphrased) questions on the current library;
  - about 6 unanswerable, including 1–2 false-premise questions marked as such;
  - kinds mixed: text, table, figure, scan;
  - each has gold boxes and key facts.
- **Drafting protocol** (prevents leakage):
  - gold boxes come from the PDF itself (pypdfium2 text layer and page renders via `src/figurefootnote/pdf.py`), not from search results;
  - no system run on these questions before the freeze;
  - the file's sha256 is recorded in the report at freeze time.
- **The loader already refuses held-out questions** without `--allow-held-out` (`evaluation.py:load_dataset`). Add `--allow-held-out` to `eval answers` (it is plumbed into `answer/evaluation.run` but must be checked), and record the split in `metrics.json`.
- **The official run happens once,** after owner review. The report gives held-out and dev side by side, with per-kind breakdowns. Any later system change is reported as "post-held-out", without re-tuning.

## D. Operational checks

- **Readiness.**
  - `/healthz` stays as the liveness check (process up).
  - A new `/readyz` (and a `figurefootnote doctor` CLI command using the same function in a new `src/figurefootnote/ops.py`) checks:
    - DB reachable;
    - migrations up to date (files vs `schema_migrations`, reusing `db._migration_files`);
    - bucket reachable;
    - every active build has an active index;
    - the pinned models are present in `HF_HOME` offline;
    - the answer provider resolves through the registry;
    - admission counters.
  - It returns 503 with the failing checks.
  - The Compose `api` gets a healthcheck on `/readyz` (via `python -c urllib…`, since the image has no curl).
- **Models.**
  - `figurefootnote models fetch` downloads every pinned model at its commit into `HF_HOME`: BGE, the figure classifier, and Docling's layout/table models plus the OCR assets. The exact Docling and rapidocr download entry points are checked during implementation.
  - `models verify` reports what is present.
  - Compose sets `HF_HUB_OFFLINE=1` for `api`/`migrate`, plus a one-shot `models` service under the `app` profile.
  - This removes stage 2's pending "API fetches BGE on first search".
- **Backups and restore drill.**
  - `scripts/backup.sh`:
    - `docker compose exec postgres pg_dump -Fc`;
    - a bucket mirror via a small `figurefootnote backup objects --out DIR` (boto3 list and get, with a sha256 manifest);
    - a `manifest.json` with schema version, row counts per table, object count and bytes.
  - `scripts/restore.sh` restores into a **separate Compose project** (its own name and volumes; the dev data is never touched), then verifies row and object counts against the manifest and runs `eval retrieval` on dev, expecting identical metrics.
- **Pinned images.**
  - `compose.yaml` and the `Dockerfile` reference images by digest: pgvector, seaweedfs, the python base and uv. Digests are read from the local images with `docker image inspect` (no pull).
  - `uv lock --check` in the release script; the image already uses `uv sync --frozen`.

## E. Reproducible release

- **A content-addressed evidence hash.** In `answer/service.py`, `evidence_sha256` hashes only content:
  - kind, document key, page, bbox, `text_sha256`, derived note, the image's **artifact sha256** (not its UUID), and the image kind;
  - not build, index, element or artifact UUIDs.

  The same evidence on a fresh database then hits the eval cache. The full record, with IDs, is still stored. This changes the cache key, so it ships with validator v3 in step 1, and the dev eval is re-run once.
- **Cache export/import (`figurefootnote cache export|import`).** JSONL of `annotation_results` (already content-keyed) and completed eval `answers`, with a manifest. These are the release's derived artifacts. With them, a clean checkout reproduces retrieval and answer metrics with **0 model calls**. Any cache miss shows that deterministic output changed, which is itself a finding.
- **`scripts/reproduce.sh`:**
  1. clone the repo at a ref into a temp directory;
  2. start an isolated Compose project;
  3. build the image;
  4. migrate;
  5. `models fetch`;
  6. `fetch_library.py`;
  7. ingest everything with `FF_VLM_MAX_CALLS_PER_RUN=0` after `cache import`;
  8. `eval retrieval` and `eval answers` (dev, and held-out with the flag) with `FF_ANSWER_MAX_CALLS_PER_RUN=0`;
  9. compare `metrics.json` with the released ones; exit non-zero on any difference;
  10. tear down the project.
- **Release notes, `docs/releases/0.1.0.md`:**
  - what each stage delivered;
  - the measured metrics with dataset hashes;
  - pinned models, images and lock hash;
  - known limitations (stage-3 §6 failures; stage 4 deferred);
  - how to reproduce.

  Version stays `0.1.0` in `pyproject.toml`. The owner commits and tags.

## Critical files

- **New:**
  - `providers/registry.py`, `providers/admission.py`, `ops.py`;
  - `scripts/{loadtest.py,fetch_library.py,backup.sh,restore.sh,reproduce.sh}`;
  - `eval/library.json`, `eval/held_out.jsonl`;
  - `docs/releases/0.1.0.md`, `docs/stage-5-plan.md`, `docs/reports/stage-5.md`.
- **Changed:**
  - `answer/providers.py`, `enrich/describer.py` (registry);
  - `answer/validate.py` (v3: split quotes on "…" and "..."; each fragment ≥ the minimum length must be found);
  - `answer/service.py` (content hash, deadline);
  - `answer/package.py` (profile limits);
  - `api/app.py` (admission, `/readyz`);
  - `cli.py` (`doctor`, `models`, `cache`, `backup objects`, `eval answers --allow-held-out` check);
  - `config.py`, `compose.yaml`, `Dockerfile`, `.env.example`;
  - README, ADR, `docs/stage-plan.md` (row 4 marked deferred, with what was carried over).
- **Reused:**
  - `evaluation.load_dataset`, `matches`; `answer/evaluation.run`, `score`;
  - `providers/base.CallBudget`, `ProviderError`; `providers/policy.blocked`;
  - `db.migrate` and its migration-file listing;
  - `storage.S3ObjectStore`;
  - `ingest/fetch.fetch_pdf` (already hashes);
  - `scripts/make_image_only.py`, `tests/fixtures/make_fixtures.py`.

## Verification

- `uv run ruff check . && uv run ruff format --check .`
- `uv run pytest`, including new tests for:
  - the registry and a fake local adapter;
  - admission (429, Retry-After, deadline, disconnect, release);
  - `/readyz` failure modes;
  - the content-hash cache across two databases;
  - cache export/import round trip;
  - validator v3 fragments;
  - manifest sha mismatch refusal.
- **Paid runs, each under its cap:**
  - dev `eval answers` re-baseline (about 53 calls);
  - new-document enrichment (≤150);
  - the held-out `eval answers` (about 30).
- **Free runs:**
  - load test at concurrency 1–16 (fake provider);
  - backup, then the restore drill in a separate Compose project, with identical dev retrieval metrics;
  - `scripts/reproduce.sh` from a clean clone: 0 model calls, identical `metrics.json`;
  - `figurefootnote doctor` / `/readyz` green in the container, and red when Postgres is stopped.
- **An independent read-only review agent** after implementation; fix confirmed findings with tests; then the stage-5 report.

## Owner decisions still needed during the stage

- The exact 1–2 new PDF URLs (shown before downloading).
- Approval of the held-out questions (and of u001–u008 and the dev key facts) before the official run.
- Whether B's load-test numbers should also be measured against the real API (paid); by default they are not.
