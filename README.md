# figurefootnote

Multimodal PDF RAG with inspectable evidence. Ingest an ordinary PDF (a report, manual, paper or scan), and every extracted paragraph, table and figure is stored with its page, region, crop and extraction method, so later answers can point at the exact place in the source.

**Status: stage 1 of 6 complete.** Stage 1 covers ingestion, versioned evidence, and the page inspector. Retrieval and answering are not built yet. See [docs/stage-plan.md](docs/stage-plan.md), [docs/adr/0001-architecture.md](docs/adr/0001-architecture.md) and [docs/reports/stage-1.md](docs/reports/stage-1.md).

## Quick start

```bash
docker compose up -d postgres seaweedfs --wait   # Postgres+pgvector, SeaweedFS (S3)
uv sync
uv run figurefootnote migrate
uv run figurefootnote ingest path/to/file.pdf          # or an http(s) URL
uv run figurefootnote ingest https://arxiv.org/pdf/1706.03762v7 --document-key attention
uv run figurefootnote inspect attention --page 4       # text view of one page
uv run figurefootnote serve                            # http://127.0.0.1:8000
```

The first ingest downloads Docling's layout, table and OCR models (a few hundred MB) into the Hugging Face cache.

| Command | What it does |
|---|---|
| `ingest SRC [--document-key K] [--rebuild] [--allow-degraded]` | Fetch, hash, stage a build, validate, activate atomically. Outcomes: `new_version`, `rebuilt`, `duplicate` (same bytes and pipeline: no-op), `stale_pipeline` (same bytes, different pipeline: no-op; exit 3), `ready` (an older version was rebuilt and left inactive), `failed`, `rejected` (bad input; exit 2). Without `--document-key`, a name that is already taken gets a hash suffix and never merges into another document. |
| `builds list [--document K]` | All builds with status; `*` marks the active one. |
| `builds activate BUILD_ID` | Roll back or forward to a validated, ready or superseded build (operator override: no newest-version rule or gate). |
| `builds reap [--gc]` | Mark builds whose process died as `abandoned`; `--gc` deletes failed and abandoned builds. |
| `inspect KEY --page N [--build ID]` | Print a page's elements, links and crops. |
| `serve` | Inspection UI and JSON API (one process, read-only DB). |

Containerised: `docker compose --profile app up -d api` serves the same UI on :8000.

## Configuration and API keys

Copy `.env.example` to `.env`; it is gitignored. Every setting uses the `FF_` prefix. Provider keys are used from stage 2 on and are not needed for stage 1:

```bash
FF_OPENAI_API_KEY=      # OpenAI key (sk-...)
FF_ANTHROPIC_API_KEY=   # Anthropic key (sk-ant-...)
FF_GEMINI_API_KEY=      # Google Gemini key (Google AI Studio)
FF_VLM_PROVIDER=        # stage 2 figure descriptions: openai|anthropic|gemini|vllm|ollama
FF_ANSWER_PROVIDER=     # stage 3 answers: same choices
FF_LOCAL_ONLY=false     # true = never send document data to a hosted provider
```

Keys are loaded as secrets (never printed). Compose passes `.env` to the app containers. Never put keys in `compose.yaml` or the Dockerfile.

## Tests

```bash
uv run pytest -m unit          # no services, no models
uv run pytest -m models        # Docling on generated fixtures
uv run pytest -m integration   # needs the Compose services; uses <db>_test and a temp bucket
uv run ruff check . && uv run ruff format --check .
```

The fixtures are generated deterministically by `tests/fixtures/make_fixtures.py`:
- a 3-page report with a header table (units and a footnote), a vector-drawn bar chart, and a `/Rotate 90` landscape page;
- a one-page image-only scan.

## Layout

```
src/figurefootnote/
  config.py           FF_* settings
  db.py               connections + SQL migration runner (migrations/*.sql)
  storage.py          ObjectStore protocol, S3 (SeaweedFS) + in-memory, key layout
  pdf.py              pypdfium2 geometry, text layer, render, crop math, coordinate convention
  parsing/            parser-neutral records, Docling adapter, caption/footnote linking
  ingest/             fetch, pipeline (stage/validate/activate), validation, all write SQL
  api/                FastAPI app, read queries, Jinja templates
  cli.py
```
