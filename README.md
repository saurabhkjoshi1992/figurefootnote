# figurefootnote

Multimodal PDF RAG with inspectable evidence. Ingest an ordinary PDF (a report, manual, paper or scan), and every extracted paragraph, table and figure is stored with its page, region, crop and extraction method, so later answers can point at the exact place in the source.

**Status: stage 3 of 6 complete.** Stage 1 covers ingestion, versioned evidence and the page inspector. Stage 2 adds figure enrichment (derived records), local BGE embeddings, full-text search, hybrid retrieval grouped by evidence, and a retrieval evaluation CLI. Stage 3 adds cited answers from one hosted provider (OpenAI), deterministic citation validation, stored answers with pinned versions, named collections, an answer UI and an answer evaluation CLI. See [docs/stage-plan.md](docs/stage-plan.md), [docs/stage-3-plan.md](docs/stage-3-plan.md), [docs/adr/0001-architecture.md](docs/adr/0001-architecture.md) and the reports for [stage 1](docs/reports/stage-1.md), [stage 2](docs/reports/stage-2.md) and [stage 3](docs/reports/stage-3.md).

## Quick start

```bash
docker compose up -d postgres seaweedfs --wait   # Postgres+pgvector, SeaweedFS (S3)
uv sync
uv run figurefootnote migrate
uv run figurefootnote ingest path/to/file.pdf          # or an http(s) URL
uv run figurefootnote ingest https://arxiv.org/pdf/1706.03762v7 --document-key attention
uv run figurefootnote inspect attention --page 4       # text view of one page
uv run figurefootnote search "What BLEU score does the big model get?" --document attention
uv run figurefootnote ask "What BLEU score does the big model get?" --document attention
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl
uv run figurefootnote eval answers --dataset eval/dev.jsonl   # calls the answer provider
uv run figurefootnote serve                            # http://127.0.0.1:8000 (/search, /ask)
```

The first ingest downloads Docling's layout, table and OCR models (a few hundred MB), the figure classifier (33 MB) and `bge-base-en-v1.5` (419 MB) into the Hugging Face cache. All are pinned by commit in `config.py`.

| Command | What it does |
|---|---|
| `ingest SRC [--document-key K] [--rebuild] [--allow-degraded]` | Fetch, hash, stage a build, validate, enrich figures, build and validate the index, then activate the build and its index in one transaction. Outcomes: `new_version`, `rebuilt`, `duplicate` (same bytes and pipeline: no-op), `stale_pipeline` (same bytes, different pipeline: no-op; exit 3), `ready` (an older version was rebuilt and left inactive), `failed`, `rejected` (bad input; exit 2). Without `--document-key`, a name that is already taken gets a hash suffix and never merges into another document. |
| `builds list [--document K]` | All builds with status; `*` marks the active one. |
| `builds activate BUILD_ID` | Roll back or forward to a validated, ready or superseded build, together with its newest usable index (operator override: no newest-version rule or gate). Refused if the build has no index; run `reindex --build` first. |
| `builds reap [--gc]` | Mark builds and index versions whose process died as `abandoned`; `--gc` deletes failed and abandoned builds and index versions (never the annotation cache). |
| `enrich [--document K] [--rebuild] [--no-reindex]` | Classify and describe figures of active builds (cache-aware, budgeted), then build and activate a new index. A description is reused only for the same crop, model, prompt and context (caption, nearest heading, printed text); when the context changed and no call can be made, the previous description stays attached as `ok_stale_context`. |
| `enrich --backfill-context` | One-off, no model calls: stores the prompt context of description results made before stage 3. Run it before `builds reap --gc`. |
| `reindex [--document K \| --build ID]` | New index version for a build without re-parsing; swaps only the index pointer. |
| `search "Q" [--document K ...] [--collection C] [--mode hybrid\|lexical\|dense] [--limit N] [--no-visual] [--json]` | Ranked evidence (tables, figures, passages, pages) with region and crop links. No answers. |
| `ask "Q" [--document K ...] [--collection C] [--no-images] [--json]` | A cited answer from the retrieved evidence: status, answer with `[E#]` citations, and each citation's region link. Every answer is stored with its evidence package and pinned build/index versions. |
| `answers show ID [--json]` | Print a stored answer. |
| `collections create KEY [--title T] \| add KEY DOC... \| remove KEY DOC... \| list` | Named sets of documents, usable as a scope in `search`, `ask`, the API and the UI. |
| `eval retrieval --dataset F [--mode M ...] [--no-visual] [--out DIR]` | Recall@k (hit@k), MRR@10 and nDCG@10 at page and region level, by gold kind. Writes `eval/runs/<time>/` (or `--out`). Held-out questions are refused unless `--allow-held-out`. |
| `eval answers --dataset F [--limit N] [--kinds K,..] [--no-images] [--out DIR]` | Citation validity (before and after repair), status distribution, gold-evidence citation rate, key-fact accuracy, abstention, tokens and latency. Completed answers are cached, so a re-run makes no new calls. Capped at `FF_ANSWER_MAX_CALLS_PER_RUN` HTTP attempts. |
| `inspect KEY --page N [--build ID]` | Print a page's elements, links and crops. |
| `serve` | Inspection UI and JSON API (one process; read-only DB except a small write pool for answers). |

Containerised: `docker compose --profile app up -d api` serves the same UI on :8000, including `/search`, `/ask`, `/answers/{id}`, `/api/search?q=…&document=…&collection=…`, `POST /api/answers {question, documents?, collection?, images?}` and `GET /api/answers/{id}`. The API loads the BGE query encoder on its first search. At most `FF_ANSWER_MAX_CONCURRENT` answer requests run per process; more get `503` (no queue; admission control is stage 4).

## Configuration and API keys

Copy `.env.example` to `.env`; it is gitignored. Every setting uses the `FF_` prefix. A provider key is only needed for generated figure descriptions (stage 2) and answers (stage 3):

```bash
FF_OPENAI_API_KEY=      # OpenAI key (sk-...)
FF_ANTHROPIC_API_KEY=   # Anthropic key (sk-ant-...)
FF_GEMINI_API_KEY=      # Google Gemini key (Google AI Studio)
FF_VLM_PROVIDER=        # stage 2 figure descriptions; only openai is implemented
FF_VLM_MODEL=           # a dated, vision-capable model ID, e.g. gpt-5.4-mini-2026-03-17
FF_VLM_MAX_CALLS_PER_RUN=150
FF_ANSWER_PROVIDER=     # stage 3 answers; only openai is implemented
FF_ANSWER_MODEL=        # a dated, vision-capable model ID, e.g. gpt-5.4-2026-03-05
FF_ANSWER_MAX_CALLS_PER_RUN=150
FF_LOCAL_ONLY=false     # true = never send document data to a hosted provider
```

**Answers.** The answer model sees only the retrieved evidence package (E1…En: verbatim text, crops of figures and suspect tables, and generated descriptions as labelled *derived notes*). Its output follows a strict schema; every citation, quote and number is then checked deterministically against what was sent, and one repair request is made on hard errors. Statuses: `answered`, `answered_with_warnings`, `insufficient_evidence`, `citation_failed`, `no_evidence`, `policy_blocked`, `budget_exceeded`, `provider_error`. Without a provider or in local-only mode, questions are stored as `policy_blocked` with no outbound call.

Without a provider, or with `FF_LOCAL_ONLY=true`, figures still get a local classification and their printed text. A description already in the cache for that exact crop is still used, because serving it makes no outbound call; any other figure's description is recorded as `skipped_policy`. Generated descriptions are derived records: they never overwrite evidence, and the UI labels them with the model that produced them.

Keys are loaded as secrets (never printed). Compose passes `.env` to the app containers. Never put keys in `compose.yaml` or the Dockerfile.

## Tests

```bash
uv run pytest -m unit          # no services, no models
uv run pytest -m "models and not integration"   # Docling, BGE and the figure classifier on generated fixtures
uv run pytest -m integration   # needs the Compose services (and the models); uses <db>_test and a temp bucket
uv run ruff check . && uv run ruff format --check .
```

Tests never call a provider: integration tests use a fake describer and a fake answer provider, and test settings disable the hosted providers. The fixtures are generated deterministically by `tests/fixtures/make_fixtures.py`:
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
  ingest/             fetch, pipeline (stage/validate/enrich+index/activate), validation, SQL
  enrich/             figure classifier, describer contract (fake, OpenAI), value provenance
  providers/          call budget, local-only policy, OpenAI chat client (shared)
  answer/             contract, packing, validation, providers (fake, OpenAI), service,
                      storage, answer evaluation
  collections_repo.py named document collections (a scope)
  index/              chunkers, BGE embeddings, index builder + validation, BuildIndexer
  retrieval.py        lexical + dense + RRF, grouping by evidence, context budgets
  evaluation.py       dataset loading, region matching, metrics, run reports
  api/                FastAPI app, read queries, Jinja templates (/search, /ask, /answers)
  cli.py
eval/dev.jsonl        dev questions (q001–q045 owner-reviewed; u001–u008 not yet); runs go to eval/runs/
```
