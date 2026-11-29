# figurefootnote

Ask questions about your PDFs and get answers where **every claim links to the exact place in the source**: the paragraph, table row or figure region, highlighted on the page. Works with ordinary PDFs: reports, manuals, papers and scans (OCR is applied where needed). Figures and tables are understood too: charts are described and their printed values read, and the crop of each cited figure is shown next to the answer.

**New here? Read the [user guide](docs/USER_GUIDE.md)**: setup, adding your own PDFs (with or without Docker), asking questions in the browser, costs, privacy and troubleshooting.

## Try it with your own PDF (5 commands)

Needs Docker, [uv](https://docs.astral.sh/uv/) and about 10 GB of free disk. An OpenAI key is needed for answers and figure descriptions; without one, search and the page inspector still work.

```bash
cp .env.example .env            # then set FF_OPENAI_API_KEY, FF_ANSWER_PROVIDER=openai,
                                # FF_ANSWER_MODEL=gpt-5.4-2026-03-05 (see the user guide)
docker compose up -d postgres seaweedfs --wait
uv sync && uv run figurefootnote migrate
uv run figurefootnote ingest ~/Documents/my-report.pdf --document-key my-report
uv run figurefootnote serve     # open http://127.0.0.1:8000 and click "ask" next to my-report
```

The first run downloads Python packages and about 1 GB of pinned models. Ingesting takes about 1 minute per 15 born-digital pages, and up to about 15 minutes per 70 scanned pages on a CPU-only machine. Each new figure costs one description call, and each question one answer call (see the guide for limits and the daily cap).

## Project status

Release candidate **0.2.0** ([release notes](docs/releases/0.2.0.md): browser upload with progress, delete, and an answer-model picker with OpenAI, Anthropic and Gemini; measured quality is in the [0.1.0 notes](docs/releases/0.1.0.md)). Stages 1–3 and 5 of the [stage plan](docs/stage-plan.md) are implemented; stage 4's local models (vLLM, Ollama) wait for a GPU host. The held-out evaluation is frozen and waits for owner review of its questions. Design: [ADR](docs/adr/0001-architecture.md); reports: [stage 1](docs/reports/stage-1.md), [stage 2](docs/reports/stage-2.md), [stage 3](docs/reports/stage-3.md), [stage 5](docs/reports/stage-5.md).

## Developer quick start (the evaluation library)

```bash
docker compose up -d postgres seaweedfs --wait && uv sync && uv run figurefootnote migrate
uv run python scripts/fetch_library.py            # the 9 evaluation PDFs, sha256-checked
uv run python scripts/fetch_library.py --list | while IFS=$'\t' read -r key path; do
  uv run figurefootnote ingest "$path" --document-key "$key" --quiet; done
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl
uv run figurefootnote eval answers --dataset eval/dev.jsonl   # calls the answer provider
scripts/reproduce.sh --seed .                     # the release check: 0 model calls
```

Models are pinned by commit in `config.py` (`uv run figurefootnote models verify`).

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
| `doctor [--need api\|ingest\|all] [--json]` | Readiness: database, migrations, object store, an index for every active build, pinned models present, answer backend. Exit 1 when not ready. |
| `models fetch \| verify` | Download every pinned model by commit (needs network), or check they are cached at that commit (Docling's table-model tag must still point at the pinned commit). |
| `cache export DIR [--all] \| import DIR [--only annotations\|answers]` | Move the model-output caches (figure results, completed eval answers) between installations: the release's derived artifacts. |
| `backup objects --out DIR \| restore-objects --from DIR` | Mirror the object-store bucket with sha256s (the database: `scripts/backup.sh`). |
| `documents delete KEY [--yes] [--keep-cache]` | Remove a document completely: versions, builds, pages, crops, its source PDF, index rows, collection memberships, stored answers that quote it, and (unless `--keep-cache`) its cached figure results. Without `--yes` it only shows what would be deleted. |
| `inspect KEY --page N [--build ID]` | Print a page's elements, links and crops. |
| `serve` | Web UI and JSON API (one process; read-only DB except a small write pool for answers and one admin connection for uploads, job actions and deletes). |
| `worker [--once]` | Ingests PDFs uploaded in the browser, one at a time, writing progress the library page shows. Run it next to `serve`. |

Containerised: `docker compose --profile app up -d api worker` serves the same UI on :8000, including `/search`, `/ask`, `/answers/{id}`, `/api/search?q=…&document=…&collection=…`, `POST /api/answers {question, documents?, collection?, images?, model?}` and `GET /api/answers/{id}`. Library changes (0.2.0, off with `FF_UI_ALLOW_CHANGES=false`): `PUT /api/uploads?filename=…&key=…&title=…&describe=0|1` with the PDF as the raw body (queued for the worker), `GET /api/jobs`, `POST /api/jobs/{id}/cancel|retry|dismiss`, `/documents/{key}/delete` (a confirmation page), and `/models` (list the offered answer models; `POST /models` adds one, `POST /models/remove` removes one added there). `model` is a `provider:model` from `FF_ANSWER_MODEL`, `FF_ANSWER_MODELS` or the models page; anything else is a 400. The API loads the BGE query encoder on its first search. Answer requests run under admission control: at most `FF_ANSWER_MAX_CONCURRENT` provider calls in flight per backend, `FF_ANSWER_MAX_WAITING` more queued for up to `FF_ANSWER_QUEUE_TIMEOUT_S`; beyond that the API answers `429` with `Retry-After`. A client that disconnects while queued never causes a provider call. `FF_ANSWER_DEADLINE_S` bounds one answer's provider calls, and `FF_ANSWER_MAX_CALLS_PER_DAY` (off by default; recommended for any shared deployment) caps the API's provider calls per rolling 24 h. `scripts/loadtest.py` measures all this on your host with a fake provider (no OpenAI calls).

## Configuration and API keys

Copy `.env.example` to `.env`; it is gitignored. Every setting uses the `FF_` prefix. A provider key is only needed for generated figure descriptions (stage 2) and answers (stage 3):

```bash
FF_OPENAI_API_KEY=      # OpenAI key (sk-...)
FF_ANTHROPIC_API_KEY=   # Anthropic key (sk-ant-...)
FF_GEMINI_API_KEY=      # Google Gemini key (Google AI Studio)
FF_VLM_PROVIDER=        # stage 2 figure descriptions; openai only
FF_VLM_MODEL=           # a dated, vision-capable model ID, e.g. gpt-5.4-mini-2026-03-17
FF_VLM_MAX_CALLS_PER_RUN=150
FF_ANSWER_PROVIDER=     # stage 3 answers: openai, anthropic or gemini (the default model)
FF_ANSWER_MODEL=        # a dated, vision-capable model ID, e.g. gpt-5.4-2026-03-05
FF_ANSWER_MODELS=       # 0.2.0: other models /ask may pick, provider:model,provider:model
FF_ANSWER_MAX_CALLS_PER_RUN=150
FF_LOCAL_ONLY=false     # true = never send document data to a hosted provider
```

**Answers.** The answer model sees only the retrieved evidence package (E1…En: verbatim text, crops of figures and suspect tables, and generated descriptions as labelled *derived notes*). Its output follows a strict schema; every citation, quote and number is then checked deterministically against what was sent, and one repair request is made on hard errors. Statuses: `answered`, `answered_with_warnings`, `insufficient_evidence`, `citation_failed`, `no_evidence`, `policy_blocked`, `budget_exceeded`, `provider_error`. Without a provider or in local-only mode, questions are stored as `policy_blocked` with no outbound call.

Without a provider, or with `FF_LOCAL_ONLY=true`, figures still get a local classification and their printed text. A description already in the cache for that exact crop is still used, because serving it makes no outbound call; any other figure's description is recorded as `skipped_policy`. Generated descriptions are derived records: they never overwrite evidence, and the UI labels them with the model that produced them.

**Operations.** `scripts/backup.sh` backs up the database and the bucket with a manifest; `scripts/restore.sh BACKUP_DIR` restores it into a separate Compose project and verifies row counts, readiness and (with `REFERENCE=`) identical retrieval. `scripts/fetch_library.py` rebuilds `data/` from `eval/library.json` (sha256-checked). `scripts/reproduce.sh` reproduces the release from a clean copy with 0 model calls and compares the metrics with `release/0.1.0/metrics/`.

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
  providers/          call budget, local-only policy, OpenAI chat client, backend registry,
                      admission control (shared by describer and answerer)
  answer/             contract, packing, validation, providers (fake, OpenAI), service,
                      storage, answer evaluation
  collections_repo.py named document collections (a scope)
  ops.py              readiness checks, pinned-model fetch/verify
  portable.py         cache export/import, object-store backup/restore
  index/              chunkers, BGE embeddings, index builder + validation, BuildIndexer
  retrieval.py        lexical + dense + RRF, grouping by evidence, context budgets
  evaluation.py       dataset loading, region matching, metrics, run reports
  api/                FastAPI app, read queries, Jinja templates (/search, /ask, /answers)
  cli.py
eval/dev.jsonl        dev questions (q001–q045 owner-reviewed; u001–u008 not yet); runs go to eval/runs/
eval/held_out.jsonl   held-out questions (frozen; run once after owner review)
eval/library.json     every library document: source, sha256, ingest key
docs/USER_GUIDE.md    end-user guide: your own PDFs, asking, costs, privacy, troubleshooting
release/0.1.0/        shipped model-output caches and reference metrics
```
