# Stage 2 plan: visual enrichment, local embeddings, baseline retrieval evaluation

Status: implemented 2026-11-28 (see `docs/reports/stage-2.md`, including the changes made during implementation). Proposed 2026-11-27; revised 2026-11-28 after checking the plan against the code and the dev database (cache/link split, rollback and GC rules, classifier on crops, embeddings without sentence-transformers, FTS column, filtered HNSW, oversize units). Builds on stage 1 (see `docs/reports/stage-1.md`).

## 1. Goal in one paragraph

At the end of stage 2 you can ask a question against one document, a list of documents, or the whole library, and get back a **ranked list of evidence**: paragraphs, table rows, figures and pages, each with its page and region link. You also get a **measured score** for how often the right evidence is found.

Stage 2 does **not** generate answers; that is stage 3. Its job is to make sure the right evidence can be found, including evidence that is only visible in figures and charts, and to measure that.

**Exit criteria:**
- every active document has an active *index version*, which is searchable both lexically and densely;
- figures carry derived labels, descriptions and, where supported, chart data, all clearly marked as derived;
- `figurefootnote search` and `/api/search` return grouped evidence with links;
- `figurefootnote eval retrieval` produces a reproducible metrics report on a labelled dev set;
- all checks are executed, with nothing claimed that wasn't measured.

## 2. What already exists (stage 1)

| Capability | Where | Used by stage 2 as |
|---|---|---|
| Versioned documents, versions (sha256), builds with atomic activation | `ingest/pipeline.py`, `ingest/repository.py`, migrations 0001–0002 | The unit we index. An index version always belongs to exactly one evidence build. |
| Evidence elements with page, bbox (top-left pt, displayed space), verbatim text, kind, extraction method | `elements` table | Source text for chunking; the "evidence ID" that search results group by. |
| Table structure: cells with row/col spans, header flags, verbatim units | `elements.payload.cells` | Header-aware table row groups. |
| Figures: crops (PNG), printed text inside the figure (`payload.child_texts`), captions/footnotes via `element_links` | `artifacts`, `elements`, `element_links` | Input to the vision model; ground truth for "printed vs estimated" chart values. |
| Page renders and the PDF text layer for every page, even when parsing failed | `pages`, `artifacts` | Page-text representations; full-page fallback images. |
| Read-only inspector UI and JSON API, per-request build pinning | `api/` | Extended with search, and with derived records shown beside evidence. |
| Config with provider key placeholders (`FF_OPENAI_API_KEY`, `FF_ANTHROPIC_API_KEY`, `FF_GEMINI_API_KEY`, `FF_VLM_PROVIDER`, `FF_LOCAL_ONLY`) | `config.py`, `.env.example` | Selects and authorises the enrichment provider. |
| pgvector extension enabled (0.8.7, Postgres 17) | migration 0001 | Dense vectors and HNSW index. |
| Test fixtures (table with units, vector chart, rotated page, scan) plus real smoke documents | `tests/fixtures`, `data/` | Enrichment and retrieval tests; first eval targets. |

Current library, for sizing only:

| | Value |
|---|---|
| Active documents | 7 |
| Pages | 96 |
| Figures | 51 |
| Tables | 31 |
| Text elements | ≈3,000 |
| Characters | ≈250k |

Most of this is the 70-page NACA report.

Known stage-1 extraction weaknesses that matter here:
- superscripts are flattened in table cells (`10²⁰` stored as `1020`);
- dense numeric tables in scans collapse into 1–2 rows;
- some captions are linked wrongly by the parser.

Stage 2 does not hide these. Representations keep pointing at the evidence and its crop, so stage 3 can send the image when numbers matter.

## 3. What stage 2 builds

### 3.1 Data model (new migration `0003_index.sql`)

```
annotation_results                     (cache: one model output per crop hash; build-independent)
builds ─< element_annotations >─ annotation_results   (which result applies to which element)
builds ─< index_versions ─< representations ─< representation_evidence >─ elements
                          └< embeddings_768 (one row per representation)
active_indexes: document_id → index_version_id   (what search reads; implies the build)
```

Derived facts about a figure are split in two, so the cache survives rebuilds and build deletion.

#### `annotation_results` (the cache)

One model output for one crop image. Not owned by any build.

| Column | Purpose |
|---|---|
| `id` | Result ID |
| `input_sha256` | Hash of the crop PNG that was sent |
| `task` | `classification`, `description` or `chart_data` |
| `provider`, `model`, `model_revision`, `prompt_version` | Exactly how the fact was produced |
| `output` (jsonb) | The result |
| `status` | `ok` or `failed` (only real model calls are cached) |
| `latency_ms`, `cost_estimate`, `created_at` | Operational data |

A unique key on `(input_sha256, task, provider, model, model_revision, prompt_version)` makes this a **cache**. Crop bytes are byte-identical across rebuilds of the same PDF, even across pipeline changes: on the dev database all 11 arXiv crops and 6 fixture crops had the same sha256 in every build. So rebuilding a document, or seeing the same crop again, never pays twice. `failed` results are retried on the next run rather than served from the cache.

#### `element_annotations` (per build)

`(build_id, element_id, task, result_id NULL, status, detail)`, primary key `(element_id, task)`.
- `result_id` points at `annotation_results` when a model ran (or was served from the cache).
- `status` is `ok`, `failed`, `skipped_policy` (local-only mode or no key), `skipped_capability` (the model cannot see images), `skipped_budget`, or `skipped_filter` (too small, or a logo or icon). Skips never create a cache row.

Deleting a build cascades to its `element_annotations`, never to `annotation_results`.

#### `index_versions`

One searchable index over one build. It records:
- `build_id`;
- `chunker_version`;
- `embedding_model`, `embedding_revision` (pinned commit), `dim`, `query_instruction`;
- `fts_config` (e.g. `english`);
- `status`: `staging`, `ready`, `active`, `superseded`, `failed` or `abandoned` (a staging index whose process died, marked by the reaper);
- `stats`.

#### `representations`

Text that gets searched, always derived from evidence.

| Column | Purpose |
|---|---|
| `kind` | `prose_chunk`, `table_rows`, `page_text` or `visual` |
| `text`, `fts_config`, `tsv` | Searched text; `fts_config` (`regconfig`, copied from the index version) is stored on the row because a generated column can only read its own row; `tsv` is the generated `to_tsvector(fts_config, text)` with a GIN index |
| `page_id` | Page the text comes from |
| `method` | How it was made |
| `token_count` | Size against the model limit |
| `derived_from_model` | Non-null when generated text is included (visual descriptions) |

#### `representation_evidence`

`(representation_id, element_id, ord)`: which evidence elements a representation covers. This is how search results are **grouped by evidence ID**.

#### `embeddings_768`

`(representation_id, index_version_id, embedding vector(768))` with an HNSW cosine index. The table is sized to the chosen model's dimension. Switching to a model with another dimension means a new table via migration, which is deliberately rare and explicit.

#### `active_indexes`

`document_id → index_version_id`. Search follows this pointer only.

#### Deleting builds

`builds reap --gc` deletes a failed or abandoned build's rows table by table (`repository.delete_build_rows`). It is extended to delete, in order, `embeddings_768`, `representation_evidence`, `representations`, `index_versions` and `element_annotations` for that build, before the stage-1 tables. `annotation_results` is never deleted by GC.

Element IDs change on every rebuild, so **evaluation labels never refer to element IDs**. They refer to document, page and an optional region (see 3.7).

### 3.2 Visual enrichment (ingest time)

For each picture element, and optionally each table crop:

1. **Classification (always local, cheap).** `docling-project/DocumentFigureClassifier-v2.5` labels the figure type: bar chart, line chart, pie chart, diagram, photo, logo and so on, with a confidence.
   - It runs **on the stored crop PNGs in the enrichment step, not inside the Docling conversion.** Switching on Docling's `do_picture_classification` would change the pipeline fingerprint and force every document to be re-parsed (about 13 minutes for the NACA report). Running it on crops keeps it a derived, cacheable record like the descriptions.
   - docling 2.154.0 loads this model at revision `main`, a moving ref, so we pin it by commit (`FF_FIGURE_CLASSIFIER_REVISION`), as with the layout model.
2. **Description and chart data, via one provider contract.**
   - Interface: `VisionDescriber.describe(image_png, context) -> {labels, description, chart?}`.
   - Context sent with the image: caption, printed text inside the figure, page number, nearby heading.
   - Output is structured JSON validated against a schema. Invalid output is retried once, then stored as `failed`.
   - Implementations in stage 2:
     - **fake**: deterministic, used by tests;
     - **hosted**: the provider you choose (see §5);
     - **local**: optional, one of the local options in §5.
   - vLLM and Ollama answer adapters remain stage 4.
3. **Chart data with value provenance.** Every data point carries `value_status`:
   - **`printed`**: the value appears as printed text in the figure. We **verify** this against `payload.child_texts` and OCR text inside the crop region. A value the model calls "printed" that cannot be found there is downgraded to `estimated`.
   - **`estimated`**: read from geometry (bar height, line position).
   - **`unknown`**.

   Axis labels and units are kept verbatim.
4. **Policy.**
   - With `FF_LOCAL_ONLY=true`, or no key for the chosen hosted provider, hosted calls are never made. Those figures get `skipped_policy` and keep their classification and printed text.
   - If the configured model cannot take images, the status is `skipped_capability`.
5. **Limits.**
   - Bounded concurrency for hosted calls (`FF_VLM_MAX_CONCURRENCY`) with retries and backoff.
   - Per-run budget caps: `FF_VLM_MAX_CALLS_PER_RUN` and an optional cost cap. When a cap is hit the remaining figures get `skipped_budget`; the build still completes.
   - Small figures under an area threshold are skipped, as are logos and icons (by class).

Generated descriptions are always **derived** records. They never overwrite evidence, and the UI shows them labelled "generated by <model>".

### 3.3 Chunking into representations

All chunkers are deterministic and versioned (`chunker_version`); token counts use the embedding model's tokenizer.

| Kind | Built from | Rule | Covers (evidence) |
|---|---|---|---|
| `prose_chunk` | Body paragraphs, list items, formulas, footnotes in reading order | Section-aware: the heading path is prefixed (e.g. "6 Results › 6.1 Machine Translation"). Packed up to ~350 tokens (the BGE limit is 512), never across a heading boundary, with a 1-element overlap. A single element longer than the limit is split on sentence boundaries, falling back to token windows. | Every element included |
| `table_rows` | Table cells | **Header-aware**: header rows are repeated in every group. Each row is rendered as `Header: value` pairs, so units stay attached. Groups hold up to ~300 tokens. Caption and footnotes are prefixed. Row ranges are stored. A single row longer than the limit (e.g. NACA TABLE II, where one OCR cell holds hundreds of values) is split into consecutive cell windows, each repeating the header and the row's first cell. | The table, caption and footnote elements |
| `page_text` | Every page | All element text in reading order, falling back to the PDF text layer when the parser failed, split if over the limit. Gives every page (including degraded ones) a searchable entry. | The page's elements, or the page itself |
| `visual` | Figures (and tables with a crop) | Caption, class label, printed text in the figure, the generated description, and a short chart summary (series, axis ranges, printed values). | The picture element plus its caption |

Page headers and footers are excluded from prose chunks, but kept in `page_text`.

### 3.4 Local embeddings

- **Model.** BGE, run locally on CPU directly through `transformers` (5.24.1) and `tokenizers`, which docling already installs, with the CPU torch. BGE's pooling is simple: take the first token's vector, then L2-normalise. About 20 lines replace the `sentence-transformers` dependency, which is not installed and whose compatibility with transformers 5.x is unverified. The model revision is pinned by commit and recorded per index version.
  - Default proposal: **`BAAI/bge-base-en-v1.5`**: 768-d, 512-token limit, English.
  - Alternative: `BAAI/bge-m3` (1024-d, multilingual) if your documents are not English (see §5).
- **Queries.** The question is embedded with the matching query encoder: the same model plus the BGE query instruction ("Represent this sentence for searching relevant passages: "), stored in `index_versions.query_instruction`. Vectors are normalised and compared by cosine.
- **Batching.** Embedding is batched after enrichment and chunking (batch size configurable), and runs in the ingest process: offline and CPU, never on a serving GPU.
- **Provider independence.** Changing the answer provider (stage 3) never touches embeddings. Changing the embedding model creates a new index version for the same build (`figurefootnote reindex`), with no re-parsing.
- **Deferred.** Direct page-image embeddings remain the stage-6 experiment.

### 3.5 Lexical index

`representations.tsv` is a generated `to_tsvector(fts_config, text)` column with a GIN index. Queries use `websearch_to_tsquery` and `ts_rank_cd`. The language config follows your answer in §5 (`english` by default, `simple` for mixed languages).

### 3.6 Index versions and activation

The stage-1 pipeline gains three steps before activation:

```
stage build ─► validate evidence ─► enrich figures ─► chunk ─► embed ─► validate index
            ─► ONE transaction: active_builds + active_indexes swap together
```

- **A document is never searchable on a half-built index.** It also never has a new evidence build without its index.
- **`figurefootnote reindex [--document K | --build ID]`** builds a new index version for the *active* build and swaps only `active_indexes`. (A `--model` option was planned but not built; the embedding model comes from `FF_EMBEDDING_MODEL` / `FF_EMBEDDING_REVISION`, and a model of another dimension needs a new table.)
- **Index validation checks:**
  - every page has at least one representation;
  - every table and picture is covered;
  - embedding count equals representation count;
  - vector norms are about 1;
  - a self-retrieval smoke test (a sample chunk's own text ranks it in the top 3).
- **Request pinning.** Each search request resolves `index_version_id` once per document, and the response reports it. Later stages pin answers to the same versions.
- **Rollback (`builds activate <build>`).** The operator override swaps `active_builds` and `active_indexes` together. It uses the newest `ready`, `active` or `superseded` index version of the target build, and **refuses** if that build has none, telling the operator to run `figurefootnote reindex --build <id>` first. A document never points at a build whose index is missing.
- **Older-version builds (`ready`).** These are indexed like any other build (their index stays `ready`), so that rolling back to them is immediate.
- **Mixed pipeline versions.** Today the active builds come from three pipeline fingerprints: NACA `4c594455…`, arXiv `ce9f7fdc…`, fixtures `77f605df…`. Before the first eval baseline, every document is rebuilt with `--rebuild` to the current fingerprint. Each eval report also records the per-document build fingerprint, so a mixed library is visible if it happens again.

### 3.7 Retrieval (no answers yet)

1. **Scope**: one document, a list of document keys, or the whole library. Named collections arrive in stage 3.
2. **Lexical search**: top N (default 50) from FTS.
3. **Dense search**: top N (default 50) from HNSW (`ef_search` configurable). The query filters on the active index versions in scope, and superseded versions share the table. A plain HNSW scan followed by a `WHERE` filter can therefore return fewer than N rows. The query sets `hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8) and re-orders by exact distance. A unit check compares the top N against an exact scan on the fixtures. At the current size (a few thousand representations), an exact scan is cheap anyway.
4. **Fusion**: **Reciprocal Rank Fusion**, `score = Σ 1/(60 + rank)`, over both lists.
5. **Group by evidence ID**: the representations' elements are combined. A table hit through two row groups becomes one table result, keeping the matched row ranges. A page hit maps to that page.
6. **Parent-context expansion under explicit budgets** (`FF_CONTEXT_TEXT_TOKENS`, `FF_CONTEXT_IMAGES`):
   - a prose hit brings its neighbouring elements in the same section;
   - a table-row hit brings the header and caption;
   - a figure hit brings its caption, its derived description, and the crop as a *required image*.

   This produces exactly the package stage 3 will hand to the answer model.
7. **Output**: ranked evidence with kind, text excerpt, page, bbox, region link, crop link, scores from each list, and derived-record flags.

### 3.8 Evaluation CLI

`figurefootnote eval retrieval --dataset eval/<name>.jsonl [--mode hybrid|lexical|dense] [--no-visual]`

Dataset format: JSONL, one question per line. It is read as plain input and never imported by runtime code.

```json
{"id": "q017", "question": "What BLEU score does the big Transformer get on EN-DE?",
 "scope": {"documents": ["attention-is-all-you-need"]},
 "gold": [{"document": "attention-is-all-you-need", "page": 8,
           "bbox": [129, 95, 482, 244], "kind": "table"}],
 "split": "dev"}
```

Gold evidence is **page plus an optional region**, so labels survive rebuilds. A retrieved item matches when it is on the gold page and, if a gold bbox is given, overlaps it (IoU or containment above a threshold).

Metrics:
- Recall@1/5/10/20 at page level and region level;
- MRR@10;
- nDCG@10;
- broken down by gold kind (text, table, figure, scanned page);
- run per retrieval mode, plus an ablation **with and without visual representations**, which measures what enrichment buys.

Each run writes `eval/runs/<timestamp>/{metrics.json, per_question.jsonl, report.md}`. The report includes the index version, model revisions and dataset hash, so runs are comparable. The held-out split is refused unless `--allow-held-out` is passed; it is reserved for stage 5.

### 3.9 CLI, API and UI additions

**CLI:**
- `figurefootnote enrich [--document K] [--rebuild]`: re-run enrichment only, cache-aware;
- `figurefootnote reindex …`;
- `figurefootnote search "question" [--document K …] [--json]`;
- `figurefootnote eval retrieval …`.

**API:**
- `GET /api/search?q=…&document=…`: read-only, pinned index versions;
- `GET /api/elements/{id}` now also returns derived records and representations.

**Inspector:**
- per-figure panel showing class, description (labelled as generated, with model), and a chart-data table with a `printed` / `estimated` / `unknown` badge per value;
- a "representations" tab per page;
- a simple search page whose results link to the regions.

### 3.10 Tests (same markers as stage 1)

**unit:**
- chunkers: section boundaries, token limits, header repetition in table row groups, splitting of single over-limit elements and rows, deterministic output;
- RRF and grouping on synthetic lists;
- bbox-match logic for eval;
- schema validation of describer output;
- printed-vs-estimated downgrade rule;
- secret handling.

**models:** embedding model loads at the pinned revision; normalised vectors; query instruction applied.

**integration**, using the fake describer, so tests need no network or keys:
- ingest → enrich → index → activate is atomic;
- `reindex` swaps only the index;
- `builds activate` to a build without an index is refused; to a build with one, both pointers swap together;
- `builds reap --gc` removes the build's index rows and element annotations but keeps `annotation_results`;
- filtered dense search returns the same top N as an exact scan;
- local-only mode produces `skipped_policy`, with no outbound call (enforced by a transport that raises if called);
- cache hit on rebuild means zero new describer calls;
- search over the fixtures returns the table for a units question and the chart for a "quarterly revenue" question;
- the eval CLI runs end to end on a tiny fixture dataset.

**Provider smoke test** (manual, needs your key): one real describe call on the fixture chart. It records latency, cost estimate and output in the stage report.

## 4. Explicitly not in stage 2

- Answer generation, citation validation, the answer UI (stage 3).
- vLLM/Ollama answer adapters, concurrency limits, streaming, load tests (stage 4).
- Held-out evaluation (stage 5).
- Qdrant or page-image embeddings (stage 6).
- Fixing Docling's table extraction itself. Weak tables stay weak in text, and stage 3 can send their crops as images.

## 5. Decisions (answered 2026-11-28)

| # | Question | Decision |
|---|---|---|
| 1 | Evaluation data | No external benchmark yet. A 45-question dev set over the current library (`eval/dev.jsonl`: text, table, figure and scan questions with page/region labels) was drafted. Every question is marked `"reviewed": false` until the owner approves its labels, so metrics on it are provisional. No held-out split exists yet; it is reserved for stage 5. |
| 2 | Figure-description provider | **A. Hosted, OpenAI**: `FF_VLM_PROVIDER=openai`, `FF_VLM_MODEL=gpt-5.4-mini-2026-03-17`. A dated snapshot ID is the pin for a hosted model; the response's `model` field is recorded per call. |
| 3 | Permission to send content | Granted for the current library (arXiv paper, NACA report, generated fixtures): figure crops, captions, printed figure text and the nearest heading. `FF_LOCAL_ONLY=true` remains available per ingest. |
| 4 | Budget cap | 150 model calls per enrichment run (`FF_VLM_MAX_CALLS_PER_RUN`). Every HTTP attempt counts, retries included. Prices are not configured, so token usage is recorded but no cost is estimated. |
| 5 | Document languages | Default: English (`bge-base-en-v1.5`, FTS `english`). |
| 6 | Demo library | Default: the current library. |
| 7 | Scope of enrichment | Default: figures only; tables are not sent. |
| 8 | Dev database clean-up | Default: test leftovers (`main`, `main-28b5dd65`, `inspection-notice`) stay, and are indexed like every other document. |

## 6. Risks and how we will see them

| Risk | Mitigation and measurement |
|---|---|
| Vision models invent chart values | Value provenance with printed-value verification against the figure's own text; the inspector shows badges; eval ablation |
| Hosted cost or latency | Cache keyed by crop hash, model and prompt version; per-run caps; recorded latency and cost per call |
| CPU embedding time on large documents | Batch embedding, recorded throughput (observed, not promised); smaller model option |
| Flattened superscripts and collapsed tables make text retrieval miss numeric questions | `page_text` and `visual` representations give a second path; eval breakdown by kind shows it; crops kept for stage 3 |
| Moving model revisions | Every model (layout, classifier, embedding, vision) pinned by commit or exact model ID; recorded per index version |
| Leakage of evaluation data into runtime | Datasets only under `eval/`; the runtime never reads that directory; held-out split locked |

## 7. Implementation order and verification

1. Migration 0003 and repository functions; index-version activation inside the existing atomic swap. Tests first.
2. Chunkers (prose, table rows, page text) and their unit tests. Inspect the output on the arXiv and NACA documents.
3. Embedding module with the pinned BGE; batch-embed; HNSW and GIN indexes; `reindex`.
4. Retrieval: lexical + dense + RRF + grouping + context budgets; `search` CLI and API; inspector search page.
5. Evaluation CLI and the dev dataset (yours, or one proposed for your review); first baseline **without** visual enrichment.
6. Visual enrichment: classifier, describer contract, fake, the provider you chose, cache, policies, chart-data provenance; inspector panels.
7. Re-run the eval with enrichment; ablations by mode and with/without visual representations.
8. Stage-2 report:
   - executed checks;
   - metrics with dataset hash and versions;
   - enrichment cost and latency as observed;
   - observed failure cases (missed questions with reasons);
   - pending items.

**Verification commands** (run and recorded in the report):
- `uv run ruff check . && uv run ruff format --check .`
- `uv run pytest` (unit, models, integration)
- `figurefootnote ingest … && figurefootnote search "…"` on real documents
- `figurefootnote eval retrieval --dataset eval/dev.jsonl --mode {lexical,dense,hybrid}`, with and without `--no-visual`
- `docker compose --profile app up -d --build api`, then `/api/search` against the container
