# Stage 2 report: visual enrichment, local embeddings, baseline retrieval evaluation

Date: 2026-11-28. Plan: [docs/stage-2-plan.md](../stage-2-plan.md) (revised the same day; decisions in its §5).

Host: the same as stage 1 (aarch64, 8 vCPU, 30 GB RAM, **no GPU**), Postgres 17 with pgvector 0.8.7.

Pinned models:
- `BAAI/bge-base-en-v1.5` @ `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` (768-d), run through `transformers` 5.24.1 on CPU torch.
- `docling-project/DocumentFigureClassifier-v2.5` @ `f859dfbff5c9916cd996942d4b0db7fa25808220` (EfficientNet, 26 classes).
- Figure descriptions: OpenAI `gpt-5.4-mini-2026-03-17`, a dated snapshot. Every stored response records the `model` OpenAI served; all 51 report that same snapshot.

Everything marked **executed** was run on 2026-11-28 and its output observed. Timings are single observations on a shared host. Recall numbers come from a 45-question dev set whose labels have **not yet been reviewed** by the owner (see §5), so they are provisional.

## 1. What was built

| Area | Where |
|---|---|
| Schema: annotation cache, per-build annotation links, index versions, representations + FTS, 768-d embeddings, `active_indexes` | `migrations/0003_index.sql` |
| Figure classification on stored crops (local) | `enrich/classifier.py` |
| Describer contract; fake and OpenAI (plain httpx, strict JSON schema) implementations; call budget | `enrich/describer.py` |
| Printed-value verification (`printed` / `estimated` / `unknown`) | `enrich/provenance.py` |
| Enrichment orchestration: cache, policy, filters, bounded concurrency, budget | `enrich/enrich.py` |
| Chunkers: prose, header-aware table rows, page text, figure cards | `index/chunking.py` |
| BGE embedder (first-token pooling, normalised; query instruction) | `index/embedding.py` |
| Index builder and validation; enrich + index before activation | `index/builder.py`, `index/service.py`, `ingest/pipeline.py` |
| Paired activation (`active_builds` + `active_indexes`), rollback with index, reap/GC of index versions | `ingest/repository.py` |
| Retrieval: lexical + dense + RRF, grouping by evidence, context budgets | `retrieval.py` |
| Evaluation: dataset loading, region matching, metrics, run reports | `evaluation.py`, `eval/dev.jsonl` |
| CLI: `enrich`, `reindex`, `search`, `eval retrieval`; index-aware `builds activate` / `reap --gc` | `cli.py` |
| API/UI: `/api/search`, `/search`, derived records and representations on `/api/elements/{id}`, figure panel with value badges, per-page representations | `api/` |

### Changes against the plan, decided during implementation

1. **One describer call, two tasks.** The plan listed `description` and `chart_data` as separate tasks. One call returns labels, a description and optional chart data, so the cache has two tasks: `classification` and `description` (which includes the chart).
2. **Prose chunks also break at page boundaries**, not only at headings. Every representation then has exactly one page, which page-level evaluation and region links need.
3. **Lexical matching is OR, not `websearch_to_tsquery` (AND).** Measured on the dev set (§4.3): AND semantics reached region R@10 0.311 in lexical mode, against 0.889 for OR. `FF_FTS_MATCH=all` keeps the AND variant.
4. **Dense search is exact by default; HNSW is optional** (`FF_DENSE_SEARCH`). See §6.3: with several index versions sharing one HNSW graph, filtered HNSW lost recall. Exact search over the active versions takes 7.6 ms per library-wide query, against 5.0 ms for HNSW (20 runs each).
5. **Index validation has an alignment check and near-tie tolerance.** Each sampled text is re-embedded as a passage and must match its stored vector (cosine ≥ 0.999); this catches vectors attached to the wrong row. A self-retrieval sample that lands just outside the top 3 is recorded as a near-tie rather than failing the ingest, if it is within 0.01 cosine distance of the 3rd result. OCR'd number tables can be genuinely indistinguishable to BGE (§6.2).
6. **Group score = best representation's fused score**, not the sum, so a table with many row groups doesn't outrank on length alone.
7. **"Headings" over 15 words are packed as prose.** This is stage-1 failure #8: the parser labels paragraphs as `section_header`, and as headings they would become the heading path of everything after them.
8. **Index-level ablation switch.** `FF_INDEX_GENERATED_DESCRIPTIONS=false` builds an index without the generated descriptions, so their contribution can be measured (§4.2).
9. **The classifier's label is marked derived too.** Figure cards name the classifier ("Figure type (classified by …)"), and `derived_from_model` lists every model whose output a representation includes.
10. **Cache before policy.** A cached description is served even in local-only mode, because serving it makes no outbound call. An existing `ok` annotation is never downgraded by a later skip or failure; the run reports it as `kept_ok (…)`.

## 2. Executed checks

| Check | Command | Result |
|---|---|---|
| Lint / format | `uv run ruff check . && uv run ruff format --check .` | clean |
| Migration | `uv run figurefootnote migrate` | `0003_index` applied on the dev DB; test DB migrates from empty |
| Unit tests | `uv run pytest -m unit` | **71 passed** |
| Full suite (unit + models + integration) | `uv run pytest` | **120 passed**, 4 warnings (Docling deprecations), 2 m 24 s |
| Provider smoke test | one real `describe` on the fixture chart (§3) | 3.6 s; all 8 values read exactly and verified as printed |
| Library rebuild to one pipeline fingerprint | `ingest … --rebuild` for 4 stale documents, `enrich` for 3 | all 7 documents active on `77f605df…`, each with an active `chunk-v3` index |
| Reindex all | `uv run figurefootnote reindex` | 7 index versions ready and activated, 4 m 14 s |
| Retrieval eval | `figurefootnote eval retrieval --dataset eval/dev.jsonl` (+ ablations) | §4; runs in `eval/runs/` |
| HNSW vs exact | script over the 45 dev questions | §6.3 |
| Containerised API | `docker compose --profile app up -d --build api`, then `/api/search`, `/search`, inspector pages, artifacts | all 200; first search 12.1 s (loads BGE), next 75 ms |

Not executed: UI screenshots. The Playwright container run was not available; the HTML of the figure panel and search page was checked instead (labels, badges and representation lists present).

New tests:
- **Unit:**
  - chunkers: heading paths and boundaries, budgets with overlap, sentence splitting, linked captions excluded, mislabelled headings, header repetition, over-long rows and cells, grid-less tables, page-text fallback, figure cards, determinism;
  - RRF and grouping;
  - region matching, metrics and held-out refusal;
  - describer schema, request shape, retries, budget accounting (including mid-call exhaustion), image rejection, secrets, NUL stripping;
  - provenance rules.
- **Models:** both models resolve to the pinned commits; BGE vectors are normalised and queries get the instruction; the classifier labels the fixture chart `bar_chart`.
- **Integration:**
  - ingest activates the build and its index together;
  - a failed index validation keeps the previous build and index;
  - `reindex` swaps only the index;
  - rollback needs an index and swaps both pointers;
  - GC removes index rows but keeps the cache;
  - the reaper handles a dead staging index;
  - local-only mode makes no outbound call (a transport that raises);
  - a rebuild hits the cache with zero describer calls;
  - budget exhaustion skips but the build completes;
  - an invented printed value is stored as estimated;
  - a re-run never downgrades `ok` and serves the cache in local-only mode;
  - search returns the table for a units question and the figure for a chart question;
  - `--no-visual` excludes figure cards;
  - HNSW and exact agree on the fixtures;
  - the eval runs end to end;
  - the search API and inspector panels.

## 3. Enrichment on the real library

| | Value |
|---|---|
| Figures | 51 (6 arXiv, 44 NACA, 1 fixture) |
| Classification | 51 ok, local: `line_chart` 33, `engineering_drawing` 13, `flow_chart` 3, `bar_chart` 1, `table` 1 |
| Descriptions stored | 51 ok, 36 with chart data |
| Token usage of stored descriptions | 85,057 input, 43,955 output (provider-reported) |
| Latency per description | median 6.0 s, max 11.8 s (concurrency 4) |
| Printed values | 9 claimed `printed`, 9 verified, 0 downgraded. NACA charts have no data labels, so their values are `estimated` |
| Cost | not estimated: no prices configured (`FF_VLM_PRICE_*`) |

**OpenAI calls made in total: about 71.**
- 1 smoke test.
- 6 for the arXiv paper and 1 for the fixture.
- About 44 in the first NACA attempt. That attempt crashed (§6.1) after storing 25 results; the executor still waited for every submitted call, so the other 19 replies were paid for but lost.
- 19 in the second NACA attempt.
- 0 in the third: all 44 descriptions came from the cache.

Every per-run count stayed under the 150 cap.

Provider smoke test (fixture chart, `report.pdf` p. 2):
- 913 input and 328 output tokens, 3.6 s, 1 attempt.
- North 96/101/104/111 and South 70/73/76/79 were read exactly as `printed`, and all 8 were verified against the figure's own text.
- The y axis was read as "USD m".

Index sizes (active, `chunk-v3`; identical to `chunk-v2` for this library):

| Document | Representations | Prose | Table rows | Page text | Visual | Max tokens |
|---|---|---|---|---|---|---|
| naca-report-1135 | 919 | 122 | 440 | 290 | 67 | 480 |
| attention-is-all-you-need | 94 | 45 | 13 | 30 | 6 | 480 |
| naca-1135-image-only-p1-4 | 23 | 15 | 2 | 6 | 0 | 463 |
| main-28b5dd65 | 10 | 5 | 2 | 3 | 0 | 463 |
| report | 8 | 3 | 1 | 3 | 1 | 263 |
| inspection-notice, main | 2 each | 1 | 0 | 1 | 0 | 29 |

No representation is over 512 tokens.

Embedding throughput observed during ingest: 4.0–4.5 representations per second on CPU for full-size chunks.

Ingest wall times:
- arXiv: 1 m 13 s.
- NACA: 15 m 48 s (parse 643 s, embed 214 s, enrichment all cached).
- Peak RSS: 4.9 GB for NACA, 2.5 GB for arXiv.

## 4. Retrieval evaluation (provisional: unreviewed labels)

Dataset: `eval/dev.jsonl`, sha256 `36eaed693ed3dd6c…`, 45 questions (14 text, 9 table, 16 figure, 6 scan; 0 reviewed). Settings: top-50 per list, RRF k = 60, FTS `english` with OR matching, exact dense search, region containment ≥ 0.5.

### 4.1 Baseline (run `20261128T162825Z`, `chunk-v3`; identical to the `chunk-v2` run `20261128T160142Z`)

| Mode | R@1 page | R@5 page | R@10 page | R@1 region | R@5 region | R@10 region | MRR@10 region | nDCG@10 region |
|---|---|---|---|---|---|---|---|---|
| lexical | 0.689 | 0.933 | 0.933 | 0.400 | 0.822 | 0.889 | 0.577 | 0.624 |
| dense | 0.889 | 0.933 | 0.956 | 0.622 | 0.889 | 0.956 | 0.755 | 0.763 |
| hybrid | 0.822 | 0.933 | 0.956 | 0.622 | 0.911 | 0.956 | 0.746 | 0.761 |

Hybrid by gold kind (region level):

| Kind | n | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| figure | 16 | 0.625 | 0.812 | 0.938 | 0.726 |
| table | 9 | 0.556 | 0.889 | 0.889 | 0.670 |
| text | 14 | 0.643 | 1.000 | 1.000 | 0.798 |
| scan | 6 | 0.667 | 1.000 | 1.000 | 0.792 |

On this set, hybrid and dense are close. Hybrid is better at R@5, while dense has a slightly higher R@1 page and MRR. With 45 questions, a difference of one question is 0.022, so these two modes cannot be ranked yet.

### 4.2 What enrichment buys (hybrid, region level)

| Index variant | Figure R@1 | Figure R@10 | Figure MRR@10 | Overall R@1 | Overall MRR@10 |
|---|---|---|---|---|---|
| Full (figure cards with descriptions) | 0.625 | 0.938 | 0.726 | 0.622 | 0.746 |
| Figure cards without generated descriptions (caption, class, printed text; run `20261128T163258Z`) | 0.062 | 0.750 | 0.293 | 0.422 | 0.596 |
| No figure cards (`--no-visual`, run `20261128T162836Z-novisual`) | 0.000 | 0.188 | 0.073 | 0.400 | 0.517 |

Linked captions are covered by figure cards rather than prose chunks, so removing the cards also removes captions from prose search. The middle row isolates the generated descriptions: without them, most figures are still found within the top 10, but rarely first. For text, table and scan questions, recall at every k is unchanged by either change. Text MRR@10 moves slightly, from 0.798 to 0.810, because figure cards no longer compete for the top ranks.

### 4.3 Lexical AND vs OR

With `FF_FTS_MATCH=all` (`websearch_to_tsquery`), lexical region R@10 falls to 0.311, against 0.889 for OR (run `20261128T162847Z`). Natural-language questions rarely have every term in one chunk. Hybrid is barely affected (region R@10 0.956 in both), because the dense list carries it.

### 4.4 Misses (hybrid, not in top 10 at region level)

- **q027** (NACA chart 20, total-pressure ratio across a normal shock, p. 60): the parser linked the "CHART 19" caption to this figure. The describer took that caption as context and described the chart as chart 19, even though the y axis it read was Pt2/Pt1. A wrong caption link therefore contaminates the generated text (§6.4).
- **q028** (NACA TABLE II values for M = 1.25–1.30, p. 23): this is the scanned dense table that collapses into 1–2 rows of space-packed numbers (stage-1 failure #4). All TABLE II pages look alike to both indexes; in hybrid mode, p. 22, 40 and 13 rank first.

Lexical mode additionally misses two NACA figure questions (q025, q026) and the conversion-factor table (q029); it also misses q027 and q028 like hybrid. Their captions and printed text are OCR-garbled ("calorie imperfeetions", "shoek"), which defeats exact term matching; the dense list recovers them.

## 5. Dev set status

`eval/dev.jsonl` was drafted during this stage from the extracted evidence: page plus region per gold item, several gold items where the answer sits in two places. **It has not been reviewed.** Please check the labels (`reviewed: false` → `true`). There is no held-out split yet; the CLI refuses held-out questions without `--allow-held-out`.

## 6. Incidents found on the real library, and what changed

### 6.1 NUL character in a model reply failed a build

One NACA chart description contained `\u0000`, and Postgres `jsonb` rejects it. The exception propagated and failed the NACA build. The previous build stayed active, so the activation invariant held, but a single model reply must not fail a build.
- Fix: NUL is stripped from every model output, error and usage value.
- A `DataError` while storing one description now marks only that figure `failed`.
- The 19 lost replies are counted in §3.
- Covered by `test_nul_characters_are_stripped_from_model_output`.

### 6.2 Over-long table cells were duplicated

For a row with one long cell, the chunker repeated the whole cell in every window. On NACA, this produced 6,173 table-row representations instead of 440. Index validation caught it: 4 of 5 self-retrieval samples failed, the build was marked `failed`, and the previous build stayed active.
- Fix: the first cell is repeated as a row label only when it is short; otherwise the row text itself is split.
- Covered by two new unit tests.
- The chunker version became `chunk-v2` (and `chunk-v3` after the final review), and every document was reindexed.
- This was also found independently by the code review (§7).

### 6.3 Filtered HNSW lost recall across index versions

Each reindex adds new vectors for identical texts to the same table and HNSW graph. Searching a set of older (superseded) index versions, HNSW and an exact scan returned different top-50 lists for 36 of 45 dev questions at `ef_search` 100, and 26 of 45 at 400. On today's active versions they agreed on 45 of 45, but that is not stable.
- An eval run made before this was found showed dense and hybrid numbers 0.04–0.07 lower at R@1 region, for no content reason.
- Fix: exact search is now the default (§1, change 4), and the eval report records `dense_search`.
- All numbers in §4 are from exact search.
- The ablations rebuild and then restore the indexes for the three documents with figures. A hybrid-only run on the restored, final indexes (`20261128T163723Z`) reproduced the hybrid baseline exactly. Lexical and dense were not re-run on the final indexes; their numbers come from `20261128T162825Z`, on indexes with identical chunk text.

### 6.4 Caption context can mislead the describer

See q027 above. The describer is told the caption as context, and a wrong parser caption link shapes the description. The description is marked as generated, and the crop stays the evidence. Stage 3 should send the crop, not only the description.

## 7. Code review

An independent, read-only code review checked the stage-2 code mid-stage. It reported 2 bugs, 5 risks and several nits. Each was checked against the code and fixed with a test:

| Finding | Fix |
|---|---|
| Over-long cells duplicated (bug) | §6.2 |
| A result without a region fell back to a page-sized bbox and counted as a region hit (bug) | `bbox` is now `null`; region matching rejects it |
| `enrich --rebuild` past the cap, or in local-only mode, overwrote `ok` descriptions | no downgrade of `ok`; cache served before policy |
| The OR tsquery re-parsed lexemes and split compound terms | lexemes are cast to `tsquery` instead |
| "Printed" verification accepted any number in `y_text` | the claimed value must itself be printed and agree with `y_text` |
| Usage and cost were lost when the budget ran out mid-call | kept and re-raised with the error |
| The self-retrieval check could use HNSW | exact scan forced |
| Nits: lexical lists of different FTS configs concatenated; classifier label not marked derived; `activate_checked` didn't check its index; `eval` dir clash within one second; `enrich` exit code ignored index failures | all fixed |

The API still holds a pool connection while embedding a query (about 50 ms); this is left as is.

A second, final read-only review of the finished stage confirmed the earlier fixes and the live invariants:
- every active index version is referenced by `active_indexes`;
- every active build has an active index of that build;
- exact dense search cannot use HNSW;
- templates are autoescaped.

It found the following:

| Finding | Outcome |
|---|---|
| A NUL in a refusal or error detail could still fail a build (same class as §6.1) | `_attach` strips NUL from every detail; integration test |
| An exception in the result loop still paid for every queued call (`shutdown(wait=True)`) | queued calls are cancelled on error |
| A long table caption or footnote was repeated in full in every row group, exceeding the budget | each capped at a third of the budget (`chunk-v3`); unit test |
| A `printed` point without `y_text` passed if `y` equalled an axis tick | `printed` now requires `y_text`, whose numbers must all be printed, with `y` among them; unit test |
| Exact search had no tiebreak at the LIMIT boundary | `representation_id` tiebreak |
| Nits: `already_ok` counts on the `only_missing` path; NUL in a search query caused a 500; reversed gold bboxes never matched; cost cap without prices never trips | counted; stripped; rejected on load; warning logged |
| The description cache key ignores the prompt context (caption, heading, printed text), so fixing a wrong caption link later still serves the description written under the wrong caption (§6.4) | **decided (B, 2026-11-28)**: the context becomes part of the cache key, with a free backfill of existing results and a stale-description fallback. Scheduled as the first step of stage 3 (`docs/stage-3-plan.md` §0) |

## 8. Pending (not executed in this stage)

- **Owner review of `eval/dev.jsonl`.** Until then, §4 is provisional.
- UI screenshots of the figure panel and search page.
- Cost estimates: set `FF_VLM_PRICE_INPUT_PER_MTOK` / `FF_VLM_PRICE_OUTPUT_PER_MTOK` to turn them on.
- Superseded index versions are kept for rollback and never pruned. On 2026-11-28 the `embeddings_768` table held 15,897 rows: 1,058 in active index versions, 8,187 in superseded ones, and 6,652 in the failed `chunk-v1` NACA index (§6.2). `builds reap --gc` would remove the failed ones. A retention policy (for example, keep the last N per build) is open.
- Table crops are not sent to the describer (decision 7). Superscript-flattened and collapsed scanned tables stay weak in text (q028).
- Model pre-download in the image (`HF_HUB_OFFLINE`): the API container fetches BGE on its first search.
- Only the `openai` describer is implemented; others raise a clear error.
- Throughput and latency figures above are single observations, not benchmarks.

## 9. Reproduce

```bash
docker compose up -d postgres seaweedfs --wait && uv sync && uv run figurefootnote migrate
uv run pytest                                              # 120 tests, no provider calls
# with FF_VLM_PROVIDER=openai, FF_VLM_MODEL=gpt-5.4-mini-2026-03-17 and a key in .env:
uv run figurefootnote ingest data/arxiv/attention-1706.03762v7.pdf --document-key attention-is-all-you-need --rebuild
uv run figurefootnote search "What BLEU score does the big Transformer get on EN-DE?" --document attention-is-all-you-need
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl --no-visual
FF_INDEX_GENERATED_DESCRIPTIONS=false uv run figurefootnote reindex --document attention-is-all-you-need   # ablation
```
