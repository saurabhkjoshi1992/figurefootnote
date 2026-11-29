# Stage 3 report: cited multimodal answers and the evidence UI

Date: 2026-11-29. Plan: [docs/stage-3-plan.md](../stage-3-plan.md) (approved 2026-11-28).

Host: the same as stages 1–2 (aarch64, 8 vCPU, 30 GB RAM, **no GPU**), Postgres 17 with pgvector 0.8.7.

Models:
- Answers: OpenAI `gpt-5.4-2026-03-05`, a dated snapshot, `reasoning_effort=medium`. Every stored response records the model OpenAI served; all report that same snapshot.
- Unchanged from stage 2: `bge-base-en-v1.5` @ `a5beb1e3…`, the figure classifier @ `f859dfbf…`, and figure descriptions by `gpt-5.4-mini-2026-03-17`.

Everything marked **executed** was run on 2026-11-29 and its output observed. Latencies are single observations on a shared host, not benchmarks. The dev set's 45 answerable questions were approved by the owner on 2026-11-29, after an external gold-box check and the fixes it called for (§5); the 8 unanswerable questions are not yet reviewed.

## 1. What was built

| Area | Where |
|---|---|
| Description cache keyed on prompt context (decision B): fingerprint, stale fallback, no-downgrade rule, one-off backfill | `migrations/0004_description_context.sql`, `enrich/enrich.py`, `enrich/describer.py` |
| Schema: collections, answers (evidence package, pinned versions, validation, usage), citations, the eval answer cache | `migrations/0005_answers.sql` |
| Shared provider plumbing: call budget, error type, local-only policy, OpenAI chat client | `providers/` |
| Answer contract and strict output schema | `answer/contract.py` |
| Context packing: verbatim evidence text, derived notes, image priority, suspect tables | `answer/package.py` |
| Deterministic citation validation and statuses | `answer/validate.py` |
| Fake and OpenAI answer providers | `answer/providers.py` |
| Orchestration: retrieve, pack, call, validate, one repair, store | `answer/service.py`, `answer/repository.py` |
| Answer evaluation: key facts, abstention, gold citation, citation validity | `answer/evaluation.py`, `eval/dev.jsonl` |
| Collections as a scope | `collections_repo.py`, `retrieval.py` |
| CLI: `ask`, `answers show`, `collections …`, `eval answers`, `enrich --backfill-context`, `search --collection` | `cli.py` |
| API/UI: `POST/GET /api/answers`, `/ask`, `/answers/{id}`, a collection selector on `/search`, a write pool for answers only, a per-process answer limit | `api/app.py`, `api/templates/` |

### Changes against the plan, decided during implementation

1. **Packing builds its own evidence text instead of reusing `_expand`'s context.** For tables, stage 2's context held only the caption and header rows, so an answer about "East headcount" had no number to quote and the quote check could never pass. A table item now carries its captions and the whole table text, or, when that does not fit the budget, the header rows plus the matched row groups. Passages carry their own elements' text, figures their captions and printed text. Generated descriptions are always separate *derived notes*.
2. **`context_sha256` is `text`, not `char(64)`.** An empty `char(64)` is stored as 64 spaces, which would leak into every image-only (classification) key.
3. **The size/class filter now runs before the policy check** for descriptions, so a figure that would never be described gets no stale fallback. In local-only mode, such figures now show `skipped_filter` instead of `skipped_policy`.
4. **`answer_citations` has `build_id` and `claim_ord`.** `build_id` keeps the `?build=` link without parsing jsonb; `claim_ord` is part of the primary key.
5. **The answer settings stay unset in code** (as for the describer: empty = feature off, questions stored as `policy_blocked`). They are set in `.env`.
6. **The `/ask` form is parsed with the standard library**, because `python-multipart` is not installed and adding a dependency was not approved. Form posts from another origin are refused (403).
7. **The answer concurrency limit covers every answer request**, not only hosted ones; it is simpler and errs on the safe side.
8. **The validator checks the answer prose too**, not only the structured claims (added after the code review, §7). The validator version is part of the eval cache key.
9. **Search-style dev prompts get no key facts.** Of the 45 stage-2 questions, the 18 phrased as search queries (e.g. "Prandtl-Meyer expansion") have no single fact an answer must contain. They still count for citation validity, status distribution and gold citation.
10. **The eval-cache index reads `WHERE cached`**, where `cached` is a generated column that already includes `source = 'eval'`; equivalent to the plan's `WHERE source = 'eval' AND cached`.
11. **`ask` exits 3** when no verified answer was produced (`citation_failed`, `no_evidence`, `policy_blocked`, `budget_exceeded`, `provider_error`), 2 on bad input, 0 otherwise.
12. **The Dockerfile installs dependencies from `pyproject.toml` and `uv.lock` alone.** `README.md` used to be copied into the dependency layer, so any README edit re-downloaded every dependency on the next image build. It is now copied with the source (hatchling needs it only to build the project). Measured: a build with an edited README took 12 s, with the dependency step cached.

## 2. Executed checks

| Check | Result |
|---|---|
| `uv run ruff check . && uv run ruff format --check .` | clean |
| `uv run pytest` (unit, models, integration; fake providers; no provider calls) | **185 passed** (120 from stage 2, 65 new) |
| Database backup before migrating the real library | `pg_dump` of the whole database (60 MB), kept outside the repository |
| `figurefootnote migrate` on the real library | 0004 and 0005 applied; only the new 7-column cache key remains on `annotation_results` |
| `enrich --backfill-context` | 51 of 51 description results backfilled; 0 unlinked; 0 whose linked builds disagree on the context |
| `enrich --rebuild --no-reindex` with `FF_VLM_MAX_CALLS_PER_RUN=0` | 51 of 51 descriptions served from the cache (6 attention, 44 NACA, 1 report); **0 model calls**, 0 context changes, 0 stale fallbacks |
| Provider smoke test (`ask`, real key) | fixture table question: `answered`, "1,110", 2 citations, quotes verified, 9.1 s, 2,119 + 207 tokens. Chart question: `answered`, "111 USD m", figure cited, 9.4 s, 2,124 + 295 tokens |
| `eval answers` on the dev set (§4) | 53 questions, 53 HTTP attempts, 0 repairs |
| Image ablation (`--kinds figure,table --no-images`) | 25 questions, 25 HTTP attempts |
| API against the real library (`figurefootnote serve`) | `POST /api/answers` → 200, `answered`, source `api`. The citation chip on `/answers/{id}` links to `/documents/…/pages/8?build=<pinned>#el-<id>`; that page returns 200 and contains the element. `/ask` 200; `GET /api/answers/{id}` 200; a cross-origin form post 403 |
| Container check (`docker compose --profile app up -d api`, image rebuilt once with the new layer order in 140 s) | `migrate`: nothing to apply. In the container: `/healthz` 200; `POST /api/answers` → `answered` in 11.4 s, 1 attempt, served `gpt-5.4-2026-03-05`; the citation chip's page (`?build=<pinned>`) 200 and contains `#el-<id>`; `/ask`, `/search`, `GET /api/answers/{id}` 200; unknown answer 404; crop served as `image/png`; empty question 400; cross-origin form 403; the process runs as the non-root `app` user; BGE loaded from the `models` volume (no download) |
| Gold-label check from the owner (§5) | applied to `eval/dev.jsonl`; `eval retrieval` re-run (run `20261129T055302Z`) |
| Independent verification (a separate agent; no file edits, every call cap at 0) | migrations, the description cache (0 calls, 51/51), budget and local-only handling, the eval cache (0 calls, 53 hits, metrics identical to §4.1 and §5), collections, every API status code, the origin check, citation links landing on the highlighted element, and the validator rules: all as specified. It found that call caps exported in the shell leaked into the test settings (28 tests failed under `FF_*_MAX_CALLS_PER_RUN=0`); `tests/conftest.py` now pins them, and the full suite passes with those caps exported (185 passed) |

Calls to OpenAI for answers in this stage: **135 HTTP attempts** (2 smoke, 53 pre-review eval, 53 final eval, 25 ablation, 1 local API check, 1 container check). No answer call needed a retry. Cost was not estimated, because no prices are configured.

## 3. The description cache on the real library

- **Free switch-over.** Measured above: the backfill stored a context for all 51 results, and a full re-enrichment made 0 calls.
- **q027.** NACA p. 60's figure is now stored under its wrong "CHaRT 19…" caption. Once the caption link is fixed (a parser or linker issue, not in this stage), a rebuild misses the cache for that figure only and describes it again.
- **Not observed on the real library:** a context change, a stale fallback, a re-description. These paths are covered by integration tests (`tests/test_integration_description_context.py`): a changed caption makes exactly one call; with a cap of 0 or in local-only mode the previous description stays as `ok_stale_context`, visible in figure cards, answer context and the inspector; a backfill after GC still finds a linked element.

## 4. Answer evaluation

Dataset: `eval/dev.jsonl`, sha256 `44e8d05673a93e71…` when the runs below were made. After the owner's approval only the `reviewed` flags changed (sha256 now `8c575d14bf724973…`); re-running both evals on it (`20261129T065350Z`, `20261129T065401Z-answers`) gave identical metrics with **0 calls and 53 cache hits**. 53 questions. 45 answerable (16 figure, 9 table, 14 text, 6 scan; 28 with key facts) and 8 unanswerable. Settings: hybrid retrieval, top-k 8, text budget 2,000 BGE tokens, 4 images of at most 1,600 px, one repair, validator `validate-v2`.

### 4.1 Final run (`20261129T055318Z`)

| Metric | Value |
|---|---|
| Status | answered 30, answered_with_warnings 13, insufficient_evidence 10 |
| **Citation validity**, first request and final | **1.000** (156/156); 43 of 43 answers with every citation valid; 0 repairs needed |
| Gold region cited (answered questions) | 0.954 (41/43); gold page cited 1.000 (43/43) |
| Gold region in the evidence sent | 0.956 (43/45) |
| Key-fact accuracy | 1.000 (28/28) |
| Abstention on unanswerables | 1.000 (8/8) |
| False abstention on answerables | 0.044 (2/45) |
| Quotes verified | 0.884 (145/164) |
| Claims whose numbers appear in the cited evidence | 0.831 (54/65) |
| Latency per answer (median / max) | 6.5 s / 41.3 s |
| Prompt tokens (median / max / total) | 6,209 / 12,119 / 309,010 |
| Completion tokens (median / max / total) | 414 / 2,549 / 37,097 |

By gold kind:

| Kind | n | Status | Gold region cited | Key facts |
|---|---|---|---|---|
| figure | 16 | answered 8, with warnings 7, insufficient 1 | 15/15 | 2/2 |
| table | 9 | answered 5, with warnings 3, insufficient 1 | 8/8 | 8/8 |
| text | 14 | answered 13, with warnings 1 | 13/14 | 13/13 |
| scan | 6 | answered 4, with warnings 2 | 5/6 | 5/5 |
| unanswerable | 8 | insufficient 8 | – | – |

What the numbers do and do not say:
- **Citation validity is 1.000 because the model never cited an ID it was not given.** That is the exit check. Validity alone says nothing about whether a cited item supports the sentence. The quote, number and prose checks below measure that, and they are where the warnings come from.
- **Both false abstentions are retrieval misses.** The gold region was not among the 8 items sent, and the model correctly said the evidence was insufficient:
  - **q027** is the wrong caption link (stage-2 §6.4);
  - **q028** is the collapsed scanned TABLE II (stage-1 failure #4).
- **The two gold-citation misses** were answered correctly from another region:
  - **q033** cites the equation list from the page text rather than the gold paragraphs;
  - **q037** cites a different region of the scanned page.
- **Key-fact accuracy (28/28) is on easy facts.** Most are single numbers or names from one passage, so it is a sanity check, not a hard benchmark.

### 4.2 Why answers carry warnings (final run)

| Warning | Count |
|---|---|
| A quote is not in its item's text | 10 |
| A claim's numbers are not in its cited evidence | 8 |
| An answer sentence's numbers are not in its cited evidence | 4 |
| A quote is too short to verify (< 8 characters and < 2 words) | 4 |
| No quote for a text item | 2 |
| A prose marker that no claim cites | 2 |

The unverified quotes fall into three groups:
1. **Elided fragments.** The model joins non-adjacent fragments with "…" (q015: "linearly project the queries, keys and values h times … perform the attention function"). The validator checks the whole string, so these never match. Splitting a quote on "…" and checking each fragment would fix this; it needs another paid run to measure, so it is pending.
2. **Quotes read from the image.** For figures, the model quotes axis labels it read in the crop ("Mach number, M₁", "Total temperature, Tt = 1000°R …"). The OCR'd caption text differs ("Cíxrr 15.-- Effect of calorie imperfeetions"). The validator correctly does not verify these against text.
3. **Re-typed table rows.** The model re-types a table row with pipes, which differs from the stored text (q012).

The unsupported numbers are mostly chart values the model read from the crop rather than from text, for example NACA chart curves.

### 4.3 What sending images buys (figure and table questions only)

The same 25 questions, with and without images (`20261129T055318Z` vs `20261129T060303Z-answers-noimages`):

| | With images | Without images |
|---|---|---|
| Status | answered 13, with warnings 10, insufficient 2 | answered 9, with warnings 13, insufficient 3 |
| Gold region cited (answered) | 23/23 | 21/22 |
| Gold region in the evidence sent | 23/25 | 22/25 |
| Key facts | 10/10 | 10/10 |
| Claims with supported numbers | 39/49 | 43/46 |
| Prompt tokens (median / total) | 6,920 / 159,645 | 2,629 / 63,515 |
| Latency (median) | 13.3 s | 10.8 s |

On this small set, images cost about 2.6× the prompt tokens. In return they give fewer warnings and one fewer abstention (q026, a NACA chart, is answered only with its crop). Key facts do not separate the two, because the 10 figure and table key facts here are answerable from text.

Without images, a figure that has neither a caption nor printed text carries nothing and is dropped from the package. That is why "gold region in the evidence" falls by one.

"Claims with supported numbers" rises without images for a mundane reason: the model makes fewer numeric claims it cannot back with text.

### 4.4 The pre-review run (`20261129T053103Z`)

This run used validator v1, which checked only the structured claims, not the answer prose, and the labels before the owner's check. Its results:
- status: answered 33, with warnings 9, insufficient 11;
- citation validity 1.000 (152/152);
- key facts 26/27;
- abstention 8/8;
- false abstention 3/45, including q010's false premise, which was then rewritten (§5).

Between the two runs, 7 statuses changed:
- q010 is now answered;
- q005 lost its warnings: the fresh call quoted correctly, while the earlier answer contained a garbled "ε" (`\x03b5`) that broke both quotes;
- q012, q015, q029, q030 and q036 gained warnings from v2's prose and short-quote checks.

## 5. Dev set status

- **Stage-3 additions:** `key_facts` on 28 questions; 8 unanswerable questions (u001–u008), most of them topically close to the library. All are `reviewed: false`.
- **Gold-box check from the owner.** On 2026-11-29 the owner supplied an external check of the 45 stage-2 questions against crops of the source PDFs. It found:
  - 34 correct;
  - 5 boxes to fix: q015's wrong panel, q036's box cutting through the footnote, and q038/q039/q045 fitted too tightly;
  - 2 gold sets incomplete (q043, q044);
  - 1 false premise (q010: Table 2 gives no FLOPs for ByteNet);
  - 3 not checkable, because the `report` fixture was not among the checked files.

  All fixes were applied as specified (`eval/README.md`). q040–q042 are about the generated fixture; their ground truth is `tests/fixtures/make_fixtures.py`, and q041's value was checked against the rendered crop.
- **Approved.** The owner then marked q001–q045 `reviewed: true` (2026-11-29). u001–u008 (and the 28 key facts, which the check did not cover except q013, q029 and q038) are not part of that approval.

Retrieval after the label fixes (hybrid, run `20261129T055302Z`, 45 answerable questions):

| R@1 region | R@5 region | R@10 region | MRR@10 region |
|---|---|---|---|
| 0.622 | 0.911 | 0.956 | 0.746 |

These are not comparable one-to-one with stage 2's table: the gold sets of q015, q043 and q044 changed, and q010's question changed.

## 6. Observed failures

1. **Retrieval misses become abstentions.** q027 (wrong caption link) and q028 (collapsed scanned table) never reach the evidence, so the model abstains. This is correct behaviour, and it puts the remaining work in parsing and linking, not in the answer stage.
2. **Quotes from images and elided quotes are counted as unverified** (§4.2). The quote-verified rate (0.884) understates what the model saw, but it never overstates what the text supports.
3. **Long tail of latency.** The 41 s maximum is q019, a NACA chart question sent with 4 crops of up to 1,600 px: 9,095 prompt and 2,412 completion tokens.

## 7. Code review

An independent read-only review of the stage (a separate agent; it ran the unit tests only) found no SQL interpolation of input, no XSS, no secret leakage, and a correct no-downgrade matrix and eval-cache key. It reported 15 findings. All 14 confirmed ones were fixed with tests:

| Finding | Fix |
|---|---|
| **Important:** only the structured claims were validated, not the prose users read (a wrong number in the prose passed as `answered`) | Prose is checked sentence by sentence: numbers against that sentence's cited items, sentences with numbers or 4+ words need a marker, and prose markers that no claim cites are flagged. `validate-v2` is part of the cache key; the final eval was re-run with it |
| **Important:** `--backfill-context` would abort with a unique violation (rolling everything back) if `enrich` ran between `migrate` and the backfill | Such results are skipped and reported as `superseded`. `enrich` warns while un-backfilled results remain |
| **Important:** after the image-capability fallback, figures were still validated as if the model had seen them, and the repair resent the images | Items lose their images before validation and repair; the UI marks those images "not sent" |
| The backfill could take its context from a stale link | Only `ok` links are used |
| The write pool was smaller than the answer limit, and both connections were held during the provider call | The write pool is sized to the limit, and the write connection is taken only to store the answer |
| A failed repair discarded the first answer | The first answer is kept as `citation_failed`, with the repair error recorded |
| Markers such as `[E1 E99]` or `[E1-E3]` escaped the ID check | Any bracket naming an E-id that is not a well-formed marker is a hard error |
| Quotes such as "the" counted as verified | Quotes under 8 characters and 2 words are `too_short` and unverified |
| "1990-1995" was read as 1990 and −1995 | Digit-hyphen-digit is read as a range |
| A 200 response with a non-JSON body, or a provider bug, crashed `ask` | It becomes `provider_error` |
| `POST /ask` could be triggered from another site | Cross-origin form posts are refused (403) |
| Tests: the 503 path never hit semaphore contention; the local-only stale test passed without local-only | A real contention test; a hosted-labelled fake that asserts `FF_LOCAL_ONLY` |
| The first-request validity metric could count the repair | It uses the first request, errors included |
| *(no change)* Migration 0004 drops the old constraint `IF EXISTS` | Verified on the live database: only the new key exists |

## 8. Pending (not executed in this stage)

- **Review of the unanswerable questions u001–u008 and of the key facts** (q001–q045's gold evidence is approved).
- **Elided-quote verification** (§4.2), which needs one more paid eval run to measure.
- **UI screenshots** of `/ask` and `/answers/{id}` (screenshots were blocked in stage 2 as well).
- **Prices.** Set `FF_ANSWER_PRICE_INPUT_PER_MTOK` / `…_OUTPUT_PER_MTOK` to record cost estimates and enable `FF_ANSWER_MAX_COST_PER_RUN`.
- **A database role** limited to `answers` and `answer_citations` for the API's write pool.
- **Answer admission control** beyond the per-process limit (queues, deadlines, Retry-After) is stage 4, as are vLLM/Ollama adapters and streaming.
- **Retention of eval answers.** Re-runs with a new validator or settings add rows; nothing prunes them.
- **The plan's ~8 unanswerables** are 8; none is a false-premise question, and q010's false premise was rewritten rather than kept.

## 9. Reproduce

```bash
docker compose up -d postgres seaweedfs --wait && uv sync && uv run figurefootnote migrate
uv run pytest                                              # 185 tests, no provider calls
uv run figurefootnote enrich --backfill-context            # once, before any `builds reap --gc`
FF_VLM_MAX_CALLS_PER_RUN=0 uv run figurefootnote enrich --rebuild --no-reindex   # expect 0 calls
# with FF_ANSWER_PROVIDER=openai, FF_ANSWER_MODEL=gpt-5.4-2026-03-05 and a key in .env:
uv run figurefootnote ask "What is the headcount in the East region?" --document report
uv run figurefootnote collections create demo && uv run figurefootnote collections add demo report
uv run figurefootnote ask "Quarterly revenue of North in Q4" --collection demo --json
uv run figurefootnote eval answers --dataset eval/dev.jsonl          # ≤150 attempts; re-run: cache hits
uv run figurefootnote eval answers --dataset eval/dev.jsonl --kinds figure,table --no-images
uv run figurefootnote serve                                          # /ask, /answers/{id}
```
