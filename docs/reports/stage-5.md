# Stage 5 report: held-out evaluation, operational checks, reproducible release

Date: 2026-11-29. Plan: [docs/stage-5-plan.md](../stage-5-plan.md) (parts A–E, approved the same day). Release notes: [docs/releases/0.1.0.md](../releases/0.1.0.md).

Host: aarch64, 8 vCPU, 30 GB RAM, **no GPU**; Postgres 17 with pgvector 0.8.7; SeaweedFS 4.55.

Everything marked **executed** was run on 2026-11-29 and its output observed. Timings are single observations on this host.

Owner decisions for this stage:
- **Stage 4's local adapters and streaming:** deferred until a GPU host exists. Everything built now must let them plug in without breaking anything.
- **Held-out questions:** I draft them and the owner reviews them, over the current library plus 1–2 new PDFs. The owner chose ResNet (arXiv 1512.03385v1) and NTRS 19930081453 (NACA TN 708).
- **Models:** a prefetch command, with containers running offline.
- **Daily call cap for the API:** 500 (set in `.env`).

## 1. What was built

| Part | What | Where |
|---|---|---|
| A | Provider registry. Each backend has a profile (hosted or local, image support, limits on images and evidence) and factories for its answerer and describer. A profile can only tighten the FF_* limits; a text-only backend gets text-only packages | `providers/registry.py`, `answer/package.py` (`limits_for`) |
| B | Per-backend admission control: FIFO queue, queue deadline, 429 + `Retry-After`, a disconnect watcher, a per-answer deadline, and a daily call cap with in-flight reservations | `providers/admission.py`, `providers/base.py`, `providers/openai_chat.py`, `api/app.py` |
| B | Load test using a fake provider | `scripts/loadtest.py` |
| C | Library manifest (sources, sha256s, recipes) and fetch script; two new documents; 31 held-out questions, frozen | `eval/library.json`, `scripts/fetch_library.py`, `eval/held_out.jsonl` |
| C | False-premise scoring; key facts in scientific notation | `answer/evaluation.py` |
| D | Readiness (`/readyz`, `figurefootnote doctor`), pinned-model fetch and verify, `HF_HUB_OFFLINE` containers, images pinned by digest | `ops.py`, `compose.yaml`, `Dockerfile` |
| D | Backup (pg_dump from one snapshot + bucket mirror) and restore drill into a separate project | `scripts/backup.sh`, `scripts/restore.sh`, `portable.py` |
| E | Content-addressed evidence key, cache export/import, clean-copy reproduction, release notes | `answer/package.py`, `portable.py`, `scripts/reproduce.sh`, `release/0.1.0/`, `docs/releases/0.1.0.md` |
| – | Validator v3, then v4: elided quotes checked fragment by fragment, every fragment included | `answer/validate.py` |

### Changes against the plan

1. **The profile field for evidence text is `max_evidence_tokens`**, not a model context size. `default_max_concurrent` was dropped: per-backend limits belong to admission control (B).
2. **The daily call cap** (`FF_ANSWER_MAX_CALLS_PER_DAY`) was added in B to close the spending gap raised in the API-usage review. The owner set it to 500.
3. **Cached eval answers are served before the policy check**, like cached figure descriptions. A reproduction with no keys can then still evaluate. This applies only to `eval` answers: API and CLI answers are never served from the cache.
4. **Index validation: "sibling ties".** A self-retrieval miss where every higher-ranked chunk is another chunk of the same evidence element is no longer a failure. NACA TN 708's scanned table failed ingestion on this (§6.1). Misses against unrelated chunks still fail, and the separate alignment check still catches misattached vectors.
5. **Validator v4.** The code review (§8) showed that v3 dropped short fragments of an elided quote. The dev baseline was re-measured (§5).
6. **The Dockerfile keeps `uv sync --frozen`**, so its cached dependency layer stays valid. The lockfile check (`uv lock --check`) runs in `reproduce.sh` instead.
7. **The held-out run waits for owner review** (§4), as the plan requires. It is the one exit check not executed in this stage.
8. **`scripts/reproduce.sh` runs the pipeline on the host with `uv`** in an isolated Compose project (only Postgres and SeaweedFS in containers). It does not build the app image or run `models fetch` in a container as the plan said. The image path was checked separately by the container check (§2).

## 2. Executed checks

| Check | Result |
|---|---|
| `uv run ruff check . && uv run ruff format --check .` | clean |
| `uv run pytest` (no provider calls; fake providers) | **220 passed** in 5 min 48 s (205 after part B; 12 more for C–E and the review fixes; 3 for the end-user fixes in §9) |
| Part A: a fake local backend registered only in a test | Works through `ask`, the API (built from settings), `eval answers` and enrichment in local-only mode, with no other code change |
| Part A: OpenAI unchanged | A 0-call dev `eval answers` re-run gave 53/53 cache hits and identical metrics |
| Part B: load test (§3) | All 429s carry `Retry-After`; at most 6 requests admitted per burst (2 active + 4 waiting) |
| Part B: a client disconnecting while queued (raw ASGI test) | HTTP 499, no provider call, queue left within 10 s |
| Description cache across builds | NACA TN 708's re-ingest after the validation fix: 14/14 descriptions from the cache, 0 calls |
| `figurefootnote models fetch` with `HF_HUB_OFFLINE=1` | All four pinned models load from the cache. Docling's table tag `v2.3.0` resolves to the pinned commit `fc0f2d45…` |
| Container check: `docker compose --profile app up -d --wait api` | `models` fetched and verified all four models into the volume; the API became **healthy** on its `/readyz` healthcheck; every readiness check passes; a search works with `HF_HUB_OFFLINE=1` |
| Backup (`scripts/backup.sh`) | Database dump 62 MB, 814 objects (401 MB), sha256 manifest |
| Restore drill (`scripts/restore.sh`) into `ff-restore` | All 21 tables match their row counts, all 814 objects pass sha256, `doctor` reports ready, and dev retrieval is **identical** to the original. 30 s. The main stack was untouched and the project torn down |
| `restore.sh BACKUP figurefootnote` | Refused (exit 2): the drill only uses `ff-restore*` projects |
| Library rebuild (`scripts/fetch_library.py`) | All 9 documents match their pinned sha256. The derived scans and fixtures regenerate byte-identically |
| Clean-copy reproduction (`scripts/reproduce.sh --seed .`), from the working tree as a commit would contain it, no API keys, every call cap at 0 | **Reproduced** (11:12–11:39, about 26 min, most of it parsing the 70-page NACA scan): the lockfile matched (`uv lock --check`); 4/4 pinned models verified; 9/9 library PDFs sha256-checked; 147 cached figure results imported; 9/9 documents ingested with **0 describer calls**; dev retrieval and dev answer metrics **identical** to `release/0.1.0/metrics/`; **0 answer calls**, 53/53 cache hits; the isolated project removed. The copy predates the end-user fixes in §9, which change no extraction, retrieval, answer or eval code |
| Dev answer baseline, validate-v4 (§5) | 53 calls, cap 150 |

## 3. Admission control and load test

`scripts/loadtest.py`, run `20261129T084535Z`. It used a fake model with 2 s latency and no OpenAI calls, and the default limits: 2 active, 4 waiting, 10 s queue timeout.

| Clients | Requests | 200 | 429 | ok p50 / p95 (s) | 429 p50 (s) | Retry-After | answers/s |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | 0 | 2.21 / 2.21 | – | – | 0.45 |
| 2 | 8 | 8 | 0 | 2.21 / 2.21 | – | – | 0.91 |
| 4 | 8 | 8 | 0 | 4.22 / 4.42 | – | – | 0.95 |
| 8 | 16 | 6 | 10 | 4.23 / 6.44 | 0.20 | 6 | 0.93 |
| 16 | 32 | 6 | 26 | 4.24 / 6.45 | 0.21 | 6 | 0.93 |

Search, which encodes each query with BGE on the CPU, ran at 17 requests/s with 1 client and peaked at about 33 requests/s with 4–8 clients. The load-test clients do not honour `Retry-After`; they retry at once, which is why there are so many 429s. Those 429s cost 0.2 s and no provider call.

## 4. Held-out set (drafted, frozen, awaiting owner review)

**The new documents:**
- **ResNet** (`resnet-1512.03385`): 12 pages, born-digital. 8 figures, 7 of them described (7 calls).
- **NACA TN 708** (`naca-tn-708`, 1939): 17 typewritten pages with a noisy OCR text layer, a scanned table and 8 chart pages. 16 figures, 14 described (14 calls).

**`eval/held_out.jsonl`:** 31 questions, frozen at sha256 `62181fd623518f02…`.

| | Questions |
|---|---|
| Answerable | 25: 8 ResNet, 8 TN 708, 9 new questions on the existing library |
| Of which by kind | 10 text, 7 table, 5 figure, 3 scan |
| Unanswerable | 6, two of them false-premise (h026, h030) |

How the gold was made:
- Gold boxes for text came from the PDFs' own text layers.
- Figure and scan regions were measured on gridded renders.
- Scanned table values were read from the page image (TN 708 Table I: 1.410 and 1.899).
- Every box was checked on a contact sheet. Seven were widened after that check, and four key facts were tightened after the code review (§8).

**The system has never been run on these questions.** The official run happens once, after owner review.

## 5. Dev baseline over the stage

Dataset `eval/dev.jsonl` sha256 `8c575d14bf724973…`, 53 questions, 45 reviewed by the owner. The library has 9 documents.

| Run | Validator | Status (answered / with warnings / insufficient) | Citation validity | Gold region cited | Key facts | Quotes verified |
|---|---|---|---|---|---|---|
| `20261129T055318Z` (stage 3) | v2 | 30 / 13 / 10 | 156/156 | 41/43 | 28/28 | 0.884 |
| `20261129T094855Z` | v3 | 26 / 17 / 10 | 157/157 | 43/43 | 28/28 | 0.928 |
| **`20261129T110459Z`** (release reference) | **v4** | **26 / 17 / 10** | **161/161** | **42/43** | **28/28** | **0.868** |

All three runs: abstention on unanswerables 8/8, false abstention 2/45 (q027 and q028, retrieval misses).

- **v3** verified elided quotes by checking their fragments.
- **v4** stopped v3 from dropping short fragments ("the model was … not … accurate"). Quotes verified fell from 0.928 to 0.868: some quotes that v3 verified relied on dropped fragments.
- **Variation between runs:** each run is a fresh set of model outputs, so the status counts and gold-region counts also vary from run to run.
- **Library-wide dev questions:** after the two new documents were ingested, the three unscoped dev questions (q043–q045) can retrieve different evidence. The content-addressed cache correctly refused to reuse the old answers for q043 and q045.

## 6. Incidents found in this stage, and what changed

### 6.1 Index validation failed on a scanned table
NACA TN 708 failed ingestion with "self-retrieval: 1/5 not in top 3". The 22-row Table I is split into row groups that each repeat its caption and header, and the rows are almost all numbers. So one row group, used as a query, ranked its own siblings above itself. The alignment check had passed, so the vectors were correct. The rule now treats such "sibling ties" as reported, not failed (§1, change 4). A unit test covers the rule. On re-ingest the build activated, and its 14 descriptions came from the cache.

### 6.2 The disconnect watcher could survive cancellation
`request.is_disconnected()` runs in its own anyio cancel scope, which can absorb an outer `task.cancel()`. The watcher then polled forever and the server never shut down; the test suite hung. It now stops on a flag.

### 6.3 Killed test runs exhausted SeaweedFS volumes
Each test session uses a temporary bucket. Killed sessions left theirs behind, and SeaweedFS then refused writes ("Not enough data nodes"). The four leftover `ff-test-*` buckets were deleted; the `figurefootnote` bucket was not touched. `tests/conftest.py` now drops `ff-test-*` buckets older than 30 minutes, and pins the call caps so caps exported in the shell cannot leak into tests.

### 6.4 The `models` container lacked a dev-only dependency
The first container run of `models fetch` failed: it built its warm-up PDF with `reportlab`, which is a development-only dependency. It now uses pypdfium2 (a runtime dependency) to write a blank page. Building the Docling pipeline loads every model anyway.

### 6.5 A reproduction run was broken by editing its script mid-run
Bash reads a script as it runs it, and the first `reproduce.sh` run ended in a "syntax error" after the script was edited mid-run (§8, finding 12). Everything up to that point had worked: the library rebuilt, the caches imported, and all nine documents ingested with 0 describer calls. It was run again unedited (§2).

## 7. OpenAI usage in this stage

| Model | Calls | Input / output tokens | What for |
|---|---|---|---|
| `gpt-5.4-2026-03-05` | 108 | 628,551 / 76,996 | dev baselines: v3 (53), q043 and q045 re-answered after the library grew (2), v4 (53) |
| `gpt-5.4-mini-2026-03-17` | 21 | 23,954 / 21,287 | descriptions of the two new documents' figures |

The load test, restore drill, reproduction and all tests made no calls. Cost was not estimated: no prices are configured.

## 8. Code review

An independent read-only review covered the stage. It confirmed:
- the admission accounting (no leaked or double-released slots), and that the disconnect watcher always stops;
- the cache-before-policy ordering (eval only), and transactional, idempotent cache import;
- that the scripts act only on isolated Compose projects;
- that the relaxed self-retrieval rule cannot hide misattached vectors.

It reported 13 findings, all confirmed and fixed:

| # | Finding | Fix |
|---|---|---|
| 1 | **Important:** the daily cap counted only stored answers, so in-flight requests could overshoot it (up to about 72 calls per process in the worst case) | In-flight answers reserve their worst case (2 logical × 3 attempts × 2 = 12 calls). The cap is re-checked after admission, and reservations are released on every path. Cross-process slack is documented |
| 2 | **Important:** `/readyz` called the object store with the app's client (retrying for minutes) while holding a DB connection, so a hung store could exhaust the pool | Its own S3 client with 2 s timeouts and no retries, called before taking a connection; the pool wait is 2 s |
| 3 | An attempt could start with almost no time left and run past the deadline (a 1 s floor) | No attempt starts with under 1 s left; timeouts never exceed the time left; the test now asserts it |
| 4 | Validator v3 ignored short fragments of an elided quote, so meaning-changing elisions passed | v4: every fragment must be found |
| 5 | Held-out key facts `1e-4` / `10^-4` / `u+pv` also matched wrong answers; false-premise corrections were scored as failures | Numeric facts understand scientific notation; the facts were tightened; false-premise questions are handled by abstaining or by an answer with every correction fact |
| 6 | Admission was not FIFO: a newcomer could overtake a waiter | Ticket queue; the fast path only runs when nobody is waiting |
| 7 | Imported cached answers kept the exporting install's build IDs and links | Rewritten to the local active builds on import; foreign element anchors dropped; marked `imported` |
| 8 | The document title the model sees was not part of the evidence key | Added to `CONTENT_KEYS` |
| 9 | Backup row counts were read after the dump; the dump's sha256 was never checked; the retrieval comparison was optional | Counts and dump from one exported snapshot; sha256 checked before restore; the backup records a retrieval run that every drill compares against |
| 10 | `restore.sh` could be pointed at the main project, and its cleanup would then delete its volumes | Only `ff-restore*` projects are accepted |
| 11 | `models verify` passed a half-downloaded model | Requires its weight files to exist and resolve |
| 12 | The lockfile was never checked against `pyproject.toml` | `uv lock --check` in `reproduce.sh` |
| 13 | `metrics.json` did not record the dataset split | Both evals record `splits` |

## 9. End-user readiness (after an independent gap check)

A second independent agent followed the README as a new user would. It found that the project worked for its developers but not yet for someone with their own PDFs. Fixed:

| Gap | Fix | Checked |
|---|---|---|
| No end-user documentation; the README's Quick start ran the dev evals over documents a new user does not have (an unknown key silently gives empty scores) | `docs/USER_GUIDE.md` (setup, adding PDFs with uv or Docker, asking, reading answers, costs, privacy, troubleshooting); the README now opens with a 5-command "try it with your own PDF" path, and the dev route is separate | – |
| The Docker way to add a PDF was undocumented and untested since containers went offline | Documented. **Executed:** a fresh PDF ingested inside the `api` container in 23 s with `HF_HUB_OFFLINE=1`, found by search, then deleted through the container | yes |
| No way to delete a document | `figurefootnote documents delete KEY [--yes] [--keep-cache]`: versions, builds, objects, index rows, memberships, the stored answers that quote it, and its cached figure results. A dry run by default | integration tests; the container round trip |
| A document being ingested showed a red "none" badge; no feedback during long ingests | The library shows "ingesting…" (auto-refreshing) or "failed"; `ingest` prints what to expect and how to get progress (`-v`) | integration test |
| No per-document entry points; `/ask?document=` ignored; no feedback while answering | Per-document **ask / search / pages** links; `/ask?document=K&collection=C` pre-selects; the button shows "Answering…" | integration test |
| Stale header ("stage 3"); `.env.example` offered Anthropic/Gemini keys with no adapter and lacked OCR and parser settings | Header shows the version; the reserved keys are marked; the parser timeout and OCR-language settings are documented | – |

Not fixed (decisions for the owner): browser upload with background ingestion; a licence file.

## 10. Pending (not executed in this stage)

- **The official held-out run**, after owner review of `eval/held_out.jsonl`, and of the dev key facts and u001–u008, which the owner's earlier check did not cover. Its metrics and caches then join `release/0.1.0`.
- **Stage 4:** vLLM and Ollama adapters (a test shows the registry is ready for them), streaming, and a GPU load test.
- A database role limited to the answers tables for the API's write pool.
- Prices (`FF_*_PRICE_*`) for cost estimates.
- UI screenshots of `/ask`, `/answers/{id}` and the library (pending since stage 3).
- A browser upload page with background ingestion and a job-status page (needs `python-multipart`); a licence file (the owner's choice).
- Retention of superseded eval answers.
- The owner commits and tags 0.1.0.

## 11. Reproduce

```bash
docker compose up -d postgres seaweedfs --wait && uv sync && uv run figurefootnote migrate
uv run pytest                                          # no provider calls
uv run python scripts/fetch_library.py                 # library from eval/library.json
uv run figurefootnote models fetch && uv run figurefootnote doctor
uv run python scripts/loadtest.py                      # fake provider, no calls
scripts/backup.sh backups/now && scripts/restore.sh backups/now
scripts/reproduce.sh --seed .                          # release check: 0 calls, identical metrics
# after owner review of the held-out set (calls OpenAI once):
uv run figurefootnote eval retrieval --dataset eval/held_out.jsonl --allow-held-out
uv run figurefootnote eval answers --dataset eval/held_out.jsonl --allow-held-out
```
