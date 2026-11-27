# Stage 1 report: general PDF ingestion and inspectable evidence

Date: 2026-11-27.

Host: aarch64, 8 vCPU, 30 GB RAM, **no GPU**. Python 3.12.16 (uv), Docker 29 / Compose v5.

Pinned software:
- Postgres image `pgvector/pgvector:0.8.7-pg17-bookworm`
- SeaweedFS image `chrislusf/seaweedfs:4.55`
- docling 2.154.0 / docling-core 2.108.0 / docling-ibm-models 4.0.5 / docling-parse 7.28.0
- RapidOCR 3.10.0 on onnxruntime 1.32.0
- torch 2.15.0+cpu

Everything below marked **executed** was run on 2026-11-27 and its output observed. Anything not run is listed under *Pending*. No accuracy, throughput, concurrency or GPU claims are made. Timings are single observations on a shared host.

## 1. What was built

| Area | Where |
|---|---|
| ADR + stage plan | `docs/adr/0001-architecture.md`, `docs/stage-plan.md` |
| Compose: Postgres+pgvector, SeaweedFS (S3), API (profile `app`) | `compose.yaml`, `deploy/seaweedfs/s3.json`, `Dockerfile` |
| Migrations (plain SQL + 40-line runner under advisory lock) | `src/figurefootnote/migrations/0001_core.sql`, `db.py` |
| Fetch local path / http(s) URL, size cap, `%PDF-` check, sha256 | `ingest/fetch.py` |
| Content-addressed source store + per-build artifacts | `storage.py` |
| Page geometry, rotation, text layer, renders, crop math | `pdf.py` |
| Docling adapter (verified against the pin), caption/footnote linking | `parsing/` |
| Staged build → validation (+ regression gate) → atomic activation; reaper | `ingest/pipeline.py`, `ingest/validate.py`, `ingest/repository.py` |
| CLI: `migrate`, `ingest`, `builds list/activate/reap [--gc]`, `inspect`, `serve` | `cli.py` |
| Inspector: render + bbox overlay beside extracted content; JSON API; artifact proxy | `api/` |

Changes against the plan, decided during implementation:
- Migrations live inside the package (`src/figurefootnote/migrations/`) so the container ships them.
- `torch`/`torchvision` are explicit dependencies, taken from the PyTorch **CPU** index on Linux. On aarch64, PyPI torch 2.15 pulled 3.3 GB of CUDA-13 wheels: the venv went from 6.1 GB to 1.5 GB and the image from **21.2 GB to 4.78 GB** (both measured).
- OCR is configured explicitly as RapidOCR on onnxruntime instead of Docling's `auto`. Auto picks whichever engine happens to be installed.
- The layout model is **pinned by commit**. docling 2.154.0 fetches `docling-layout-heron` at revision `main`, a moving ref, so the package pin alone does not pin it. `FF_LAYOUT_MODEL_REVISION` defaults to `8f39ad3c…`; TableFormer comes from the `docling-models@v2.3.0` tag (`fc0f2d45…`). The configured revision is in the pipeline fingerprint, and each build also records the commits actually present after parsing (`stats.models_resolved`).

## 2. Executed checks

| Check | Command | Result |
|---|---|---|
| Lint / format | `uv run ruff check . && uv run ruff format --check .` | clean |
| Migrations, applied twice | `uv run figurefootnote migrate` ×2 | `0001_core`, then "up to date" |
| Unit tests (no services/models) | `uv run pytest -m unit` | **35 passed** |
| Docling-on-fixtures tests | `uv run pytest -m models` (includes integration tests, which also need models) | **29 passed** |
| Integration (Compose Postgres + SeaweedFS, `<db>_test`, temp bucket) | `uv run pytest -m integration` | **24 passed** |
| Full suite | `uv run pytest` | **64 passed**, 4 warnings (Docling-internal deprecations) |
| Fixtures byte-deterministic | test + manual double generation | identical sha256 |
| CLI ingest of fixtures, arXiv file, NACA **URL**, derived image-only scan | see §6 | all builds validated and active |
| Duplicate import | §4 | no new rows or objects |
| Real `kill -9` mid-build, reap, gc | §5 | previous build stayed active |
| Reaper leaves a live build alone | `builds reap` while the 70-page NACA build was staging | `marked abandoned: []` |
| Older-pipeline re-import → `--rebuild` → atomic swap | §5 | old build `superseded`, new `active` |
| Containerised API | `docker compose --profile app up -d api` | `/healthz`, `/`, page HTML, PNG artifact all 200 |
| Containerised ingest (models downloaded into the `models` volume) | `docker compose run api figurefootnote ingest /app/data/fixtures/scan.pdf --rebuild` | `rebuilt`, same resolved model commits as the host |
| UI rendering | Playwright (container) screenshots of the inspector | render, overlay, `#el-…` highlight, tables, crops, links visible |

Test coverage:
- **Unit:** bbox origin flip, crop padding/clamp/degenerate, rotated-page geometry and render orientation, empty text layer on the scan, fetch (local, HTTP, 404, size cap, non-PDF, scheme), slugify, caption/footnote heuristics, the HTML table grid with sparse rows.
- **Models:** header flags and verbatim units, vector chart detected with printed labels, caption and footnote links, rotated bboxes in displayed space, OCR on the scan.
- **Integration:**
  - full provenance in DB and S3; the scan through the OCR path;
  - duplicate imports, including a renamed copy under another key;
  - rebuild, rollback, and a parser total failure blocked by the regression gate (previous build kept, with renders and text-layer fallback preserved);
  - a first-ever degraded build that is still activated;
  - `KeyboardInterrupt` mid-insert → `failed`;
  - an S3 outage on one render → validation failure;
  - a real subprocess `SIGKILL` → reap → gc, ending with counts identical to before;
  - reaper ignores a lock-holding build;
  - API pinning of a superseded build, 404s, read-only DB session.

## 3. Evidence examples with page provenance

Both examples come from the generated fixture `report.pdf`:
- sha256 `0731cf28e4068e0804e842c013ae00c4baf543028d56e00a8f197c555be1d3ec`
- active build `85c566ab-9153-4569-82a3-4556ac9e0c2c`, pipeline fingerprint `ce9f7fdc92d8cabf`

Coordinates are PDF points, top-left origin, in displayed page space.

Links carry `?build=<id>`, so they keep resolving after later rebuilds supersede these builds.

### Table example (born-digital)

| Field | Value |
|---|---|
| element | `4b39d3f2-f6d8-419b-94ba-42c068a3cbcd` (seq 3, Docling `#/tables/0`) |
| page | 1 of 3, 595×842 pt, `/Rotate 0`, text source `pdf_text` |
| bbox | [59.7, 179.8, 470.0, 281.7] |
| method | `docling.layout+tableformer+pdf_text` |
| structure | 5×4 grid, header row [0]; header cells flagged `column_header` |
| caption | "Table 1: Operating results by region, fiscal 2025." (`heuristic.adjacent_label`) |
| footnote | "* Restated after divestiture of the coastal unit." (`heuristic.marker_below`) |
| render / crop | `/artifacts/bb4da751-20b4-4d14-8ced-148e0d19212b` / `/artifacts/50a63bc2-7a58-4f07-bbc0-5e21dba1a184` (cropped) |
| region link | `/documents/report/pages/1?build=85c566ab-…#el-4b39d3f2-…` |

The stored text keeps units and the footnote marker verbatim:

```
Region | Revenue (USD m) | Margin (%) | Headcount
North  | 412.5 | 18.2 | 1,204
South  | 298.1 | 15.7 | 986
East   | 355.0 | 21.4 | 1,110
West   | 187.3 | 9.8* | 642
```

### Visual example (vector-drawn chart, no bitmap in the PDF)

| Field | Value |
|---|---|
| element | `84816f00-95ff-4f42-86eb-a29303ea1449` (seq 9, `#/pictures/0`) |
| page | 2 of 3, 595×842 pt |
| bbox | [65.3, 177.3, 441.5, 377.1] |
| method | `docling.layout` (layout model on our 144-dpi render) |
| caption | "Figure 1: Quarterly revenue by region, USD m." (`heuristic.adjacent_label`) |
| text printed inside the figure | `96 101 104 111 70 73 76 79 Q1 Q2 Q3 Q4 0 20 … 120 "USD m" "North South"` (parser child texts, stored in `payload.child_texts`) |
| render / crop | `/artifacts/0e3e0fef-84cb-4c33-b00e-d674f9f4e2b2` / `/artifacts/e229bab8-ad9d-4683-a1ee-bac38379fd67`. The crop was visually checked: axes, bars, value labels and legend are fully inside. |

### Real-document examples

- **Table:** arXiv 1706.03762, active build `9395a766-ca75-46b1-8949-f82c7b6af83b`.
  - Table 2: element `4666a8cf-6ddc-45d2-8b84-c5020a978268`, page 8, bbox [129.6, 95.1, 482.1, 244.4].
  - 12×5 grid with the two-row spanning header (rows 0, 1) recovered.
  - Caption linked by the parser.
- **Figure:** Figure 1 (architecture diagram): element `0b00016e-0457-43c2-946d-f8b7e32889be`, page 3, bbox [195.7, 72.8, 416.2, 394.1], cropped, caption linked by the parser.
- **Rotated page:** fixture page 3 has a portrait MediaBox with `/Rotate 90`. It is stored as 842×595 displayed, rotation 90, MediaBox [0, 0, 595, 842]. Its heading bbox [60.0, 60.7, 190.7, 72.7] lines up with the landscape render.

## 4. Duplicate-import counts (executed, main DB)

Scanned fixture imported once as `inspection-notice`, then re-imported 3× unchanged, then once as a renamed copy (`Inspection notice (scanned copy).pdf`) with `--document-key another-key`:

| Moment | documents | versions | builds | pages | elements | artifacts | S3 objects |
|---|---|---|---|---|---|---|---|
| before | 3 | 3 | 3 | 18 | 200 | 35 | 38 |
| after first import (`new_version`) | 4 | 4 | 4 | 19 | 202 | 38 | 42 |
| after 3 repeats + renamed copy (4× `duplicate`) | 4 | 4 | 4 | 19 | 202 | 38 | 42 |

- `ingest_requests` for the document: `new_version 1`, `duplicate 4`.
- The renamed copy was matched by sha256. The response says `bytes already registered as 'inspection-notice'; --document-key ignored`.
- The "before" totals include the NACA build, which was staging in parallel. Its rows did not change during this interval.
- The integration test asserts the same invariant on an isolated DB, comparing every count including objects.

Re-importing bytes whose active build came from an **older pipeline** is also a no-op. It reports `… from an older pipeline (4c5944557837fd3d); run with --rebuild`. `--rebuild` then produced `85c566ab…`, and the old build became `superseded`.

## 5. Interrupted-build behaviour (executed on the real arXiv PDF)

```
active before: 2cd736d1-3135-42bd-8ac0-61fd734e11cb
killed build b4a40518-4f49-4140-87a2-97e3d3b4e9fb with kill -9   (after it had written 4 of 15 pages)
partial rows in killed build: pages=4 elements=47 artifacts=8
active after kill: 2cd736d1-…            API page 1 serves build: 2cd736d1-…
builds list:  * 2cd736d1 active (15 pages, 186 elements)   b4a40518 staging (4 pages, 47 elements)
builds reap:  marked abandoned: ['b4a40518-…']
builds reap --gc:  gc b4a40518-…: deleted 8 objects and its rows
active after gc: 2cd736d1-…
```

Why this works without timeouts:
- The ingest process holds a Postgres **session advisory lock** on its build ID, taken before the build row exists.
- `kill -9` drops the connection, which releases the lock.
- The reaper marks a build `abandoned` only if it can take that lock. A live 70-page build was left alone.
- Readers only follow `active_builds`, so partial rows are never visible.

Other failure paths are covered by tests, with the previous build always staying active:
- a Python exception or `KeyboardInterrupt` marks the build `failed`;
- a storage outage fails validation (`page 2: render failed`);
- a whole-document parser failure trips the regression gate.

## 6. Real-PDF smoke tests and observed extraction failures

| Document | Source | Pages | Result (active build) | Observed wall time |
|---|---|---|---|---|
| `attention-is-all-you-need` | arXiv 1706.03762v7 (local file) | 15 | 15 ok (12 `pdf_text`, 3 `mixed`); 186 elements: 5 tables, 6 pictures, 9 captions, 6 formulas; 11 crops; 9 parser caption links | 46 s first run (parse 33.7 s), peak RSS 2.9 GB |
| `naca-report-1135` | NASA NTRS **URL** (NACA Report 1135, 1953 scan with a legacy OCR layer) | 70 | 70 ok (62 `mixed`, 8 `ocr`); 2,894 elements: 23 tables, 44 pictures, 44 captions, 201 formulas; 67 crops; 28 parser + 16 heuristic caption links | 12 m 47 s (parse 678 s), peak RSS 5.3 GB; a Docker build ran concurrently |
| `naca-1135-image-only-p1-4` | pages 1–4 of the NACA file rasterised at 200 dpi, text layer removed (`scripts/make_image_only.py`) | 4 | 4 ok, all `ocr`; 125 elements | parse 68 s |

These are observations, not throughput claims.

### Observed failures

1. **Superscripts are flattened** (arXiv Tables 1–2): `1.0 · 10²⁰` is stored as `1.0 · 1020`, and `O(n²·d)` as `O(n2 · d)`. Printed numeric values in cell text can be wrong. The crop and render keep the true value. Stage 2 must not treat these cell strings as authoritative numbers without a visual check.
2. **False-positive table** (arXiv p. 1): the author block is extracted as a 2×4 `table`, with one author duplicated across two cells.
3. **Shared captions** (arXiv p. 4): Figure 2's two sub-figures get no caption link, because one caption belongs to two pictures.
4. **Dense numeric tables on scans collapse** (NACA TABLE II, pp. 22–40): grids of 1–2 rows × 14–17 columns, with hundreds of values packed space-separated into single cells (e.g. `6.16 6.17 6.18 …`) and symbol headers turned to OCR noise (`P _ P'`, `q__ _ v,`).
   - TABLE I (p. 21) was **not detected as a table at all**: heading + 23 `list_item`s.
   - The p. 22 continuation is a table region with an empty 1×1 grid.
   - All of these regions are still cropped and rendered.
5. **Wrong parser caption links** (NACA): p. 22's TABLE I region is linked to the "TABLE II" caption below it, and p. 38's caption merges the running page header ("EQUATIONS, TABLES, AND CHARTS FOR cOMPRESSIBLE FLOW TABLE II"). Both are `parser` links, not heuristic ones.
6. **Nomenclature list parsed as a table** (NACA p. 2): a 23×3 grid with symbols and definitions misaligned across cells.
7. **Legacy text layer largely bypassed** (NACA): 23,508 of 33,915 parser text cells came from fresh OCR, despite the existing text layer. Caption casing artifacts from the legacy layer remain (`FiGuRE 1.`, `TABLE IL`).
8. **Reading order / merge errors on born-digital text** (fixture p. 1):
   - The heading "1. Outlook" was merged with the second line of the paragraph above it, while that paragraph kept only its first line.
   - On fixture p. 2, a two-line paragraph is labelled `section_header`.
9. **Captions detected as plain text** (fixture): Docling labelled "Table 1:" and "Figure 1:" as `text` with no link. Our generic linker recovered both, plus the footnote, and marked them `heuristic.*`.
10. **Fixed during this stage:** the rotated fixture page initially rendered blank. That was a fixture bug, not a Docling one: reportlab swaps the MediaBox for rotated pages. A second bug was found by screenshot review: the inspector's HTML table shifted cells left in sparse rows. That was our renderer, since Docling emits no cells for empty slots. It is fixed and covered by `test_unit_table_rows.py`; the stored grids were correct.

What worked on the real documents:
- Two-row spanning headers on arXiv Table 2.
- Every arXiv figure and table detected and cropped.
- No page-level parser errors on 89 real pages.
- Rotation and bbox alignment correct on every page checked visually.

## 7. What is preserved when extraction fails

For every page, regardless of parser outcome:
- the page render (PNG at the configured DPI);
- displayed size, `/Rotate` and MediaBox;
- the PDF's own text layer (`pages.raw_text`) and its character count;
- an explicit `extraction_status` (`ok`, `empty`, `parser_failed`, `render_failed`) with a `status_detail`.

If the parser yields nothing for a page that has a text layer, a `page_text` element (`pdfium.text_layer`, full-page bbox, `page_fallback`) keeps that text as page-level evidence.

Tables and pictures whose bbox is missing or invalid get `crop_status = page_fallback`, so links fall back to the full page instead of a broken crop. The source PDF and the gzipped Docling JSON are kept for re-processing. A build that is worse than the active one is not activated.

## 8. Post-review fixes

A code review after the first stage-1 run found the issues below. Each fix has a test in `tests/test_unit_review_fixes.py` or `tests/test_integration_review_fixes.py`, and the manual checks were executed on the dev database and the Compose stack. Schema changes are in `migrations/0002_review_fixes.sql`.

| # | Issue | Fix | Checked by |
|---|---|---|---|
| 1 | Default document keys collided: `Path.stem` turned `1706.03762v7` and `1706.01234` into `1706`, and an unrelated PDF became a new version of an existing document | Name hint strips only `.pdf`. A key derived from the file name never attaches to an existing document; a `-<sha8>` suffix is added instead. An explicit `--document-key` still means "new version of that document" and is validated up front | unit + integration; manual: two different `main.pdf` files became `main` and `main-28b5dd65` |
| 2 | Activation ignored version order, and the regression baseline was read before a parse that can take minutes | Gate moved to `activate_checked`, inside the document-row-locked activation transaction. Only the document's newest version is auto-activated; builds of older versions end `ready` (inactive, never reaped) for an explicit `builds activate` | integration: old-version `--rebuild` ends `ready`, the newest stays active, manual rollback works |
| 3 | Validation could not see dropped (out-of-page) bboxes or failed crops | Crop/storage errors set `crop_status=failed`, which is a validation error. A dropped-bbox rate above `FF_MAX_DROPPED_BBOX_RATE` (0.2) is an error, even on a first build. The gate compares three rates (failed pages, dropped bboxes, visual fallbacks) with tolerance `FF_GATE_TOLERANCE` (0.02) | integration: shifted bboxes and an S3 failure on crops both fail; the previous build stays active |
| 4 | A changed pipeline was reported as `duplicate` with exit 0; `bbox_tolerance_pt` was missing from the fingerprint; the layout model followed a moving ref | New outcome `stale_pipeline` (exit 3). Tolerance added to the fingerprint. Layout model pinned by commit (see §1) | integration; manual: exit 3, then `--rebuild` → active |
| 5 | The artifact proxy sent `200` before knowing the object existed | `ObjectStore.open()` reads eagerly: a missing object returns 404, a store error 502, and `immutable` caching is sent only on success. GC now deletes rows before objects | integration + manual against the container: 404 after deleting the object |
| 6 | Missing indexes on `element_links(build_id)`, `element_links(to_element_id)`, `elements(crop_artifact_id)`, `pages(render_artifact_id)` | Added in `0002` | integration (`pg_indexes`) |
| 7 | Most failures were missing from the audit trail | Bad input is recorded as `rejected`; any other exception as `failed`, on a separate connection | integration: invalid key and non-PDF produce `rejected` rows; manual: exit 2 with a readable message |
| 8 | Small issues: file descriptor leak per URL download; no total download deadline; the reaper reported builds it did not change; the caption rule matched "Graphic designers…" / "Chart a new course…"; `.env.example` said `FF_OCR_ENGINE=auto` | `os.close` on the temp fd; `FF_FETCH_TIMEOUT_S` now bounds the whole download; `UPDATE … RETURNING`; label numbers matched case-sensitively; `.env.example` set to `rapidocr` | unit + integration |

Also added:
- **Provider key placeholders.** `FF_OPENAI_API_KEY`, `FF_ANTHROPIC_API_KEY` and `FF_GEMINI_API_KEY` sit in `.env` (gitignored), alongside per-stage provider and model settings and `FF_LOCAL_ONLY`. Keys are `SecretStr` and never printed. They are unused in stage 1.
- **One-shot `migrate` service in Compose.** The read-only API no longer needs schema rights at startup.

Deferred:
- A dedicated read-only database role for the API (today it is a read-only session on the owner role).
- An SSRF allow/deny list for URL fetch: required before ingest is exposed over HTTP; today the CLI is operator-only.
- Per-page cell filtering for tables that span pages (no fixture yet).

## 9. Pending (not executed in this stage)

- Embeddings, FTS, retrieval, answers, providers, concurrency limits, load tests: stages 2–4 by design.
- Parallel ingest of the same new bytes from two processes. By design the second process fails on the version advisory lock and the first is unaffected, but this has not been tested.
- PDFs with CropBox ≠ MediaBox, encrypted PDFs, and `/Rotate 180/270`. Code paths exist (bbox scaling with a recorded reason; geometry from pdfium), but there are no fixtures yet.
- Non-English captions: the linker's label vocabulary is English; unlinked captions are still stored.
- RapidOCR's own model files are pinned only through the `rapidocr` package version, not recorded by hash.
- A preflight to pre-download models in the image (`HF_HUB_OFFLINE` after prefetch) for fully offline builds.
- Any measurement of extraction accuracy: there is no labelled set yet, and benchmark data stays in `eval/`.

## 10. Reproduce

```bash
docker compose up -d postgres seaweedfs --wait && uv sync && uv run figurefootnote migrate
uv run pytest                                    # 64 tests
uv run figurefootnote ingest https://arxiv.org/pdf/1706.03762v7 --document-key attention-is-all-you-need
uv run figurefootnote serve                      # or: docker compose --profile app up -d api
scripts/smoke_real_pdf.sh <path-or-url> <key>
```
