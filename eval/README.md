# Evaluation inputs

Benchmark questions, reference answers and evidence labels live here (and in gitignored `data/`), never in `src/`. Runtime code must not import from this directory or branch on benchmark file names. The evaluation CLI arrives in stage 2 and reads these files as plain input.

Stage 1 has no benchmark data. Its ground truth for tests lives with the generated fixtures in `tests/fixtures/make_fixtures.py`.

Real PDFs used for smoke tests (downloaded to `data/`, not committed):

| key | source | notes |
|-----|--------|-------|
| `attention-is-all-you-need` | https://arxiv.org/pdf/1706.03762v7 | born-digital, 15 pp, tables and figures |
| `naca-report-1135` | https://ntrs.nasa.gov/api/citations/19930091059/downloads/19930091059.pdf | NACA Report 1135 (1953), public domain, 70-page scan with a legacy OCR text layer |
| `naca-1135-image-only-p1-4` | derived with `scripts/make_image_only.py` from the NACA file | first 4 pages rasterised at 200 dpi, text layer removed, to exercise OCR on real scan pixels |
