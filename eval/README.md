# Evaluation inputs

Benchmark questions, reference answers and evidence labels live here (and in gitignored `data/`), never in `src/`. Runtime code must not import from this directory or branch on benchmark file names. The evaluation CLI arrives in stage 2 and reads these files as plain input.

## `dev.jsonl` (stage 2)

45 questions over the current library: 14 text, 9 table, 16 figure and 6 scan questions (counted by the kind of their first gold item). They were drafted during stage 2 from the extracted evidence. **Every question is `"reviewed": false`**: the labels must be checked by the owner before the metrics count as ground truth. Gold evidence is a page plus an optional region in PDF points (top-left origin), so labels survive rebuilds.

All questions are `split: dev`. There is no held-out split yet; the eval CLI refuses held-out questions unless `--allow-held-out` is passed (reserved for stage 5).

```bash
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl              # lexical, dense, hybrid
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl --no-visual  # ablation
```

Each run writes `eval/runs/<UTC time>/{metrics.json, per_question.jsonl, report.md}` (gitignored), with the dataset hash, index versions, model revisions and the per-document build fingerprint.

Test ground truth lives with the generated fixtures in `tests/fixtures/make_fixtures.py`.

Real PDFs used for smoke tests (downloaded to `data/`, not committed):

| key | source | notes |
|-----|--------|-------|
| `attention-is-all-you-need` | https://arxiv.org/pdf/1706.03762v7 | born-digital, 15 pp, tables and figures |
| `naca-report-1135` | https://ntrs.nasa.gov/api/citations/19930091059/downloads/19930091059.pdf | NACA Report 1135 (1953), public domain, 70-page scan with a legacy OCR text layer |
| `naca-1135-image-only-p1-4` | derived with `scripts/make_image_only.py` from the NACA file | first 4 pages rasterised at 200 dpi, text layer removed, to exercise OCR on real scan pixels |
