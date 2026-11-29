# Evaluation inputs

Benchmark questions, reference answers and evidence labels live here (and in gitignored `data/`), never in `src/`. Runtime code must not import from this directory or branch on benchmark file names. The evaluation CLI (`figurefootnote eval retrieval`, since stage 2) reads these files as plain input.

## `dev.jsonl` (stage 2)

45 questions over the current library: 14 text, 9 table, 16 figure and 6 scan questions (counted by the kind of their first gold item). They were drafted during stage 2 from the extracted evidence. They were `"reviewed": false` until the gold-box check below; since 2026-11-29 all 45 are `"reviewed": true` (owner approval, after the fixes listed there). Gold evidence is a page plus an optional region in PDF points (top-left origin), so labels survive rebuilds.

### Stage 3 additions: key facts and unanswerable questions

- **`key_facts`** (27 of the 45 questions): what a correct answer must contain. Each fact is a string or a list of alternatives. A numeric fact (`"1110"`) must appear among the answer's numbers (commas ignored). A text fact (`"field team B"`, `"n2d"`) is matched case-, space- and punctuation-insensitively. They were written from the gold evidence text; three were checked against the page images (q019 chart trend, q037 eq. 15 on the scanned p. 4, q041 printed bar value). The 18 search-style prompts (e.g. q044 "Prandtl-Meyer expansion") have `key_facts: []` and are not scored for key-fact accuracy.
- **`answerable: false`** (u001–u008): plausible questions whose answer is not in the library, most of them topically close (EN-RO BLEU, a Central region, East's Q4 revenue, unit 9). They have no gold evidence, are skipped by `eval retrieval`, and measure abstention in `eval answers`.

The unanswerable questions u001–u008 are still `"reviewed": false`: they were not part of the owner's check. The key facts were written from the gold text, and the gold-box check confirmed q013's two values, q029's 70.45 and q038's relative due date.

### Gold-box check (2026-11-29)

The 45 stage-2 questions were checked against crops of their source PDFs (a check supplied by the owner). After the fixes below were applied, the owner approved q001–q045 (`"reviewed": true`). Applied:
- q015: the left panel of Figure 2 (Scaled Dot-Product Attention) removed from the gold; the question describes the right panel.
- q036: the footnote box (`Supersedes NACA TN 1428…`) cut through the line; now `[39, 699.5, 529, 709.5]`.
- q038, q039, q045: the inspection-notice box padded to `[60, 112, 320, 170]`.
- q043: equation (3) and its lead-in sentence (p. 7) added as gold.
- q044: the defining text passages (p. 15 heading and opening paragraph, p. 15 ν for a perfect gas, p. 19 imperfect gas) added as gold.
- q010: the question had a false premise (Table 2 gives no training cost for ByteNet). It now asks for ConvS2S vs the Transformer base model (9.6·10¹⁸ vs 3.3·10¹⁸ FLOPs).
- q029: key fact `70.45` (1 in. Hg = 70.45 lb/ft² at 70 °F), confirmed by the check.

q040–q042 are about `report`, the generated fixture (`tests/fixtures/generated/report.pdf`, built by `tests/fixtures/make_fixtures.py`), which was not among the checked files. Their ground truth is the generator's data (`TABLE_ROWS`, `CHART_SERIES`, the prose); q041's printed bar value (111) was also checked against the rendered crop.

```bash
uv run figurefootnote eval answers --dataset eval/dev.jsonl                      # ≤150 HTTP attempts
uv run figurefootnote eval answers --dataset eval/dev.jsonl --kinds figure,table --no-images  # ablation
```

Completed eval answers are cached in the `answers` table (keyed by question, evidence package, model, prompt and answer settings), so a re-run makes no new calls unless something changed.

## `held_out.jsonl` (stage 5)

31 questions, `split: held_out`, all `"reviewed": false` until the owner approves them: 25 answerable and 6 unanswerable (h026 and h030 are false-premise questions, marked `false_premise: true`). About half are about two documents added for this set, the ResNet paper (`resnet-1512.03385`, born-digital) and NACA TN 708 (`naca-tn-708`, a 1939 typewritten scan); the rest are new questions on the existing library.

Scoring of the two false-premise questions: they count as handled when the model abstains, or when it answers and its answer contains every key fact of the correction (h026: the 1202-layer net was a CIFAR-10 experiment; h030: South's revenue grew). They are reported as `false_premise_handled`, apart from the other unanswerables.

Protocol:
- Gold boxes and key facts come from the PDFs themselves: phrase positions from each PDF's own text layer, figure and scan regions measured on page renders, and every box checked on a contact sheet of crops. Table values on scans were read from the page image, not the OCR layer.
- The system was never run on these questions before they were frozen. The file's sha256 at freeze time is `62181fd623518f02623b77c89f489c4d80d7f368ca7507cd6ccb5241036334ac`.
- Both eval CLIs refuse held-out questions unless `--allow-held-out` is passed. The official run happens once, after owner review; any later system change is reported as post-held-out.

## The library (`library.json`)

Every document of the evaluation library with its source (URL, derivation recipe or fixture generator), sha256 and ingest key. `uv run python scripts/fetch_library.py` rebuilds `data/` and refuses any mismatch.

All dev questions are `split: dev`. There is no held-out split yet; the eval CLI refuses held-out questions unless `--allow-held-out` is passed (reserved for stage 5).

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
