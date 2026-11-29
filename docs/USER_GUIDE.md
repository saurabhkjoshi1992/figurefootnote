# figurefootnote user guide

Ask questions about your own PDFs and get answers where every claim links to the exact place in the source. This guide takes you from a fresh copy of the repository to cited answers in your browser, using Docker. It then covers models, costs, privacy, updates and troubleshooting.

- [1. What it does](#1-what-it-does)
- [2. What you need](#2-what-you-need)
- [3. Install and start](#3-install-and-start)
- [4. Add your PDFs](#4-add-your-pdfs)
- [5. Ask questions](#5-ask-questions)
- [6. Reading an answer](#6-reading-an-answer)
- [7. Answer models: OpenAI, Anthropic, Gemini](#7-answer-models-openai-anthropic-gemini)
- [8. Search, the page inspector and collections](#8-search-the-page-inspector-and-collections)
- [9. Updating, replacing and deleting documents](#9-updating-replacing-and-deleting-documents)
- [10. Costs and limits](#10-costs-and-limits)
- [11. Privacy: what leaves your machine](#11-privacy-what-leaves-your-machine)
- [12. Running it for other people](#12-running-it-for-other-people)
- [13. Stopping, upgrading and backing up](#13-stopping-upgrading-and-backing-up)
- [14. Troubleshooting](#14-troubleshooting)
- [15. Questions](#15-questions)
- [Appendix: running without Docker (development)](#appendix-running-without-docker-development)

## 1. What it does

1. **You add a PDF** (a report, manual, paper or scan). figurefootnote reads its layout: paragraphs, headings, tables (cell by cell), figures and their captions. It runs OCR on pages that have no text layer. It also stores an image of every page and a crop of every table and figure.
2. **Figures are described.** A vision model writes a short description of each chart or diagram and reads any values printed on it. This happens once per figure. The descriptions are labelled as generated, never treated as evidence.
3. **You ask a question.** The most relevant passages, table rows and figures are found by meaning and by keywords. A model then answers **only from those**, citing each one.
4. **Every citation is checked.** The cited item must have been supplied, quotes must appear in it word for word, and numbers must appear in the cited evidence. Each citation opens the exact highlighted region of the page.

What it is not: a chat assistant with general knowledge. If your documents don't contain the answer, it says so ("insufficient evidence").

## 2. What you need

| Requirement | Notes |
|---|---|
| Docker with Compose 2.24 or newer | Linux: Docker Engine with the Compose plugin, and your user in the `docker` group. macOS and Windows: Docker Desktop (on Windows with the WSL 2 backend). Check with `docker compose version` |
| 8 GB of RAM for Docker, or more | Parsing a large scan peaks at about 5 GB. On Docker Desktop, raise the memory limit to at least 8 GB (Settings → Resources). No GPU is needed |
| About 10 GB of free disk | The app image is about 4.8 GB, the pinned models about 1 GB, plus your documents with their page images |
| Internet access the first time | To build the image and download the models. After that, only the model providers are contacted (§11) |
| An OpenAI API key | Used for answers and figure descriptions. Without one, adding PDFs, search and the page inspector still work (§10.3). Anthropic and Gemini keys are optional (§7) |

Works on Intel/AMD and ARM machines (all images are multi-architecture).

## 3. Install and start

All commands run in a terminal, **from the project folder**.

### 3.1 Get the code and configure it

```bash
git clone <this repository> figurefootnote
cd figurefootnote
cp .env.example .env
```

Open `.env` in an editor and fill in at least these lines (they already exist in the file):

```bash
FF_OPENAI_API_KEY=sk-...                    # your OpenAI key; .env is never committed (gitignored)
FF_ANSWER_PROVIDER=openai                   # the default answer model
FF_ANSWER_MODEL=gpt-5.4-2026-03-05
FF_VLM_PROVIDER=openai                      # figure descriptions while adding PDFs
FF_VLM_MODEL=gpt-5.4-mini-2026-03-17
FF_ANSWER_MAX_CALLS_PER_DAY=500             # spending guard: answers per rolling 24 h (§10.2)
```

Leave the database and file-store settings alone: in Docker they are set by `compose.yaml`. For Anthropic or Gemini models, see §7.

### 3.2 Start everything

```bash
docker compose --profile app up -d --build
```

The first time, this:
1. builds the app image (several minutes);
2. starts the database (Postgres) and the file store (SeaweedFS);
3. creates the database tables (`migrate`, a one-shot container);
4. downloads the pinned models, about 1 GB (`models`, a one-shot container);
5. starts the web app (`api`) and the ingest worker (`worker`).

Later starts need no internet and take about a minute: the models are kept in a Docker volume, the `models` container only re-checks them (measured offline: about 60 s), and the app containers run offline.

### 3.3 Check it is ready

```bash
docker compose --profile app ps                       # api "healthy", worker "running"
docker compose exec api figurefootnote doctor          # every line "ok", then "ready"
```

`migrate` and `models` show as exited: they are one-shot jobs, and exit code 0 is correct.

On your own computer, open **http://127.0.0.1:8000** in your browser. On a server, see §3.4. The library is empty until you add a PDF.

### 3.4 On your computer or on a server

By default the web app only accepts connections from the machine it runs on (`FF_API_BIND=127.0.0.1` in `.env`). That is all you need on a laptop or desktop.

On a server (for example a cloud VM), pick one of these:

**A. Open the app's port** (to use it from any browser you allow):
1. In `.env`, set `FF_API_BIND=0.0.0.0` (and `FF_API_PORT` if 8000 is taken), then apply it: `docker compose --profile app up -d --force-recreate api`.
2. Allow inbound TCP on that port in the server's firewall. On AWS EC2 this is the instance's **security group**: add an inbound rule for TCP 8000 with source **My IP**, not `0.0.0.0/0`. (Other clouds have the same idea under "firewall rules" or "network security group".)
3. Open `http://<server-public-ip>:8000`.

Read this before opening the port: figurefootnote has **no login and no HTTPS**. Anyone who can reach the port can ask questions (paid calls on your keys) and, unless `FF_UI_ALLOW_CHANGES=false`, upload and delete documents and add models; traffic, including your questions and the answers, is not encrypted. So restrict the source to your own IP, set `FF_ANSWER_MAX_CALLS_PER_DAY`, and for anything longer-lived put a reverse proxy with HTTPS and a password in front of it (§12).

**B. Keep the port closed and use an SSH tunnel** (when only SSH, port 22, is open). Leave `FF_API_BIND` at `127.0.0.1` and, on your own computer, run:

```bash
ssh -L 8000:127.0.0.1:8000 <user>@<server-address>        # add -i key.pem if you use a key file
```

While that SSH session is open, **http://127.0.0.1:8000** on your computer shows the app on the server. Nothing is exposed to the internet, and the traffic is encrypted by SSH. If port 8000 is busy on your computer, use another local port: `-L 8080:127.0.0.1:8000` and open `http://127.0.0.1:8080`.

## 4. Add your PDFs

### 4.1 In the browser

On the library page (`/`), use **Add a PDF**: pick the file, optionally a key (the short name you will see everywhere; lowercase letters, digits, `.`, `_` and `-`; derived from the file name if empty) and a title. Untick **describe figures** if you do not want figure descriptions (they are the only paid calls when adding a PDF). **Upload** shows the transfer, then the file appears under **Uploads**, where the worker's progress is shown:

| Step | What happens | Progress shown |
|---|---|---|
| parse | layout, tables and OCR where needed; the slow step | elapsed time, and an estimate once this machine has ingested a PDF before (the median of its earlier builds; only an estimate) |
| pages | page images and crops are stored | pages done / total |
| figures | figures are classified, then described | figures done / total |
| index | text and tables are embedded for search | chunks done / total |
| activate | the document becomes searchable | – |

When it finishes, the page reloads and the document is in the list.

- **Timings:** about 1 minute per 15 born-digital pages. A scan is slower because of OCR: about 11 minutes for a 70-page scan on an 8-core machine. A 3-page PDF took about 22 s in Docker.
- **Failures** show the reason, with **retry** and **dismiss**. A queued upload can be **cancelled**; a running parse cannot be stopped.
- **Duplicates:** the same file twice is refused ("already in the library as …"). Uploading a changed file with an existing key adds a new version (§9).
- **Limits:** 100 MB per upload (`FF_UPLOAD_MAX_MB`), 500 pages (`FF_MAX_PAGES`). Password-protected PDFs are not supported.
- If an upload stays **queued**, the worker is not running: `docker compose --profile app up -d worker`. If it shows **no sign of life from the worker**, the worker stopped mid-job: start it, then press **retry**.

### 4.2 From the command line (optional, for many files)

Put the PDFs in the project's `data/` folder; it is mounted read-only into the app container at `/app/data`:

```bash
mkdir -p data
cp ~/Documents/annual-report-2025.pdf data/
docker compose exec api figurefootnote ingest /app/data/annual-report-2025.pdf --document-key annual-report-2025
docker compose exec api figurefootnote ingest https://example.org/manual.pdf --document-key manual --title "Pump manual"
```

The command prints each step and a JSON summary. Its `outcome`:

| Outcome | Meaning | Exit code |
|---|---|---|
| `new_version` | Added, or a new version of an existing key, and now searchable | 0 |
| `duplicate` | These exact bytes are already in the library. Nothing to do | 0 |
| `stale_pipeline` | Already in the library, but extracted by an older version of the software. Add `--rebuild` to re-extract | 3 |
| `failed` | Extraction failed validation. The previous version, if any, stays active. See §14 | 2 |
| `rejected` | Not a PDF, encrypted, too large (over 200 MB) or too long (over 500 pages) | 2 |

- **Very long scans:** raise the parser timeout `FF_DOCLING_TIMEOUT_S` (900 s by default) in `.env` and restart (§13.2).
- **Other languages:** OCR reads English (and Chinese) by default. For scans in other languages, set `FF_OCR_LANG` in `.env` as a JSON list with one PP-OCR code or `iso:` tag, for example `["latin"]` (German, French, Spanish, …), `["cyrillic"]` or `["iso:de"]`. This can need an extra OCR model download on first use, and it changes the extraction, so re-add affected PDFs with `--rebuild`. Search and caption detection are tuned for English text.

## 5. Ask questions

1. **Library (`/`).** Lists your documents, with **ask**, **search**, **pages** and **delete** links next to each.
2. **Ask (`/ask`).** Type a question. To limit it to particular documents, pick them in the list (Ctrl/Cmd-click selects several) or choose a collection (§8). With nothing selected, the whole library is searched. Pick a provider and then one of its models (§7); the default is `FF_ANSWER_MODEL`. Press **Ask**. With the default OpenAI model an answer usually takes 5–15 s, occasionally up to about 40 s when several figures are involved. Other models have not been timed.
3. You land on the **answer page**, which has a permanent link (`/answers/<id>`). **Recent answers** are listed under the question box.

Good questions are specific: "What was the margin in the West region and why is it marked?" works better than "Tell me about the regions". The answer can only use what the documents say.

From the command line: `docker compose exec api figurefootnote ask "What was the margin in the West region?" --document annual-report-2025`.

## 6. Reading an answer

The coloured status badge tells you how much to trust the answer:

| Status | Meaning |
|---|---|
| **answered** | Every citation was checked: supplied, quotes word for word, numbers present |
| **answered with warnings** | Citations are valid, but something could not be confirmed, for example a value read from a chart image or a quote that differs slightly. The warnings are listed under the answer |
| **insufficient evidence** | The documents don't contain the answer, so the model abstained. The answer says what is missing |
| **citation failed** | The model cited something it was not given, even after one automatic retry. Treat the text as unverified |
| **no evidence** | Nothing relevant was found in the selected scope |
| **policy blocked** | No answer model configured, no key, or local-only mode (§10.3) |
| **budget exceeded / provider error** | A cap was reached, or the provider failed. Try again later |

- **Citation chips `[1]`, `[2]`** open the cited page with the exact region highlighted.
- **"Evidence sent"** lists everything the model saw, in the order it saw it. Each item shows:
  - whether it was cited;
  - the page and a crop of the figure or table;
  - badges: **quote verified**, **numbers supported**, **derived** (supported only by a generated figure description, so check the image yourself), and **suspect text · crop sent** (the table's extracted text looked damaged, so the model was given the image).
- **Versions and usage** (fold-out): which version of each document was used, the model, tokens and timing.

## 7. Answer models: OpenAI, Anthropic, Gemini

The `/ask` page offers **only the models you have configured**, never a provider's whole catalogue. There are two places to configure them:

1. **`.env`** (fixed): `FF_ANSWER_MODEL` is the default model, and `FF_ANSWER_MODELS` lists more as `provider:model`, separated by commas. The shipped `.env.example` offers Anthropic's Sonnet next to the OpenAI default:

   ```bash
   FF_ANSWER_MODELS=anthropic:claude-sonnet-5-5
   FF_ANTHROPIC_API_KEY=sk-ant-...           # needed before that model can be used
   FF_GEMINI_API_KEY=...                     # only if you add Gemini models
   ```

   Restart after editing `.env` (§13.2).
2. **The models page (`/models`, or "models…" on `/ask`)**: lists every offered model with its status, and lets you **add** a model for a provider (pick the provider, type the model ID) or **remove** one you added there. Models from `.env` can only be changed in `.env`. Added models take effect immediately, no restart.

A model is usable once its provider's key is in `.env`; until then it is listed as "not usable" with the reason, and a provider with no usable model is greyed out on `/ask`. Use the exact model ID from the provider's documentation (a dated or pinned ID where one exists), for example `claude-sonnet-5-5` (Anthropic), `gemini-4-hydrogen` or `gemini-3.8-flash` (Google). The ID is not checked when you add it: a wrong one shows up as a provider error on the first question that uses it.

Every model gets the same evidence and instructions, and its answer goes through the same citation checks. **Only the default OpenAI model's quality has been measured** (see the release notes); answers from other models are checked the same way but have not been evaluated here. The daily call cap applies to each provider separately. Figure descriptions while adding PDFs always use the OpenAI model.

Adding and removing models is part of "changes from the web UI": `FF_UI_ALLOW_CHANGES=false` turns it off together with upload and delete (§12).

## 8. Search, the page inspector and collections

- **Search (`/search`):** ranked evidence (passages, table rows, figures, pages) without an answer. It needs no API key and makes no calls.
- **Page inspector** (the **pages** link, or any citation): the page image with every extracted element outlined. For tables there is the cell grid; for figures, the crop and the generated description, clearly marked as not evidence. This is the place to check what was extracted from a scan.
- **Collections** are named sets of documents, handy for scoping questions:

  ```bash
  docker compose exec api figurefootnote collections create finance --title "Finance reports"
  docker compose exec api figurefootnote collections add finance annual-report-2025 annual-report-2024
  docker compose exec api figurefootnote collections list
  ```

  They then appear in the scope selector on `/ask` and `/search`.

## 9. Updating, replacing and deleting documents

- **New version of a document:** upload the new file with the **same key** (or `ingest` it with the same `--document-key`). The newest version becomes active, and the old one is kept for links in old answers.
- **Re-extract after upgrading figurefootnote:** `docker compose exec api figurefootnote ingest /app/data/FILE.pdf --document-key KEY --rebuild`. Unchanged figures reuse their cached descriptions, so this costs no calls.
- **Delete a document:** click **delete** next to it in the library. The next page lists exactly what will be removed and asks you to type the document key to confirm. It is refused while an upload of that document is being ingested. Tick "keep cached figure descriptions" if you might add the same PDF again (it then costs nothing). From the command line:

  ```bash
  docker compose exec api figurefootnote documents delete annual-report-2024          # shows what would be deleted
  docker compose exec api figurefootnote documents delete annual-report-2024 --yes    # deletes
  ```

  This removes its versions, page images, crops, source PDF, search index, collection memberships and the stored answers that quote it, plus its cached figure descriptions (unless `--keep-cache`).

## 10. Costs and limits

### 10.1 What makes paid calls

| When | Model | Calls |
|---|---|---|
| Adding a PDF | `gpt-5.4-mini` (OpenAI) | One per figure, except tiny ones, logos and icons. Tables are never sent. Cached by image and caption: re-adding or rebuilding costs nothing |
| Asking a question | the model picked on `/ask` | Normally one per question; at most 6 with a repair and network retries |
| Search, page inspector, library, OCR, embeddings | – | Never; these run on your machine |

**Measured with the default models:**
- **A figure description:** about 1,750 input and 940 output tokens.
- **An answer:** about 6,200 input and 400 output tokens (median). Images of figures and tables make up most of the input; ticking "no images" on `/ask` cuts input by about 2.6×, at some cost in quality.

To have costs estimated for the default models, set the prices per million tokens in `.env` (`FF_ANSWER_PRICE_INPUT_PER_MTOK`, `FF_ANSWER_PRICE_OUTPUT_PER_MTOK` and the `FF_VLM_PRICE_*` pair). Costs of other models are not estimated.

### 10.2 Limits that protect you

| Setting (`.env`) | Default | Effect |
|---|---|---|
| `FF_ANSWER_MAX_CALLS_PER_DAY` | off | Answer calls by the web app per rolling 24 h, per provider. When reached, the app answers "try later" (HTTP 429). Set it |
| `FF_VLM_MAX_CALLS_PER_RUN` | 150 | Description calls per PDF added. Figures beyond it are listed as skipped, and a later run fills them in |
| `FF_ANSWER_MAX_CONCURRENT` / `FF_ANSWER_MAX_WAITING` | 2 / 4 | Questions answered at once / queued. Beyond that: "busy, retry in N s" |
| `FF_ANSWER_DEADLINE_S` | 180 | Longest time one web answer may take |
| `FF_UPLOAD_MAX_MB` | 100 | Largest PDF the browser upload accepts |

### 10.3 Without an API key, or in local-only mode

With no key, or with `FF_LOCAL_ONLY=true` (no document data ever leaves the machine), the following still work:
- adding PDFs, with layout, OCR, tables and figure types (the figure classifier runs locally);
- search;
- the page inspector.

Figure descriptions are skipped. Questions on `/ask` are stored as "policy blocked", and the page still lists the evidence that would have been sent, so it works as a search. Descriptions already cached are still used, because serving them sends nothing.

## 11. Privacy: what leaves your machine

Only two things are ever sent:
- **When adding a PDF**, to OpenAI (if figure descriptions are on): each figure's crop, its caption, the nearest heading and the text printed inside it.
- **When asking**, to the provider of the model you picked (OpenAI, Anthropic or Google): your question and the evidence package (the retrieved text, generated descriptions, and crops of the selected figures and tables, at most 4 images). The note under the question box names the providers on offer.

Everything else (your files, page images, the database) stays in the local Docker volumes. Questions and answers are stored in the database so their links keep working; deleting a document removes the answers that quote it. Set `FF_LOCAL_ONLY=true` to guarantee nothing is sent.

## 12. Running it for other people

- **Network:** by default the app listens on `127.0.0.1:8000`, reachable from that machine only; §3.4 shows how to open it or tunnel to it. To serve other people, put a reverse proxy with HTTPS and authentication (for example Caddy or nginx with a password) in front of it, and let only the proxy reach port 8000. figurefootnote has no user accounts.
- **Who can change things:** anyone who can reach the app can upload and delete documents and add models. Set `FF_UI_ALLOW_CHANGES=false` in `.env` to turn those off (the buttons disappear and the endpoints answer 403); you then add PDFs from the command line (§4.2).
- **Spending:** set `FF_ANSWER_MAX_CALLS_PER_DAY`. Forms only accept submissions from the app's own pages.
- **Health checks:** `/healthz` (the process is up) and `/readyz` (database, migrations, file store, search index and models are all ready; HTTP 503 otherwise). `docker compose exec api figurefootnote doctor` prints the same checks.
- **Port already in use?** Set `FF_API_PORT=8080` (or another) in `.env` before `up`; for the database and file store, `FF_PG_PORT` (5432) and `FF_S3_PORT` (8333). These two always stay on localhost.

## 13. Stopping, upgrading and backing up

### 13.1 Stop and start

```bash
docker compose --profile app stop          # stop everything; your data stays
docker compose --profile app up -d         # start again (about a minute, works offline)
```

Your documents, answers and models live in three Docker volumes (`figurefootnote_pgdata`, `figurefootnote_seaweed`, `figurefootnote_models`). **`docker compose down -v` deletes all of them**; `down` without `-v` keeps them.

### 13.2 After editing `.env`

```bash
docker compose --profile app up -d --force-recreate api worker
```

### 13.3 Upgrade to a new version

```bash
git pull
docker compose --profile app up -d --build
```

The `migrate` container updates the database tables before the app starts. Read the release notes in `docs/releases/`: if they say the extraction changed, re-add documents with `--rebuild` (§9).

### 13.4 Backups

- `scripts/backup.sh` backs up the database and every stored file, with checksums; `scripts/restore.sh BACKUP_DIR` restores into a separate, temporary stack and checks that it matches, without touching your running data. Both scripts run next to the Docker stack and **need [uv](https://docs.astral.sh/uv/) installed on the host** (see the appendix). Pause adding PDFs while a backup runs.
- Without uv, a database-only dump: `docker compose exec -T postgres pg_dump -U ff -Fc figurefootnote > figurefootnote.dump`. It does not include the page images and PDFs in the file store; re-adding the PDFs restores those.

## 14. Troubleshooting

Start with `docker compose --profile app ps` and the logs: `docker compose logs api`, `docker compose logs worker` (add `-f` to follow).

| Symptom | What to do |
|---|---|
| `up` fails with "permission denied" on the Docker socket (Linux) | Add your user to the `docker` group and log in again |
| `up` fails with "port is already allocated" | Another program uses 8000, 5432 or 8333; see "Port already in use" in §12 |
| The app works on the server but not from your browser | With `FF_API_BIND=127.0.0.1` it is local only: use the SSH tunnel, or set `FF_API_BIND=0.0.0.0` **and** allow the port in the security group / firewall (§3.4). Check with `docker compose --profile app ps`: the api line shows `0.0.0.0:8000->8000` when it is open |
| `models` exits with an error | It needs internet the first time; check the connection and run `docker compose --profile app up -d` again |
| `api` stays "starting" or "unhealthy" | `docker compose exec api figurefootnote doctor` names the failing check; `docker compose logs migrate models api` |
| `doctor` says migrations are pending | `docker compose --profile app up -d` (re-runs `migrate`) |
| The worker is killed during a large scan (exit code 137) | Docker ran out of memory: give Docker at least 8 GB (§2), then press **retry** |
| An upload stays "queued" | Start the worker: `docker compose --profile app up -d worker` |
| An upload shows "interrupted" or "no sign of life from the worker" | The worker stopped mid-job. Start it, then press **retry** |
| `ingest` exits 3 (`stale_pipeline`) | The file was added by an older version; add `--rebuild` |
| `ingest` fails on a long scan | Raise `FF_DOCLING_TIMEOUT_S` in `.env` (§13.2); `docker compose exec api figurefootnote builds list --document KEY` shows the error |
| `rejected: cannot open PDF` | The file is encrypted or damaged; save an unprotected copy |
| `ingest` says the file does not exist | In Docker, paths are inside the container: put the file in `data/` and use `/app/data/NAME.pdf` |
| The library shows "failed" for a document | `docker compose exec api figurefootnote builds list --document KEY` shows why; fix and add it again |
| A model on `/ask` is greyed out or "not usable" | Its provider's key (`FF_OPENAI_API_KEY`, `FF_ANTHROPIC_API_KEY`, `FF_GEMINI_API_KEY`) is missing, or `FF_LOCAL_ONLY=true`. Add it and restart (§13.2) |
| A newly added model gives "provider error" | The model ID is probably wrong; remove it on `/models` and add the exact ID from the provider's documentation |
| Every question is "policy blocked" | Set `FF_ANSWER_PROVIDER`, `FF_ANSWER_MODEL` and `FF_OPENAI_API_KEY` in `.env`, check `FF_LOCAL_ONLY` is not `true`, then restart (§13.2) |
| "insufficient evidence" though you know it's there | Try the wording the document uses; check the page in the inspector, since a scan may have been read poorly; or search to see what is found |
| HTTP 429 "busy" or "daily answer budget used" | Wait for the `Retry-After` time, or raise the limits in §10.2 |
| Figures have no descriptions | No key, local-only mode, "describe figures" was unticked, or the per-run cap was reached. Fill them in with `docker compose exec api figurefootnote enrich --document KEY` |

## 15. Questions

**Do I need to build a "golden dataset" before using my own PDFs?** No. Any PDF works as soon as it is added; nothing is trained or tuned on your documents. The evaluation sets in `eval/` (questions with known answers) only *measure* quality, on the documents they were written for. Every answer is still checked automatically (citations, quotes, numbers), whatever the document. If you want a number for how well it does on *your* kind of documents, write 20–50 questions with their answers and pages in the same format (see `eval/README.md`) and run `figurefootnote eval retrieval` / `eval answers` on them; the retrieval eval is free, and the answer eval makes about one paid call per question (results are cached, so re-runs are free).

**Which model should I use?** The default OpenAI model is the only one whose quality has been measured here. Other models (§7) get the same evidence and the same checks; compare them on a few of your own questions.

## Appendix: running without Docker (development)

For development, or to run the backup scripts, install [uv](https://docs.astral.sh/uv/) and run the app on the host, with only the database and file store in Docker:

```bash
docker compose up -d postgres seaweedfs --wait
uv sync                                     # Python 3.12 and the locked dependencies
uv run figurefootnote migrate
uv run figurefootnote models fetch          # about 1 GB of pinned models, once
uv run figurefootnote doctor
uv run figurefootnote serve                 # http://127.0.0.1:8000
uv run figurefootnote worker                # in a second terminal: ingests uploads
```

Every `docker compose exec api figurefootnote …` command in this guide becomes `uv run figurefootnote …`, and file paths are ordinary paths on your machine. Don't run the host `serve` and the Docker `api` at the same time: both use port 8000.

More detail: the [README](../README.md) lists every command, and the release notes list what's new ([0.2.0](releases/0.2.0.md)) and measured quality and known limitations ([0.1.0](releases/0.1.0.md)).
