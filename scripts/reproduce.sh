#!/usr/bin/env bash
# Reproduce the release from a clean copy of the repository with 0 model calls: an isolated
# Compose project, the library rebuilt from eval/library.json, the shipped model-output
# caches imported, everything ingested, then the evals compared with the released metrics.
#
# Usage: scripts/reproduce.sh [--ref REF] [--seed DIR] [--keep]
#   --ref REF   reproduce a git ref (git archive); default: the working tree's files that a
#               commit would contain (tracked + untracked, minus .gitignore'd: no .env, no data)
#   --seed DIR  copy library PDFs from DIR when present (still sha256-checked) instead of
#               downloading them
#   --keep      leave the Compose project and the work directory for inspection
# Env: DOCKER (default docker), FF_PG_PORT (56432), FF_S3_PORT (59333).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
release="release/0.1.0"
DOCKER="${DOCKER:-docker}"
ref="" seed="" keep=0
while [ $# -gt 0 ]; do
  case "$1" in
    --ref) ref="$2"; shift 2 ;;
    --seed) seed="$(cd "$2" && pwd)"; shift 2 ;;
    --keep) keep=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
work="$(mktemp -d -t ff-repro-XXXX)"; project="ff-repro-$$"
cleanup() {
  if [ "$keep" = 1 ]; then echo "kept: $work (project $project)"; return; fi
  (cd "$work" && $DOCKER compose -p "$project" down -v >/dev/null 2>&1) || true
  rm -rf "$work"
}
trap cleanup EXIT

echo "== 1. clean copy -> $work"
if [ -n "$ref" ]; then
  git -C "$repo" archive "$ref" | tar -x -C "$work"
else
  (cd "$repo" && git ls-files -z --cached --others --exclude-standard) |
    (cd "$repo" && while IFS= read -r -d '' f; do
       [ -e "$f" ] && mkdir -p "$work/$(dirname "$f")" && cp -p "$f" "$work/$f"; done)
fi
cd "$work"

echo "== 2. no keys: the providers are named only so cached results can be matched"
export FF_PG_PORT="${FF_PG_PORT:-56432}" FF_S3_PORT="${FF_S3_PORT:-59333}"
export FF_DATABASE_URL="postgresql://ff:ff@127.0.0.1:${FF_PG_PORT}/figurefootnote"
export FF_S3_ENDPOINT="http://127.0.0.1:${FF_S3_PORT}"
export FF_OPENAI_API_KEY= FF_ANTHROPIC_API_KEY= FF_GEMINI_API_KEY= FF_LOCAL_ONLY=true
export FF_VLM_PROVIDER=openai FF_VLM_MODEL=gpt-5.4-mini-2026-03-17 FF_VLM_MAX_CALLS_PER_RUN=0
export FF_ANSWER_PROVIDER=openai FF_ANSWER_MODEL=gpt-5.4-2026-03-05 FF_ANSWER_MAX_CALLS_PER_RUN=0

echo "== 3. environment, services, schema, models"
uv lock --check --offline   # the lockfile matches pyproject.toml
uv sync --frozen --quiet
$DOCKER compose -p "$project" up -d postgres seaweedfs --wait
uv run figurefootnote migrate
uv run figurefootnote models verify || uv run figurefootnote models fetch

echo "== 4. library (sha256-checked) and the shipped description cache"
uv run python scripts/fetch_library.py ${seed:+--seed "$seed"}
uv run figurefootnote cache import "$release/caches" --only annotations

echo "== 5. ingest every document"
uv run python scripts/fetch_library.py --list | while IFS=$'\t' read -r key path; do
  uv run figurefootnote ingest "$path" --document-key "$key" > "$work/ingest-$key.json" 2>/dev/null
  python3 -c "import json,sys; r=json.load(open(sys.argv[1])); e=r['summary'].get('enrichment',{}); print(f\"   {sys.argv[2]}: {r['outcome']}/{r['build_status']}, describer calls {e.get('model_calls', 0)}\")" "$work/ingest-$key.json" "$key"
done

echo "== 6. evals with 0 model calls, compared with the released metrics"
uv run figurefootnote cache import "$release/caches" --only answers
uv run figurefootnote eval retrieval --dataset eval/dev.jsonl --out "$work/runs" > /dev/null
uv run figurefootnote eval answers --dataset eval/dev.jsonl --out "$work/runs" > /dev/null
ret="$(ls -d "$work"/runs/*/ | grep -v answers | head -1)metrics.json"
ans="$(ls -d "$work"/runs/*-answers/ | head -1)metrics.json"
status=0
uv run python scripts/compare_metrics.py "$release/metrics/retrieval-dev.json" "$ret" || status=1
uv run python scripts/compare_metrics.py "$release/metrics/answers-dev.json" "$ans" || status=1
python3 -c "import json,sys; m=json.load(open(sys.argv[1])); r=m['run']; print(f\"   answer calls: {r['http_attempts']}, cache hits: {m['overall']['cache_hits']}/{m['questions']}\"); sys.exit(0 if r['http_attempts']==0 and m['overall']['cache_hits']==m['questions'] else 1)" "$ans" || status=1
[ "$status" = 0 ] && echo "REPRODUCED: identical metrics, 0 model calls" || echo "NOT REPRODUCED (see differences above)"
exit "$status"
