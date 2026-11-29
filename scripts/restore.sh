#!/usr/bin/env bash
# Restore drill: restore a backup made by scripts/backup.sh into a SEPARATE Compose project
# (its own volumes and ports; the stack you backed up is never touched), then verify the
# dump's sha256, row and object counts, readiness, and that dev retrieval is identical to
# the run recorded in the backup.
# Usage: scripts/restore.sh BACKUP_DIR [PROJECT]     (PROJECT must start with ff-restore)
# Env: DOCKER, FF_PG_PORT (default 55432), FF_S3_PORT (default 58333), KEEP=1 to leave it up,
#      REFERENCE=metrics.json to compare against instead of BACKUP_DIR/retrieval-dev.json.
set -euo pipefail
cd "$(dirname "$0")/.."
DOCKER="${DOCKER:-docker}"
src="$(cd "${1:?backup dir}" && pwd)"; project="${2:-ff-restore}"
case "$project" in
  ff-restore*) ;;
  *) echo "refusing project '$project': the drill only ever uses ff-restore* projects" >&2; exit 2 ;;
esac
want="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["db_dump"]["sha256"])' "$src/manifest.json")"
got="$(sha256sum "$src/db.dump" | cut -d' ' -f1)"
[ "$want" = "$got" ] || { echo "db.dump sha256 $got does not match the manifest ($want)" >&2; exit 1; }
export FF_PG_PORT="${FF_PG_PORT:-55432}" FF_S3_PORT="${FF_S3_PORT:-58333}"
export FF_DATABASE_URL="postgresql://ff:ff@127.0.0.1:${FF_PG_PORT}/figurefootnote"
export FF_S3_ENDPOINT="http://127.0.0.1:${FF_S3_PORT}"
cleanup() { [ "${KEEP:-0}" = 1 ] || $DOCKER compose -p "$project" down -v >/dev/null 2>&1 || true; }
trap cleanup EXIT
$DOCKER compose -p "$project" up -d postgres seaweedfs --wait
$DOCKER compose -p "$project" exec -T postgres pg_restore -U ff -d figurefootnote --no-owner --exit-on-error < "$src/db.dump"
uv run --offline figurefootnote backup restore-objects --from "$src"
uv run --offline python - "$src" <<'PY'
import json, sys
from pathlib import Path
from figurefootnote import db
from figurefootnote.config import get_settings
m = json.loads((Path(sys.argv[1]) / "manifest.json").read_text())
bad = []
with db.connect(get_settings().database_url, read_only=True) as c:
    for t, n in m["row_counts"].items():
        got = c.execute(f'SELECT count(*) AS n FROM "{t}"').fetchone()["n"]
        if got != n:
            bad.append(f"{t}: {got} rows, backup had {n}")
print(json.dumps({"tables_checked": len(m["row_counts"]), "mismatches": bad}, indent=2))
sys.exit(1 if bad else 0)
PY
uv run --offline figurefootnote doctor --need api
reference="${REFERENCE:-$src/retrieval-dev.json}"
if [ -f "$reference" ]; then
  tmp="$(mktemp -d)"
  uv run --offline figurefootnote eval retrieval --dataset eval/dev.jsonl --out "$tmp" > /dev/null
  uv run --offline python scripts/compare_metrics.py "$reference" "$(ls -d "$tmp"/*/ | head -1)metrics.json"
  rm -rf "$tmp"
else
  echo "no retrieval reference in the backup: retrieval identity not checked" >&2
fi
echo "restore drill passed (project $project)"
