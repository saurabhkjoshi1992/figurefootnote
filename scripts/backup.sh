#!/usr/bin/env bash
# Back up the running Compose stack: the database (pg_dump, custom format) and the object
# store (a bucket mirror with sha256s), plus a manifest. Row counts are taken from the same
# database snapshot the dump is made from (pg_export_snapshot + pg_dump --snapshot), so a
# write during the backup cannot make the restore drill fail. Stop ingestion while backing
# up: objects are mirrored after the dump (the API itself writes no objects). The backup
# also records a dev retrieval run, which every restore drill compares against.
# Usage: scripts/backup.sh [OUT_DIR]          (default backups/<UTC time>)
# Env: DOCKER (default "docker"), FF_* settings as usual.
set -euo pipefail
cd "$(dirname "$0")/.."
export DOCKER="${DOCKER:-docker}"
out="${1:-backups/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out"
uv run --offline python - "$out" <<'PY'
import hashlib, json, os, shlex, subprocess, sys
from pathlib import Path
import psycopg
from psycopg.rows import dict_row
from figurefootnote.config import get_settings
out = Path(sys.argv[1])
conn = psycopg.connect(get_settings().database_url, row_factory=dict_row)
conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
with conn.transaction():
    conn.execute("SET TRANSACTION READ ONLY")
    snapshot = conn.execute("SELECT pg_export_snapshot() AS s").fetchone()["s"]
    tables = [r["tablename"] for r in conn.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")]
    counts = {t: conn.execute(f'SELECT count(*) AS n FROM "{t}"').fetchone()["n"] for t in tables}
    migrations = [r["version"] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY 1")]
    # The snapshot stays valid while this transaction is open: dump exactly what we counted.
    with (out / "db.dump").open("wb") as f:
        subprocess.run([*shlex.split(os.environ["DOCKER"]), "compose", "exec", "-T", "postgres",
                        "pg_dump", "-U", "ff", "-Fc", f"--snapshot={snapshot}", "figurefootnote"],
                       stdout=f, check=True)
conn.close()
dump = out / "db.dump"
manifest = {"migrations": migrations, "row_counts": counts, "snapshot": snapshot,
            "db_dump": {"bytes": dump.stat().st_size,
                        "sha256": hashlib.sha256(dump.read_bytes()).hexdigest()}}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
PY
uv run --offline figurefootnote backup objects --out "$out" > "$out/objects.summary.json"
tmp="$(mktemp -d)"
uv run --offline figurefootnote eval retrieval --dataset eval/dev.jsonl --out "$tmp" > /dev/null
cp "$(ls -d "$tmp"/*/ | head -1)metrics.json" "$out/retrieval-dev.json"
rm -rf "$tmp"
uv run --offline python - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); m = json.loads((out / "manifest.json").read_text())
m["objects"] = json.loads((out / "objects.summary.json").read_text())
(out / "manifest.json").write_text(json.dumps(m, indent=2))
print(json.dumps({k: v for k, v in m.items() if k != "row_counts"}, indent=2))
PY
echo "backup written to $out"
