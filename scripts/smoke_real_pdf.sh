#!/usr/bin/env bash
# Smoke-test ingestion of one real PDF (local path or URL) and print what was extracted.
# Requires: docker compose up -d postgres seaweedfs && uv run figurefootnote migrate
# Usage: scripts/smoke_real_pdf.sh PATH_OR_URL DOCUMENT_KEY
set -euo pipefail
src="${1:?path or URL}"
key="${2:?document key}"

uv run figurefootnote ingest "$src" --document-key "$key"

uv run python - "$key" <<'EOF'
import sys
from figurefootnote import db
from figurefootnote.config import get_settings

key = sys.argv[1]
with db.connect(get_settings().database_url, read_only=True) as c:
    b = c.execute(
        "SELECT a.build_id FROM active_builds a JOIN documents d ON d.id = a.document_id"
        " WHERE d.key = %s", (key,)).fetchone()
    if not b:
        sys.exit(f"{key}: no active build")
    bid = b["build_id"]
    print(f"\n{key} active build {bid}")
    for r in c.execute(
        "SELECT extraction_status, text_source, count(*) n FROM pages WHERE build_id = %s"
        " GROUP BY 1, 2 ORDER BY 1, 2", (bid,)):
        print(f"  pages {r['extraction_status']:<14} {r['text_source']:<9} {r['n']}")
    for r in c.execute(
        "SELECT kind, crop_status, count(*) n FROM elements WHERE build_id = %s"
        " GROUP BY 1, 2 ORDER BY 1, 2", (bid,)):
        print(f"  elements {r['kind']:<12} {r['crop_status']:<15} {r['n']}")
    for r in c.execute(
        "SELECT relation, method, count(*) n FROM element_links WHERE build_id = %s"
        " GROUP BY 1, 2", (bid,)):
        print(f"  links {r['relation']:<9} {r['method']:<26} {r['n']}")
    for r in c.execute(
        "SELECT page_no, extraction_status, status_detail FROM pages WHERE build_id = %s"
        " AND extraction_status <> 'ok' ORDER BY page_no", (bid,)):
        print(f"  page {r['page_no']}: {r['extraction_status']} {r['status_detail'] or ''}")
EOF
echo "inspect: http://127.0.0.1:8000/documents/$key/pages/1  (figurefootnote serve)"
