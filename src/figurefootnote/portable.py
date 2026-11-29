"""Moving derived data and objects between installations.

    export_caches(conn, out_dir) / import_caches(conn, in_dir)
        The model-output caches a release ships: every ok `annotation_results` row (figure
        classifications and descriptions, keyed by crop sha256 + model + prompt + context)
        and every completed eval answer (keyed by question, content-only evidence hash,
        model, prompt and settings) with its citations. A fresh install that imports them
        and ingests the same PDFs reproduces the measured metrics with 0 model calls; a
        cache miss means deterministic output changed, which is itself a finding.

    backup_objects(store, out_dir) / restore_objects(store, in_dir)
        A plain mirror of the object store's bucket with a sha256 manifest.

All files are JSON lines plus a manifest.json with counts and sha256 per file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from figurefootnote.answer import repository as answers

_ANNOTATION_COLUMNS = (
    "input_sha256", "task", "provider", "model", "model_revision", "prompt_version",
    "context_sha256", "context", "status", "output", "error", "latency_ms", "usage",
    "cost_estimate",
)  # fmt: skip
_ANNOTATION_JSON = {"context", "output", "usage"}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def export_caches(conn: psycopg.Connection, out_dir: Path, *, all_answers: bool = False) -> dict:
    """Default: eval answers made by the current validator only (what this release's
    system produces); `all_answers` keeps superseded runs too."""
    from figurefootnote.answer.validate import VALIDATOR_VERSION

    out_dir.mkdir(parents=True, exist_ok=True)
    ann = conn.execute(
        f"SELECT {', '.join(_ANNOTATION_COLUMNS)} FROM annotation_results WHERE status = 'ok'"
        " ORDER BY task, input_sha256, provider, model, prompt_version, context_sha256"
    ).fetchall()
    for r in ann:
        r["input_sha256"] = r["input_sha256"].strip()
        r["cost_estimate"] = float(r["cost_estimate"]) if r["cost_estimate"] is not None else None
    rows = []
    for a in conn.execute(
        "SELECT id FROM answers WHERE cached AND (%s OR answer_settings->>'validator' = %s)"
        " ORDER BY created_at, id",
        (all_answers, VALIDATOR_VERSION),
    ).fetchall():
        full = answers.get(conn, a["id"])
        full.pop("id")
        for k in ("created_at", "cached"):
            full.pop(k, None)
        if full.get("cost_estimate") is not None:
            full["cost_estimate"] = float(full["cost_estimate"])
        full["citations"] = [
            {k: v for k, v in c.items() if k not in ("answer_id", "element_id", "document_id")}
            for c in full["citations"]
        ]
        rows.append(full)
    manifest = {"files": {}}
    for name, data in (("annotation_results.jsonl", ann), ("eval_answers.jsonl", rows)):
        n = _write_jsonl(out_dir / name, data)
        manifest["files"][name] = {"rows": n, "sha256": _sha(out_dir / name)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _check_manifest(in_dir: Path) -> dict:
    manifest = json.loads((in_dir / "manifest.json").read_text())
    for name, meta in manifest["files"].items():
        got = _sha(in_dir / name)
        if got != meta["sha256"]:
            raise ValueError(f"{name}: sha256 {got} does not match the manifest")
    return manifest


def import_caches(conn: psycopg.Connection, in_dir: Path,
                  only: str | None = None) -> dict:  # fmt: skip
    """Idempotent: rows whose cache key already exists are skipped. `only`:
    "annotations" (before ingesting, so enrichment hits the cache) or "answers" (after
    ingesting: citations refer to documents by key)."""
    _check_manifest(in_dir)
    stats = {"annotation_results": 0, "eval_answers": 0, "skipped": 0}
    do_ann, do_ans = only in (None, "annotations"), only in (None, "answers")
    with conn.transaction():
        for line in (
            (in_dir / "annotation_results.jsonl").read_text().splitlines() if do_ann else []
        ):
            r = json.loads(line)
            cur = conn.execute(
                f"INSERT INTO annotation_results ({', '.join(_ANNOTATION_COLUMNS)})"
                f" VALUES ({', '.join(['%s'] * len(_ANNOTATION_COLUMNS))})"
                " ON CONFLICT ON CONSTRAINT annotation_results_cache_key DO NOTHING",
                [Jsonb(r[c]) if c in _ANNOTATION_JSON and r[c] is not None else r[c]
                 for c in _ANNOTATION_COLUMNS],
            )  # fmt: skip
            stats["annotation_results" if cur.rowcount else "skipped"] += 1
        doc_ids = {r["key"]: r["id"] for r in conn.execute("SELECT id, key FROM documents")}
        local = {
            r["key"]: r
            for r in conn.execute(
                "SELECT d.key, ab.build_id, ai.index_version_id FROM documents d"
                " JOIN active_builds ab ON ab.document_id = d.id"
                " LEFT JOIN active_indexes ai ON ai.document_id = d.id"
            )
        }
        for line in (in_dir / "eval_answers.jsonl").read_text().splitlines() if do_ans else []:
            a = json.loads(line)
            key = {k: a[k] for k in answers.CACHE_KEY}
            if answers.find_cached(conn, key) is not None:
                stats["skipped"] += 1
                continue
            _localise(a, local, doc_ids)
            cites = []
            for c in a.pop("citations"):
                key = c.pop("document_key", None)
                doc = doc_ids.get(key)
                if doc is None:
                    raise ValueError(f"cached answer cites a document not in this library: {c}")
                build = local.get(key, {}).get("build_id") or c["build_id"]
                cites.append({**c, "document_id": doc, "element_id": None, "build_id": build})
            answers.insert(conn, a, cites)
            stats["eval_answers"] += 1
    return stats


def _localise(a: dict, local: dict, doc_ids: dict) -> None:
    """Point an imported answer at this install's builds: pinned versions, evidence build,
    index and document IDs, and region links. Element IDs of the exporting install mean
    nothing here, so they and the #el- anchors are dropped; the content (and so the cache
    key) is unchanged."""
    a["pinned"] = {
        k: {
            "build_id": str(local[k]["build_id"]),
            "index_version_id": str(local[k]["index_version_id"]),
        }
        for k in (a.get("pinned") or {})
        if k in local
    }
    for e in a.get("evidence") or []:
        loc = local.get(e.get("document_key"))
        if loc is None:
            continue
        e.update(build_id=str(loc["build_id"]), index_version_id=str(loc["index_version_id"]),
                 document_id=str(doc_ids[e["document_key"]]), element_ids=[],
                 region_url=f"/documents/{e['document_key']}/pages/{e['page_no']}"
                            f"?build={loc['build_id']}")  # fmt: skip
    a["validation"] = {**(a.get("validation") or {}), "imported": True}


def backup_objects(store, out_dir: Path) -> dict:
    """Copy every object of the bucket to out_dir/objects/<key>, with a sha256 manifest."""
    root = out_dir / "objects"
    root.mkdir(parents=True, exist_ok=True)
    entries, total = {}, 0
    paginator = store.client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=store.bucket):
        for obj in page.get("Contents", []):
            data = store.client.get_object(Bucket=store.bucket, Key=obj["Key"])["Body"].read()
            dest = root / obj["Key"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            entries[obj["Key"]] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            total += len(data)
    manifest = {"bucket": store.bucket, "objects": len(entries), "bytes": total,
                "entries": entries}  # fmt: skip
    (out_dir / "objects.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return {k: v for k, v in manifest.items() if k != "entries"}


def restore_objects(store, in_dir: Path) -> dict:
    """Upload a backup made by backup_objects, verifying every object's sha256 first."""
    manifest = json.loads((in_dir / "objects.json").read_text())
    store.ensure_bucket()
    n = 0
    for key, meta in manifest["entries"].items():
        data = (in_dir / "objects" / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"{key}: sha256 does not match the backup manifest")
        store.client.put_object(Bucket=store.bucket, Key=key, Body=data)
        n += 1
    return {"objects": n, "bytes": manifest["bytes"]}
