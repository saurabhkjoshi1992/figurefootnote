"""Operational checks: readiness and pinned models.

    readiness(conn, store, settings, need=("api",)) -> {"ready": bool, "checks": {...}}
    required_models(settings) -> [ModelPin]      every model, pinned by commit
    verify_models(settings) -> {repo: {...}}     present in the HF cache at that commit?
    fetch_models(settings)                       download them by running the real loaders

`/readyz` and `figurefootnote doctor` call `readiness`; `/healthz` stays a liveness check
(the process answers). Containers run with HF_HUB_OFFLINE=1 after `models fetch`, so a
model can never change silently underneath a running system.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import psycopg

from figurefootnote import db
from figurefootnote.config import TABLE_MODEL_COMMIT, TABLE_MODEL_REF

WEIGHT_SUFFIXES = {".safetensors", ".bin", ".onnx", ".pt", ".pth", ".ckpt"}


@dataclass(frozen=True)
class ModelPin:
    repo: str
    revision: str  # what the loader asks for: a commit, or a tag
    commit: str  # the commit it must resolve to
    needed_by: tuple[str, ...]  # "api" (search), "ingest"


def required_models(settings) -> list[ModelPin]:
    return [
        ModelPin(settings.embedding_model, settings.embedding_revision,
                 settings.embedding_revision, ("api", "ingest")),
        ModelPin(settings.figure_classifier_model, settings.figure_classifier_revision,
                 settings.figure_classifier_revision, ("ingest",)),
        ModelPin("docling-project/docling-layout-heron", settings.layout_model_revision,
                 settings.layout_model_revision, ("ingest",)),
        # Docling requests the table model by tag; we check the tag still resolves to the
        # commit this pipeline was built and measured with.
        ModelPin("docling-project/docling-models", TABLE_MODEL_REF, TABLE_MODEL_COMMIT,
                 ("ingest",)),
    ]  # fmt: skip


def _cache_dir(repo: str) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))


def verify_models(settings, need: tuple[str, ...] | None = None) -> dict[str, dict]:
    """For each pinned model: present at its commit in the local Hugging Face cache?"""
    out = {}
    for pin in required_models(settings):
        if need is not None and not set(need) & set(pin.needed_by):
            continue
        d = _cache_dir(pin.repo)
        snap = d / "snapshots" / pin.commit
        # Weight files must be there and resolve (snapshot entries are symlinks into blobs):
        # an interrupted download can leave config.json alone.
        weights = (
            [f for f in snap.rglob("*") if f.suffix in WEIGHT_SUFFIXES] if snap.is_dir() else []
        )
        ok = bool(weights) and all(f.exists() and f.stat().st_size > 0 for f in weights)
        detail = f"{pin.repo}@{pin.commit[:12]}"
        if snap.is_dir() and not ok:
            detail += " (weights missing or incomplete)"
        if pin.revision != pin.commit:  # a tag: it must point at the pinned commit
            ref = d / "refs" / pin.revision
            resolved = ref.read_text().strip() if ref.is_file() else None
            if resolved != pin.commit:
                ok = False
                detail += f" (tag {pin.revision} -> {resolved or 'missing'})"
        out[pin.repo] = {"ok": ok, "detail": detail if ok else f"missing: {detail}",
                         "needed_by": list(pin.needed_by)}  # fmt: skip
    return out


def fetch_models(settings, log=print) -> dict[str, dict]:
    """Download every pinned model by running the loaders ingestion and search use, then
    verify. Needs network access (HF_HUB_OFFLINE unset)."""
    import tempfile

    from figurefootnote.enrich.classifier import EfficientNetFigureClassifier
    from figurefootnote.index.embedding import BgeEmbedder
    from figurefootnote.parsing.docling_parser import DoclingParser

    log("embedding model ...")
    BgeEmbedder.from_settings(settings).embed_query("warm up")
    log("figure classifier ...")
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    EfficientNetFigureClassifier.from_settings(settings).classify(buf.getvalue())
    log("Docling layout, table and OCR models (parsing a generated blank page) ...")
    import pypdfium2 as pdfium  # a runtime dependency (reportlab is dev-only)

    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "warmup.pdf"
        doc = pdfium.PdfDocument.new()
        doc.new_page(612, 792)
        doc.save(str(pdf))
        DoclingParser(settings).parse(pdf)  # building the pipeline loads every model
    return verify_models(settings)


def object_store_check(settings, bucket: str | None = None) -> dict:
    """Bucket reachable? With its own client: 2 s timeouts and no retries, so a hung object
    store cannot make a health probe hang (the app's client retries for minutes)."""
    import boto3
    from botocore.config import Config

    bucket = bucket or settings.s3_bucket

    def probe() -> str:
        client = boto3.client(
            "s3", endpoint_url=settings.s3_endpoint, aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key, region_name=settings.s3_region,
            config=Config(s3={"addressing_style": "path"}, connect_timeout=2, read_timeout=2,
                          retries={"max_attempts": 1, "mode": "standard"}),
        )  # fmt: skip
        client.head_bucket(Bucket=bucket)
        return f"bucket {bucket} reachable"

    return _check(probe)


def _check(fn) -> dict:
    try:
        detail = fn()
        return {"ok": True, "detail": detail}
    except Exception as e:  # every failure is a reported check, never a crash
        return {"ok": False, "detail": f"{type(e).__name__}: {e}"[:300]}


def readiness(conn: psycopg.Connection, store, settings, need: tuple[str, ...] = ("api",),
              extra: dict | None = None, store_check: dict | None = None) -> dict:  # fmt: skip
    """Everything a component needs before it can serve. `need`: which models count.
    `store_check`: a result of `object_store_check` made beforehand (the API makes it
    before taking a database connection)."""
    checks: dict[str, dict] = {}

    checks["database"] = _check(lambda: conn.execute("SELECT 1 AS ok").fetchone() and "reachable")

    def migrations() -> str:
        files = [v for v, _ in db._migration_files()]
        done = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations")}
        pending = [v for v in files if v not in done]
        if pending:
            raise RuntimeError(f"pending: {', '.join(pending)} (run figurefootnote migrate)")
        return f"{len(files)} applied"

    checks["migrations"] = _check(migrations)

    checks["object_store"] = store_check or object_store_check(
        settings, getattr(store, "bucket", None)
    )

    def indexes() -> str:
        row = conn.execute(
            "SELECT count(*) AS docs, count(ai.document_id) AS indexed"
            " FROM active_builds ab LEFT JOIN active_indexes ai USING (document_id)"
        ).fetchone()
        if row["indexed"] < row["docs"]:
            raise RuntimeError(f"{row['docs'] - row['indexed']} active build(s) without an index")
        return f"{row['indexed']} document(s) searchable"

    checks["indexes"] = _check(indexes)

    models = verify_models(settings, need)
    missing = [r for r, m in models.items() if not m["ok"]]
    checks["models"] = {
        "ok": not missing,
        "detail": "; ".join(m["detail"] for m in models.values()),
    }
    for name, value in (extra or {}).items():
        checks[name] = value
    return {"ready": all(c["ok"] for c in checks.values()), "checks": checks}
