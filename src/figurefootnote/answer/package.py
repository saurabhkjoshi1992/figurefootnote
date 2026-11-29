"""Context packing: ranked evidence → the package sent to the answer model.

    evidence_package(conn, store, embedder, settings, question, documents=, collection=)
        -> Package(items, record, scope, warnings, omitted)

1. `retrieval.search(limit=FF_ANSWER_TOP_K)` over the scope, pinned to active indexes.
2. Each result becomes one EvidenceItem (E1..En, rank order). Its text is verbatim
   evidence from the result's own elements:
     passage  the passage elements' text
     table    captions + the whole table text, or (when that does not fit) captions,
              header rows and the matched row groups
     figure   captions + the text printed inside the figure
     page     the page-text representation
   The text budget (FF_CONTEXT_TEXT_TOKENS, BGE tokenizer, an approximation of the
   provider's tokens) is shared in rank order. Generated descriptions and chart data go
   into a separate, labelled *derived* note, never into the evidence text.
3. Images under FF_CONTEXT_IMAGES, by priority, then rank:
     a. figure crops
     b. crops of tables whose text is suspect (≤ 2 grid rows, a cell with > 40 numbers,
        or a flattened superscript such as "· 1020"; stage-1 failures #1 and #4)
     c. other table crops
     d. a page render for page results whose text came from OCR (text_source ocr/mixed)
   Images are downscaled to FF_ANSWER_IMAGE_MAX_PX on the longest side.
   The answer backend's profile (providers.registry) can tighten every limit and can
   withhold images altogether (a text-only model), see `limits_for`.
4. The record (stored verbatim in answers.evidence) has text hashes and artifact IDs,
   never image bytes.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from uuid import UUID

import psycopg

from figurefootnote import retrieval
from figurefootnote.answer.contract import EvidenceItem
from figurefootnote.index.chunking import chart_summary
from figurefootnote.storage import ObjectStore

_NUMS = re.compile(r"[-+−]?\d[\d,]*(?:\.\d+)?")
_FLAT_SUPERSCRIPT = re.compile(r"[·×✕*]\s*10\d{1,3}\b")
KIND_LABEL = {"passage": "Passage", "table": "Table", "figure": "Figure", "page": "Page text"}


# What identifies an evidence package for caching: its content only. Build, index,
# element, document and artifact UUIDs differ on every fresh install of the same library,
# so they are stored with the package but never hashed (`content_view`).
CONTENT_KEYS = (
    "id", "kind", "document_key", "document_title", "page_no", "bbox", "text_sha256", "derived",
    "derived_model", "image_sha256", "image_kind", "suspect_text",
)  # fmt: skip


def content_view(record: list[dict]) -> list[dict]:
    return [{k: item.get(k) for k in CONTENT_KEYS} for item in record]


@dataclass(frozen=True)
class Limits:
    """Effective packing limits: the FF_* settings, tightened by the provider's profile."""

    images: bool
    max_images: int
    image_max_px: int
    text_tokens: int
    images_withheld: str | None = None  # why no images are sent, when the profile says so


def limits_for(settings, profile=None, *, images: bool = True) -> Limits:
    """`profile` is a providers.registry.ProviderProfile (or None: settings only). A
    profile can only tighten the settings, so backends without limits of their own pack
    exactly as configured."""

    def tighter(configured: int, own: int | None) -> int:
        return configured if own is None else min(configured, own)

    withheld = None
    if images and profile is not None and not profile.supports_images:
        withheld = f"{profile.name} does not take images"
    return Limits(
        images=images and withheld is None,
        max_images=tighter(settings.context_images, getattr(profile, "max_images", None)),
        image_max_px=tighter(settings.answer_image_max_px, getattr(profile, "max_image_px", None)),
        text_tokens=tighter(
            settings.context_text_tokens, getattr(profile, "max_evidence_tokens", None)
        ),
        images_withheld=withheld,
    )


@dataclass
class Package:
    items: list[EvidenceItem]
    record: list[dict]  # what answers.evidence stores
    scope: list[dict]  # [{document_key, build_id, index_version_id}]
    warnings: list[str] = field(default_factory=list)
    omitted: list[str] = field(default_factory=list)
    retrieval_ms: float | None = None


def suspect_table(payload: dict | None, text: str) -> str | None:
    """Why a table's text should not be trusted without its crop, or None."""
    payload = payload or {}
    if payload.get("num_rows", 99) <= 2:
        return f"{payload.get('num_rows')} grid row(s)"
    for cell in payload.get("cells", []):
        if len(_NUMS.findall(cell.get("text", ""))) > 40:
            return "a cell with more than 40 numbers"
    if _FLAT_SUPERSCRIPT.search(text or ""):
        return "a flattened superscript"
    return None


def _png_capped(data: bytes, max_px: int) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        if max(im.size) <= max_px:
            return data
        im = im.convert("RGB") if im.mode not in ("RGB", "L") else im
        im.thumbnail((max_px, max_px))
        out = io.BytesIO()
        im.save(out, format="PNG", optimize=True)
        return out.getvalue()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Budget:
    def __init__(self, tokens: int, tok) -> None:
        self.left, self.tok = tokens, tok

    def take(self, parts: list[str], omitted: list[str], label: str) -> list[str]:
        """Parts that fit, in order; the rest are recorded as omitted."""
        out = []
        for p in parts:
            p = (p or "").strip()
            if not p:
                continue
            n = self.tok.count(p)
            if n > self.left:
                omitted.append(f"{label}: text ({n} tokens) over budget")
                continue
            self.left -= n
            out.append(p)
        return out

    def fits(self, text: str) -> bool:
        return self.tok.count(text) <= self.left


def _derived_note(conn, element_id: UUID) -> tuple[str | None, str | None]:
    row = conn.execute(
        "SELECT r.output, r.model, ea.status FROM element_annotations ea"
        " JOIN annotation_results r ON r.id = ea.result_id"
        " WHERE ea.element_id = %s AND ea.task = 'description'"
        " AND ea.status IN ('ok', 'ok_stale_context') AND r.status = 'ok'",
        (element_id,),
    ).fetchone()
    if not row or not (row["output"] or {}).get("description"):
        return None, None
    out = row["output"]
    stale = " for an earlier caption or context" if row["status"] == "ok_stale_context" else ""
    lines = [f"Description generated by {row['model']}{stale} (not evidence): {out['description']}"]
    summary = chart_summary(out.get("chart"))
    if summary:
        lines.append(summary)
    return "\n".join(lines), row["model"]


def evidence_package(
    conn: psycopg.Connection,
    store: ObjectStore,
    embedder,
    settings,
    question: str,
    *,
    documents=None,
    collection: str | None = None,
    mode: str = "hybrid",
    images: bool = True,
    limits: Limits | None = None,
) -> Package:
    res = retrieval.search(
        conn, embedder, settings, question, documents=documents, collection=collection,
        mode=mode, limit=settings.answer_top_k, expand=False,
    )  # fmt: skip
    results = res["results"]
    lim = limits or limits_for(settings, images=images)
    images = lim.images
    budget = _Budget(lim.text_tokens, embedder.tokenizer)
    omitted: list[str] = []
    ids = [UUID(e) for r in results for e in r["element_ids"]]
    els = {
        e["id"]: e
        for e in conn.execute(
            "SELECT e.id, e.kind, e.text, e.payload, e.crop_artifact_id, e.page_id"
            " FROM elements e WHERE e.id = ANY(%s)",
            (ids,),
        )
    }
    docs = {
        d["key"]: d
        for d in conn.execute(
            "SELECT id, key, coalesce(title, key) AS title FROM documents WHERE key = ANY(%s)",
            (sorted({r["document_key"] for r in results}),),
        )
    }

    items: list[EvidenceItem] = []
    image_wants: list[tuple[int, int, UUID, str]] = []  # (priority, rank, artifact, kind)
    for r in results:
        label = f"rank {r['rank']}"  # E-ids are assigned after dropping empty items
        eids = [UUID(e) for e in r["element_ids"]]
        head = els.get(eids[0]) if eids else None
        derived = derived_model = None
        suspect = None
        if r["kind"] == "passage":
            parts = budget.take([els[e]["text"] for e in eids if e in els], omitted, label)
        elif r["kind"] in ("table", "figure") and head:
            caps = [
                c["text"]
                for c in conn.execute(
                    "SELECT c.text FROM element_links l JOIN elements c ON c.id = l.to_element_id"
                    " WHERE l.from_element_id = %s AND l.relation = 'caption' ORDER BY c.seq",
                    (head["id"],),
                )
            ]
            if r["kind"] == "table":
                suspect = suspect_table(head["payload"], head["text"])
                body = head["text"]
                if not budget.fits("\n".join([*caps, body])):
                    hdr = (head["payload"] or {}).get("header_rows") or []
                    lines = body.split("\n")
                    reps = conn.execute(
                        "SELECT text FROM representations WHERE id = ANY(%s) ORDER BY ord",
                        ([rep["id"] for rep in r["representations"]],),
                    ).fetchall()
                    body = "\n".join(
                        [*(lines[i] for i in hdr if i < len(lines)), *(x["text"] for x in reps)]
                    )
                    omitted.append(f"{label}: table text reduced to the matched rows")
                parts = budget.take([*caps, body], omitted, label)
            else:
                printed = [t["text"] for t in (head["payload"] or {}).get("child_texts", [])]
                parts = budget.take(
                    [*caps, ("Text printed in the figure: " + " | ".join(printed))
                     if printed else ""], omitted, label,
                )  # fmt: skip
                derived, derived_model = _derived_note(conn, head["id"])
                if derived and not budget.take([derived], omitted, f"{label} derived note"):
                    derived = derived_model = None
        else:  # page results, or an element-less fallback
            reps = conn.execute(
                "SELECT text FROM representations WHERE id = ANY(%s) ORDER BY ord",
                ([rep["id"] for rep in r["representations"]],),
            ).fetchall()
            parts = budget.take([x["text"] for x in reps] or [r["excerpt"]], omitted, label)

        crop = head["crop_artifact_id"] if head else None
        if images and crop and r["kind"] == "figure":
            image_wants.append((0, r["rank"], crop, "crop"))
        elif images and crop and r["kind"] == "table":
            image_wants.append((1 if suspect else 2, r["rank"], crop, "crop"))
        elif images and r["kind"] == "page":
            page = conn.execute(
                "SELECT text_source, render_artifact_id FROM pages"
                " WHERE build_id = %s AND page_no = %s",
                (r["build_id"], r["page_no"]),
            ).fetchone()
            if page and page["text_source"] in ("ocr", "mixed") and page["render_artifact_id"]:
                image_wants.append((3, r["rank"], page["render_artifact_id"], "page_render"))

        if not parts and not (r["kind"] in ("table", "figure") and crop and images):
            omitted.append(f"rank {r['rank']}: no text within budget and no image; dropped")
            continue
        doc = docs[r["document_key"]]
        text = "\n".join(parts)
        items.append(
            EvidenceItem(
                id="",
                kind=r["kind"],
                document_key=r["document_key"],
                document_title=doc["title"],
                page_no=r["page_no"],
                text=text,
                derived=derived,
                derived_model=derived_model,
                meta={
                    "rank": r["rank"],
                    "document_id": str(doc["id"]),
                    "build_id": r["build_id"],
                    "index_version_id": r["index_version_id"],
                    "element_ids": r["element_ids"],
                    "bbox": r["bbox"],
                    "region_url": r["region_url"],
                    "crop_url": r["crop_url"],
                    "suspect_text": suspect,
                },
            )
        )

    # Images by priority, then rank, within the image budget.
    by_rank = {it.meta["rank"]: it for it in items}
    left = lim.max_images
    for prio, rank, art, kind in sorted(image_wants, key=lambda w: (w[0], w[1])):
        it = by_rank.get(rank)
        if it is None:
            continue
        if left <= 0:
            omitted.append(f"rank {rank}: {kind} over the image budget")
            continue
        row = conn.execute(
            "SELECT object_key, sha256 FROM artifacts WHERE id = %s", (art,)
        ).fetchone()
        if row is None:
            omitted.append(f"rank {rank}: {kind} artifact missing")
            continue
        it.image = _png_capped(store.get(row["object_key"]), lim.image_max_px)
        it.image_kind = kind
        it.meta["image_artifact_id"] = str(art)
        it.meta["image_sha256"] = row["sha256"].strip()
        it.meta["image_priority"] = prio
        left -= 1
    # An item kept only for its image, whose image did not fit, carries nothing: drop it.
    kept = [it for it in items if it.text or it.image]
    for it in items:
        if not (it.text or it.image):
            omitted.append(f"rank {it.meta['rank']}: no text and no image within budget; dropped")
    items = []
    for n, it in enumerate(kept, 1):  # deterministic, gap-free E-ids in rank order
        it.id = f"E{n}"
        items.append(it)

    record = [
        {
            "id": it.id,
            "kind": it.kind,
            "document_key": it.document_key,
            "document_title": it.document_title,  # the model sees it
            "page_no": it.page_no,
            "text": it.text,
            "text_sha256": _sha(it.text),
            "derived": it.derived,
            "derived_model": it.derived_model,
            "image_artifact_id": it.meta.get("image_artifact_id"),
            "image_kind": it.image_kind,
            **{k: v for k, v in it.meta.items() if k != "image_artifact_id"},
        }
        for it in items
    ]
    return Package(
        items=items,
        record=record,
        scope=res["scope"],
        warnings=res["warnings"],
        omitted=omitted,
        retrieval_ms=res["timing"].get("total_ms"),
    )
