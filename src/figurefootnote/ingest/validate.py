"""Checks a staged build must pass before it can become active.

Structural checks (any failure blocks activation):
  * one page row per PDF page, numbered 1..N
  * every page that was not render_failed has a render artifact whose object exists
  * every stored element bbox lies inside its page (with tolerance)
  * the share of parser bboxes dropped as out-of-page stays under max_dropped_bbox_rate
    (catches a coordinate-convention break, even on a first build)
  * every table has cells; every table/picture is cropped or explicitly falls back
    to the full page; a crop that failed to store (crop_status=failed) is an error
  * the parser output artifact exists, unless the parser failed outright
  * no page is render_failed

The regression gate (comparison with the active build) is NOT here: it runs at
activation time under the document lock, so its baseline is never stale
(see repository.activate_checked).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import psycopg

from figurefootnote.ingest.repository import build_quality
from figurefootnote.storage import ObjectStore


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": self.checks,
        }


def validate_build(
    conn: psycopg.Connection,
    store: ObjectStore,
    build_id: UUID,
    *,
    expected_pages: int,
    tolerance_pt: float,
    parser_failed: bool,
    max_dropped_bbox_rate: float,
) -> ValidationReport:
    rep = ValidationReport()

    pages = conn.execute(
        "SELECT p.page_no, p.width_pt, p.height_pt, p.extraction_status, a.object_key"
        " FROM pages p LEFT JOIN artifacts a ON a.id = p.render_artifact_id"
        " WHERE p.build_id = %s ORDER BY p.page_no",
        (build_id,),
    ).fetchall()
    numbers = [p["page_no"] for p in pages]
    rep.checks["pages"] = len(pages)
    if numbers != list(range(1, expected_pages + 1)):
        rep.errors.append(f"page rows {len(numbers)} do not cover 1..{expected_pages}")

    for p in pages:
        if p["extraction_status"] == "render_failed":
            rep.errors.append(f"page {p['page_no']}: render failed")
        elif not p["object_key"]:
            rep.errors.append(f"page {p['page_no']}: no render artifact")
        elif not store.exists(p["object_key"]):
            rep.errors.append(f"page {p['page_no']}: render object missing")
    rep.checks["renders_verified"] = sum(1 for p in pages if p["object_key"])

    out_of_bounds = conn.execute(
        "SELECT e.seq, p.page_no FROM elements e JOIN pages p ON p.id = e.page_id"
        " WHERE e.build_id = %s AND e.bbox_l IS NOT NULL AND ("
        "   e.bbox_l < -%s OR e.bbox_t < -%s OR e.bbox_r > p.width_pt + %s"
        "   OR e.bbox_b > p.height_pt + %s OR e.bbox_r <= e.bbox_l OR e.bbox_b <= e.bbox_t)",
        (build_id, *[tolerance_pt] * 4),
    ).fetchall()
    for r in out_of_bounds:
        rep.errors.append(f"element seq {r['seq']} on page {r['page_no']}: bbox outside page")

    bad_tables = conn.execute(
        "SELECT seq FROM elements WHERE build_id = %s AND kind = 'table'"
        " AND jsonb_array_length(COALESCE(payload->'cells', '[]'::jsonb)) = 0",
        (build_id,),
    ).fetchall()
    for r in bad_tables:
        rep.errors.append(f"table seq {r['seq']}: no cells")

    crops = conn.execute(
        "SELECT e.crop_status, a.object_key FROM elements e"
        " LEFT JOIN artifacts a ON a.id = e.crop_artifact_id"
        " WHERE e.build_id = %s AND e.kind IN ('table', 'picture')",
        (build_id,),
    ).fetchall()
    rep.checks["visual_elements"] = len(crops)
    rep.checks["cropped"] = sum(1 for c in crops if c["crop_status"] == "cropped")
    rep.checks["page_fallback"] = sum(1 for c in crops if c["crop_status"] == "page_fallback")
    rep.checks["crop_failed"] = sum(1 for c in crops if c["crop_status"] == "failed")
    for c in crops:
        if c["crop_status"] == "cropped" and not (
            c["object_key"] and store.exists(c["object_key"])
        ):
            rep.errors.append("cropped element without stored crop object")
    if rep.checks["crop_failed"]:
        rep.errors.append(f"{rep.checks['crop_failed']} crop(s) failed to render or store")

    quality = build_quality(conn, build_id)
    rep.checks["dropped_bboxes"] = conn.execute(
        "SELECT count(*) AS n FROM elements WHERE build_id = %s AND payload ? 'dropped_bbox'",
        (build_id,),
    ).fetchone()["n"]
    if quality["dropped_bbox_rate"] > max_dropped_bbox_rate:
        rep.errors.append(
            f"{quality['dropped_bbox_rate']:.0%} of element bboxes fell outside their page "
            f"(limit {max_dropped_bbox_rate:.0%}): coordinate convention broken?"
        )
    elif rep.checks["dropped_bboxes"]:
        rep.warnings.append(f"{rep.checks['dropped_bboxes']} out-of-page bbox(es) dropped")

    has_parser_output = conn.execute(
        "SELECT 1 FROM artifacts WHERE build_id = %s AND kind = 'parser_json'", (build_id,)
    ).fetchone()
    if not parser_failed and not has_parser_output:
        rep.errors.append("parser output artifact missing")

    failed_pages = sum(1 for p in pages if p["extraction_status"] == "parser_failed")
    rep.checks["parser_failed_pages"] = failed_pages
    if failed_pages:
        rep.warnings.append(f"{failed_pages} page(s) fell back to the PDF text layer")
    return rep
