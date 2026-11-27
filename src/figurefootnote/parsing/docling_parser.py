"""Docling adapter: PDF -> ParsedDocument.

Verified against docling 2.154.0 / docling-core 2.108.0:
* item.prov[*].bbox carries its own coord_origin (BOTTOMLEFT for PDF items) and is
  expressed in the *displayed* page space (rotation applied), same as pdfium renders.
* TableItem.data.table_cells keep row/col offsets, spans and column_header/row_header/
  row_section flags, so header structure and unit strings survive verbatim.
* Text inside a picture (axis labels, bar values) is a child of the PictureItem and is
  skipped by iterate_items(traverse_pictures=False); we keep it in the picture payload.
* OCR runs only on layout regions without PDF text cells (OcrMode.DEFAULT ==
  pdf_aware_layout_regions). Cells keep from_ocr, which we use for attribution.
* Page-level failures are reported in ConversionResult.errors with page_no.
"""

from __future__ import annotations

import gzip
import json
import logging
from importlib import metadata
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorOptions,
    OcrAutoOptions,
    PdfPipelineOptions,
    RapidOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import CoordOrigin
from docling_core.types.doc.document import (
    ContentLayer,
    DoclingDocument,
    PictureItem,
    TableItem,
    TextItem,
)

from figurefootnote.config import Settings
from figurefootnote.parsing.model import ParsedDocument, ParsedElement, ParsedLink, ParsedPage
from figurefootnote.parsing.relations import infer_links
from figurefootnote.pdf import BBox, to_top_left

log = logging.getLogger(__name__)

PARSER_NAME = "docling"
COMPONENTS = (
    "docling",
    "docling-core",
    "docling-ibm-models",
    "docling-parse",
    "rapidocr",
    "onnxruntime",
    "pypdfium2",
)

_LABEL_TO_KIND = {
    "title": "title",
    "section_header": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "list_item": "list_item",
    "caption": "caption",
    "footnote": "footnote",
    "formula": "formula",
    "code": "code",
    "page_header": "page_header",
    "page_footer": "page_footer",
    "reference": "reference",
    "handwritten_text": "paragraph",
    "key_value_region": "form",
    "form": "form",
}


def component_versions() -> dict[str, str]:
    out = {}
    for name in COMPONENTS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def hf_model_revisions(org: str = "docling-project") -> dict[str, dict[str, str]]:
    """{repo: {ref: commit}} for the org's models in the local Hugging Face cache."""
    from huggingface_hub.constants import HF_HUB_CACHE

    out: dict[str, dict[str, str]] = {}
    for d in sorted(Path(HF_HUB_CACHE).glob(f"models--{org}--*")):
        refs = d / "refs"
        if refs.is_dir():
            repo = d.name.removeprefix("models--").replace("--", "/", 1)
            out[repo] = {r.name: r.read_text().strip() for r in sorted(refs.iterdir())}
    return out


class DoclingParser:
    name = PARSER_NAME

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._converter: DocumentConverter | None = None
        self.versions = component_versions()
        self.version = f"docling {self.versions['docling']}"

    # -- configuration --------------------------------------------------------------
    def _ocr_options(self):
        lang = list(self.settings.ocr_lang)
        if self.settings.ocr_engine == "rapidocr":
            return RapidOcrOptions(backend="onnxruntime", **({"lang": lang} if lang else {}))
        return OcrAutoOptions(**({"lang": lang} if lang else {}))

    @property
    def ocr_engine(self) -> str | None:
        if self.settings.ocr_engine == "none":
            return None
        if self.settings.ocr_engine == "rapidocr":
            return f"rapidocr-onnxruntime {self.versions['rapidocr']}"
        return "docling-auto"

    def options(self) -> dict[str, Any]:
        """Everything that changes parser output. Hashed into the build fingerprint."""
        return {
            "do_ocr": self.settings.ocr_engine != "none",
            "ocr_engine": self.settings.ocr_engine,
            "ocr_lang": list(self.settings.ocr_lang),
            "ocr_mode": "default(pdf_aware_layout_regions)",
            "do_table_structure": True,
            "table_cell_matching": True,
            "document_timeout_s": self.settings.docling_timeout_s,
            "components": self.versions,
            # Model weights. The layout model is pinned by commit (docling's default is
            # the moving ref "main"); TableFormer comes from the tag docling pins.
            "layout_model": f"{self._layout_spec().repo_id}@{self.settings.layout_model_revision}",
            "table_model": "docling-project/docling-models@v2.3.0",
        }

    def resolved_models(self) -> dict[str, dict[str, str]]:
        """Commits actually present in the HF cache after parsing (audit trail)."""
        return hf_model_revisions()

    def _layout_spec(self):
        default = PdfPipelineOptions().layout_options.model_spec
        return default.model_copy(update={"revision": self.settings.layout_model_revision})

    def _get_converter(self) -> DocumentConverter:
        if self._converter is None:
            opts = PdfPipelineOptions(
                do_ocr=self.settings.ocr_engine != "none",
                ocr_options=self._ocr_options(),
                do_table_structure=True,
                document_timeout=self.settings.docling_timeout_s,
                accelerator_options=AcceleratorOptions(
                    num_threads=self.settings.docling_threads, device="cpu"
                ),
            )
            opts.layout_options.model_spec = self._layout_spec()
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )
        return self._converter

    # -- parsing ----------------------------------------------------------------------
    def parse(self, pdf_path: Path) -> ParsedDocument:
        try:
            res = self._get_converter().convert(pdf_path, raises_on_error=False)
        except Exception as e:  # parser crashed outright: caller keeps renders + text layer
            log.exception("docling failed on %s", pdf_path)
            return ParsedDocument.total_failure(
                self.name, self.version, f"{type(e).__name__}: {e}", self.ocr_engine
            )

        doc: DoclingDocument = res.document
        pages: dict[int, ParsedPage] = {}
        for no, p in doc.pages.items():
            pages[no] = ParsedPage(no, float(p.size.width), float(p.size.height))
        page_errors: dict[int, list[str]] = {}
        doc_errors: list[str] = []
        for err in res.errors:
            msg = f"{err.component_type.value}:{err.module_name}: {err.error_message}"
            if err.page_no is not None:
                page_errors.setdefault(int(err.page_no), []).append(msg)
            else:
                doc_errors.append(msg)
        for no, msgs in page_errors.items():
            pages.setdefault(no, ParsedPage(no, None, None)).error = "; ".join(msgs)

        # Per-page OCR attribution from layout cells (kept on ConversionResult.pages).
        ocr_boxes: dict[int, list[BBox]] = {}
        for page in res.pages:
            pred = page.predictions
            clusters = pred.layout.clusters if pred and pred.layout else []
            pp = pages.setdefault(page.page_no, ParsedPage(page.page_no, None, None))
            height = pp.height_pt or (page.size.height if page.size else 0.0)
            for cl in clusters:
                for cell in cl.cells:
                    pp.text_cells += 1
                    if cell.from_ocr:
                        pp.ocr_cells += 1
                        bb = cell.rect.to_bounding_box()
                        ocr_boxes.setdefault(page.page_no, []).append(_bbox(bb, height))

        elements, links = self._elements(doc, pages, ocr_boxes)
        heights = {no: p.height_pt or 0.0 for no, p in pages.items()}
        links += infer_links(elements, links, heights)

        raw = gzip.compress(json.dumps(doc.export_to_dict(), ensure_ascii=False).encode(), mtime=0)
        return ParsedDocument(
            parser_name=self.name,
            parser_version=self.version,
            status=res.status.value,
            ocr_engine=self.ocr_engine,
            pages=pages,
            elements=elements,
            links=links,
            errors=doc_errors + [f"page {n}: {m}" for n, ms in page_errors.items() for m in ms],
            raw_output=raw,
            raw_output_name="docling.json.gz",
        )

    def _elements(
        self,
        doc: DoclingDocument,
        pages: dict[int, ParsedPage],
        ocr_boxes: dict[int, list[BBox]],
    ) -> tuple[list[ParsedElement], list[ParsedLink]]:
        elements: list[ParsedElement] = []
        links: list[ParsedLink] = []
        layers = set(ContentLayer)
        for item, _level in doc.iterate_items(included_content_layers=layers):
            if isinstance(item, TableItem):
                kind = "table"
            elif isinstance(item, PictureItem):
                kind = "picture"
            elif isinstance(item, TextItem):
                kind = _LABEL_TO_KIND.get(item.label.value, "other")
            else:
                kind = _LABEL_TO_KIND.get(getattr(item.label, "value", ""), "other")
            text = getattr(item, "text", "") or ""

            for part, prov in enumerate(item.prov or []):
                height = pages.get(prov.page_no, ParsedPage(prov.page_no, None, None)).height_pt
                bbox = _bbox(prov.bbox, height or 0.0) if height else None
                payload: dict[str, Any] = {}
                if kind == "table":
                    payload = _table_payload(item, height or 0.0)
                    text = _table_text(payload)
                    method = "docling.layout+tableformer"
                elif kind == "picture":
                    payload = _picture_payload(item, doc, height or 0.0)
                    method = "docling.layout"
                else:
                    method = "docling.layout"
                if kind != "picture" and bbox is not None:
                    method += "+" + _text_origin(bbox, ocr_boxes.get(prov.page_no, []))
                if kind != "table" and len(item.prov) > 1 and prov.charspan:
                    # Split multi-region text by the parser's character spans.
                    s, e = prov.charspan
                    part_text = text[s:e] or text
                else:
                    part_text = text
                elements.append(
                    ParsedElement(
                        ref=item.self_ref,
                        part_index=part,
                        page_no=prov.page_no,
                        kind=kind,
                        source_label=item.label.value,
                        content_layer=item.content_layer.value,
                        bbox=bbox,
                        text=part_text,
                        method=method,
                        payload=payload,
                    )
                )
            for rel, refs in (
                ("caption", getattr(item, "captions", [])),
                ("footnote", getattr(item, "footnotes", [])),
                ("reference", getattr(item, "references", [])),
            ):
                for ref in refs or []:
                    links.append(ParsedLink(item.self_ref, ref.cref, rel, "parser"))
        return elements, links


def _bbox(bb, page_h: float) -> BBox:
    return to_top_left(bb.l, bb.t, bb.r, bb.b, bb.coord_origin == CoordOrigin.BOTTOMLEFT, page_h)


def _text_origin(bbox: BBox, ocr_boxes: list[BBox]) -> str:
    """'ocr' if OCR cells lie inside this element's region, else 'pdf_text'."""
    for c in ocr_boxes:
        cx, cy = (c.l + c.r) / 2, (c.t + c.b) / 2
        if bbox.l <= cx <= bbox.r and bbox.t <= cy <= bbox.b:
            return "ocr"
    return "pdf_text"


def _table_payload(item: TableItem, page_h: float) -> dict[str, Any]:
    data = item.data
    cells = []
    for c in data.table_cells:
        cells.append(
            {
                "r": c.start_row_offset_idx,
                "c": c.start_col_offset_idx,
                "rs": c.row_span,
                "cs": c.col_span,
                "text": c.text,
                "column_header": bool(c.column_header),
                "row_header": bool(c.row_header),
                "row_section": bool(c.row_section),
                "bbox": _bbox(c.bbox, page_h).as_list() if c.bbox and page_h else None,
            }
        )
    header_rows = sorted({c["r"] for c in cells if c["column_header"]})
    return {
        "num_rows": data.num_rows,
        "num_cols": data.num_cols,
        "header_rows": header_rows,
        "cells": cells,
    }


def _table_text(payload: dict[str, Any]) -> str:
    """Plain pipe-separated rendering of the grid (spans repeated in each covered slot)."""
    grid = [[""] * payload["num_cols"] for _ in range(payload["num_rows"])]
    for c in payload["cells"]:
        for r in range(c["r"], min(c["r"] + c["rs"], payload["num_rows"])):
            for k in range(c["c"], min(c["c"] + c["cs"], payload["num_cols"])):
                grid[r][k] = c["text"]
    return "\n".join(" | ".join(row) for row in grid)


def _picture_payload(item: PictureItem, doc: DoclingDocument, page_h: float) -> dict[str, Any]:
    child_texts = []
    for child, _ in doc.iterate_items(root=item, traverse_pictures=True):
        if child is item or not isinstance(child, TextItem) or not child.text:
            continue
        prov = child.prov[0] if child.prov else None
        child_texts.append(
            {
                "text": child.text,
                "bbox": _bbox(prov.bbox, page_h).as_list() if prov and page_h else None,
            }
        )
    return {
        "child_texts": child_texts,  # printed text inside the figure, as the parser read it
        "has_embedded_image": item.image is not None,
    }
