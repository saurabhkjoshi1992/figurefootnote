"""Parser-neutral extraction records.

A parser adapter (Docling today) turns a PDF into a ParsedDocument. Everything
downstream (storage, validation, the UI) only sees these dataclasses, so swapping or
upgrading the parser touches one adapter module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from figurefootnote.pdf import BBox

# Normalised element kinds. `source_label` keeps the parser's own label.
KINDS = (
    "title",
    "heading",
    "paragraph",
    "list_item",
    "caption",
    "footnote",
    "table",
    "picture",
    "formula",
    "code",
    "page_header",
    "page_footer",
    "reference",
    "form",
    "other",
    "page_text",  # fallback: the page's own PDF text layer when the parser yields nothing
)


@dataclass
class ParsedElement:
    ref: str  # parser item reference, unique per document
    part_index: int  # >0 when an item spans several regions/pages
    page_no: int
    kind: str
    source_label: str
    content_layer: str
    bbox: BBox | None  # top-left origin, displayed page points
    text: str
    method: str  # how the content was obtained, e.g. "docling.layout+pdf_text"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedLink:
    from_ref: str
    to_ref: str
    relation: str  # caption | footnote | reference
    method: str  # "parser" or "heuristic.<name>"


@dataclass
class ParsedPage:
    page_no: int
    width_pt: float | None  # parser's view of the displayed page size
    height_pt: float | None
    text_cells: int = 0  # text cells the parser used on this page
    ocr_cells: int = 0  # ... of which came from OCR
    error: str | None = None  # page-level parser error, if any


@dataclass
class ParsedDocument:
    parser_name: str
    parser_version: str
    status: str  # parser's own status string
    ocr_engine: str | None
    pages: dict[int, ParsedPage]
    elements: list[ParsedElement]
    links: list[ParsedLink]
    errors: list[str] = field(default_factory=list)
    raw_output: bytes | None = None  # gzipped full parser output, stored as an artifact
    raw_output_name: str = "parser.json.gz"
    failed: bool = False  # the parser could not process the document at all

    @classmethod
    def total_failure(
        cls, parser_name: str, parser_version: str, error: str, ocr_engine: str | None
    ) -> ParsedDocument:
        return cls(
            parser_name=parser_name,
            parser_version=parser_version,
            status="failure",
            ocr_engine=ocr_engine,
            pages={},
            elements=[],
            links=[],
            errors=[error],
            failed=True,
        )
