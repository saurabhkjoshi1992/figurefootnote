"""PDF primitives on top of pypdfium2: geometry, text layer, rendering, crop math.

Coordinate convention used everywhere else in figurefootnote:
  PDF points, origin at the top-left of the *displayed* page (after /Rotate),
  x to the right, y downward. A bbox is (l, t, r, b) with l < r and t < b.
pdfium's get_size() and render() already work in displayed space; parsers may report
bottom-left origins, which `to_top_left` converts.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


class PdfError(ValueError):
    """The bytes are not a PDF pdfium can open."""


@dataclass(frozen=True)
class BBox:
    l: float  # noqa: E741
    t: float
    r: float
    b: float

    @property
    def width(self) -> float:
        return self.r - self.l

    @property
    def height(self) -> float:
        return self.b - self.t

    def as_list(self) -> list[float]:
        return [round(self.l, 2), round(self.t, 2), round(self.r, 2), round(self.b, 2)]


@dataclass(frozen=True)
class PageGeometry:
    page_no: int  # 1-based
    width_pt: float  # displayed
    height_pt: float  # displayed
    rotation: int  # /Rotate, clockwise degrees
    mediabox: tuple[float, float, float, float]  # unrotated user space (l, b, r, t)


def open_pdf(path: Path | str) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as e:
        raise PdfError(f"cannot open PDF: {e}") from e


def page_geometry(page: pdfium.PdfPage, page_no: int) -> PageGeometry:
    w, h = page.get_size()
    return PageGeometry(
        page_no=page_no,
        width_pt=float(w),
        height_pt=float(h),
        rotation=int(page.get_rotation()) % 360,
        mediabox=tuple(float(v) for v in page.get_mediabox()),
    )


def page_text_layer(page: pdfium.PdfPage) -> str:
    """The PDF's own text layer (empty for pure scans). Line breaks normalised."""
    tp = page.get_textpage()
    try:
        return tp.get_text_range().replace("\r\n", "\n").replace("\r", "\n")
    finally:
        tp.close()


def render_page(page: pdfium.PdfPage, dpi: int) -> Image.Image:
    """Render the displayed page, vector graphics included, at the given DPI."""
    return page.render(scale=dpi / 72.0, may_draw_forms=True).to_pil().convert("RGB")


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def to_top_left(l: float, t: float, r: float, b: float, bottom_left: bool, page_h: float) -> BBox:  # noqa: E741
    """Normalise a parser bbox. With a bottom-left origin, `t` is the larger y."""
    if bottom_left:
        top, bottom = page_h - t, page_h - b
    else:
        top, bottom = t, b
    return BBox(min(l, r), min(top, bottom), max(l, r), max(top, bottom))


def bbox_within(bbox: BBox, width: float, height: float, tol: float) -> bool:
    return (
        bbox.l >= -tol
        and bbox.t >= -tol
        and bbox.r <= width + tol
        and bbox.b <= height + tol
        and bbox.width > 0
        and bbox.height > 0
    )


def crop_box_px(
    bbox: BBox, dpi: int, pad_pt: float, img_w: int, img_h: int, min_px: int = 4
) -> tuple[int, int, int, int] | None:
    """Pixel crop box for a bbox, padded and clamped to the image. None if degenerate."""
    s = dpi / 72.0
    x0 = max(0, int((bbox.l - pad_pt) * s))
    y0 = max(0, int((bbox.t - pad_pt) * s))
    x1 = min(img_w, round((bbox.r + pad_pt) * s))
    y1 = min(img_h, round((bbox.b + pad_pt) * s))
    if x1 - x0 < min_px or y1 - y0 < min_px:
        return None
    return x0, y0, x1, y1
