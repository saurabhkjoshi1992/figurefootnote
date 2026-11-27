"""Derive an image-only copy of a PDF's first pages (evaluation input, not runtime code).

Many public scans already carry a legacy OCR text layer, so the parser never needs to
OCR them. To exercise the OCR path on real scan pixels, this rasterises the first N
pages and writes a new PDF that contains only those images: no text layer.

Usage: uv run python scripts/make_image_only.py SRC.pdf OUT.pdf [--pages 4] [--dpi 200]
"""

from __future__ import annotations

import argparse
import io

import pypdfium2 as pdfium
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--pages", type=int, default=4)
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    src = pdfium.PdfDocument(a.src)
    c = Canvas(a.out, invariant=1)
    for i in range(min(a.pages, len(src))):
        page = src[i]
        w, h = page.get_size()
        # Grayscale, like a typical archive scan. draw_annots=False and no text layer
        # is carried over: only pixels.
        img = page.render(scale=a.dpi / 72, grayscale=True, draw_annots=False).to_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        c.setPageSize((w, h))
        c.drawImage(ImageReader(buf), 0, 0, width=w, height=h)
        c.showPage()
    c.save()
    print(f"wrote {a.out}: {min(a.pages, len(src))} image-only pages at {a.dpi} dpi")


if __name__ == "__main__":
    main()
