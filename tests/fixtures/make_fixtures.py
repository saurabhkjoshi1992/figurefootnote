"""Generate small, deterministic PDF fixtures for tests.

report.pdf  (born-digital, 3 pages)
  p1  title, prose, "Table 1" caption, a header table with units and a footnote marker,
      the footnote text
  p2  a vector-drawn bar chart (reportlab.graphics: lines and rectangles, no bitmap)
      with a "Figure 1" caption
  p3  a page carrying /Rotate 90
scan.pdf    (1 page, image-only: rasterised text, slight skew and noise, no text layer)

Usage: python tests/fixtures/make_fixtures.py OUT_DIR
"""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import reportlab
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

# Values the tests assert on. They live with the fixtures, not in runtime code.
TABLE_HEADER = ["Region", "Revenue (USD m)", "Margin (%)", "Headcount"]
TABLE_ROWS = [
    ["North", "412.5", "18.2", "1,204"],
    ["South", "298.1", "15.7", "986"],
    ["East", "355.0", "21.4", "1,110"],
    ["West", "187.3", "9.8*", "642"],
]
TABLE_CAPTION = "Table 1: Operating results by region, fiscal 2025."
TABLE_FOOTNOTE = "* Restated after divestiture of the coastal unit."
FIGURE_CAPTION = "Figure 1: Quarterly revenue by region, USD m."
CHART_SERIES = {"North": [96, 101, 104, 111], "South": [70, 73, 76, 79]}
ROTATED_HEADING = "Appendix A: Site List"
SCAN_LINES = [
    "INSPECTION NOTICE",
    "Unit 7 pressure valve inspected on 12 March 2024.",
    "Result: PASS. Next inspection due within 180 days.",
    "Inspector: field team B",
]

_VERA = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"


def _wrap(c: Canvas, text: str, x: float, y: float, width: float, leading: float = 14) -> float:
    words, line = text.split(), ""
    for w in words:
        trial = f"{line} {w}".strip()
        if c.stringWidth(trial, "Helvetica", 10.5) > width:
            c.drawString(x, y, line)
            y -= leading
            line = w
        else:
            line = trial
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y


def _draw_table(c: Canvas, x: float, y_top: float) -> float:
    col_w = [110, 120, 90, 90]
    row_h = 20
    rows = [TABLE_HEADER, *TABLE_ROWS]
    for r, row in enumerate(rows):
        y = y_top - (r + 1) * row_h
        if r == 0:
            c.setFillColor(colors.HexColor("#dde4ee"))
            c.rect(x, y, sum(col_w), row_h, stroke=0, fill=1)
            c.setFillColor(colors.black)
        cx = x
        for ci, cell in enumerate(row):
            c.setFont("Helvetica-Bold" if r == 0 else "Helvetica", 10)
            if ci == 0:
                c.drawString(cx + 6, y + 6, cell)
            else:
                c.drawRightString(cx + col_w[ci] - 6, y + 6, cell)
            cx += col_w[ci]
    # rules
    c.setLineWidth(0.6)
    total_h = len(rows) * row_h
    c.line(x, y_top, x + sum(col_w), y_top)
    c.line(x, y_top - row_h, x + sum(col_w), y_top - row_h)
    c.line(x, y_top - total_h, x + sum(col_w), y_top - total_h)
    return y_top - total_h


def _bar_chart() -> Drawing:
    d = Drawing(400, 230)
    ch = VerticalBarChart()
    ch.x, ch.y, ch.width, ch.height = 50, 40, 320, 160
    ch.data = list(CHART_SERIES.values())
    ch.categoryAxis.categoryNames = ["Q1", "Q2", "Q3", "Q4"]
    ch.valueAxis.valueMin, ch.valueAxis.valueMax, ch.valueAxis.valueStep = 0, 120, 20
    ch.bars[0].fillColor = colors.HexColor("#2f6db5")
    ch.bars[1].fillColor = colors.HexColor("#e08a2c")
    ch.barLabelFormat = "%d"
    ch.barLabels.nudge = 7
    ch.barLabels.fontSize = 7
    d.add(ch)
    d.add(String(10, 120, "USD m", fontSize=8, textAnchor="middle", angle=90))
    d.add(String(300, 215, "North", fontSize=8, fillColor=colors.HexColor("#2f6db5")))
    d.add(String(340, 215, "South", fontSize=8, fillColor=colors.HexColor("#e08a2c")))
    return d


def make_report(path: Path) -> None:
    c = Canvas(str(path), pagesize=A4, invariant=1)
    c.setTitle("Regional Operations Review 2025")
    w, h = A4
    margin = 60

    # Page 1: prose + table + footnote
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin, h - 80, "Regional Operations Review 2025")
    c.setFont("Helvetica", 10.5)
    y = _wrap(
        c,
        "This review summarises operating results for the four regions during fiscal 2025. "
        "Revenue grew in every region except West, where a divestiture reduced the asset base. "
        "Margins are reported before group overhead allocation.",
        margin,
        h - 115,
        w - 2 * margin,
    )
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(margin, y - 14, TABLE_CAPTION)
    y = _draw_table(c, margin, y - 24)
    c.setFont("Helvetica", 8.5)
    c.drawString(margin, y - 16, TABLE_FOOTNOTE)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, y - 60, "1. Outlook")
    c.setFont("Helvetica", 10.5)
    _wrap(
        c,
        "Management expects North and East to continue expanding while South stabilises. "
        "Capital spending will focus on maintenance rather than new capacity.",
        margin,
        y - 80,
        w - 2 * margin,
    )
    c.showPage()

    # Page 2: vector chart + caption
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, h - 80, "2. Quarterly trend")
    c.setFont("Helvetica", 10.5)
    _wrap(
        c,
        "Quarterly revenue rose steadily in North and South. The chart below is drawn with "
        "vector primitives only; it contains no embedded bitmap.",
        margin,
        h - 105,
        w - 2 * margin,
    )
    renderPDF.draw(_bar_chart(), c, margin + 10, h - 400)
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(margin, h - 420, FIGURE_CAPTION)
    c.setFont("Helvetica", 10.5)
    _wrap(
        c,
        "Seasonality was limited; the fourth quarter was the strongest in both regions.",
        margin,
        h - 450,
        w - 2 * margin,
    )
    c.showPage()

    # Page 3: a landscape page inside a portrait report, the common real-world case.
    # MediaBox is portrait (595 x 842) and /Rotate 90 turns it clockwise for display,
    # so the displayed page is landscape (842 x 595). reportlab swaps the MediaBox for
    # rotated pages, so we declare the *displayed* size. Content is drawn through a
    # transform so that it reads upright after the viewer applies the rotation.
    disp_w, disp_h = h, w  # displayed landscape size
    c.setPageSize((disp_w, disp_h))
    c.setPageRotation(90)
    c.saveState()
    c.translate(w, 0)  # user-space width of the portrait MediaBox
    c.rotate(90)  # local (u, v) in displayed landscape coordinates
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, disp_h - 70, ROTATED_HEADING)
    c.setFont("Helvetica", 10.5)
    _wrap(
        c,
        "Sites are listed in order of commissioning. Each site reports monthly to the "
        "regional office responsible for it.",
        margin,
        disp_h - 95,
        disp_w - 2 * margin,
    )
    c.restoreState()
    c.showPage()
    c.save()


def _scan_image(dpi: int = 200) -> Image.Image:
    w_px, h_px = int(8.27 * dpi), int(11.69 * dpi)
    img = Image.new("L", (w_px, h_px), 250)
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype(str(_VERA), size=int(0.22 * dpi))
    body_font = ImageFont.truetype(str(_VERA), size=int(0.14 * dpi))
    x, y = int(0.9 * dpi), int(1.1 * dpi)
    for i, line in enumerate(SCAN_LINES):
        font = title_font if i == 0 else body_font
        draw.text((x, y), line, fill=25, font=font)
        y += int(0.45 * dpi) if i == 0 else int(0.3 * dpi)
    img = img.rotate(0.7, resample=Image.Resampling.BICUBIC, fillcolor=250)
    rng = random.Random(1234)
    px = img.load()
    for _ in range(w_px * h_px // 300):
        px[rng.randrange(w_px), rng.randrange(h_px)] = rng.randrange(120, 230)
    return img.filter(ImageFilter.GaussianBlur(0.5))


def make_scan(path: Path) -> None:
    buf = io.BytesIO()
    _scan_image().save(buf, format="PNG", optimize=False)
    buf.seek(0)
    c = Canvas(str(path), pagesize=A4, invariant=1)
    w, h = A4
    c.drawImage(ImageReader(buf), 0, 0, width=w, height=h)
    c.showPage()
    c.save()


def generate(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"report": out_dir / "report.pdf", "scan": out_dir / "scan.pdf"}
    make_report(paths["report"])
    make_scan(paths["scan"])
    return paths


if __name__ == "__main__":
    for name, p in generate(Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures-out")).items():
        print(name, p, p.stat().st_size)
