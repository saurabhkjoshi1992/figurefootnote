"""Docling adapter on the generated fixtures (needs models; no services)."""

import pytest

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def report(docling_parser, pdfs):
    return docling_parser.parse(pdfs["report"])


def test_table_keeps_header_flags_units_and_values(report, expected):
    tables = [e for e in report.elements if e.kind == "table"]
    assert len(tables) == 1
    t = tables[0]
    assert t.page_no == 1
    header = [
        c["text"] for c in sorted(t.payload["cells"], key=lambda c: c["c"]) if c["column_header"]
    ]
    assert header == expected.TABLE_HEADER  # "Revenue (USD m)" survives verbatim
    body = {(c["r"], c["c"]): c["text"] for c in t.payload["cells"] if not c["column_header"]}
    for r, row in enumerate(expected.TABLE_ROWS, start=1):
        assert [body[(r, k)] for k in range(4)] == row


def test_vector_chart_is_detected_as_picture_with_printed_labels(report):
    pics = [e for e in report.elements if e.kind == "picture"]
    assert len(pics) == 1 and pics[0].page_no == 2
    printed = {c["text"] for c in pics[0].payload["child_texts"]}
    assert {"Q1", "Q4", "USD m", "96", "111"} <= printed
    assert "has_embedded_image" in pics[0].payload


def test_captions_and_footnote_are_linked(report, expected):
    by_ref = {e.ref: e for e in report.elements}
    got = {(by_ref[lk.from_ref].kind, lk.relation, by_ref[lk.to_ref].text) for lk in report.links}
    assert ("table", "caption", expected.TABLE_CAPTION) in got
    assert ("table", "footnote", expected.TABLE_FOOTNOTE) in got
    assert ("picture", "caption", expected.FIGURE_CAPTION) in got


def test_rotated_page_bboxes_are_in_displayed_space(report, expected):
    p3 = report.pages[3]
    assert (round(p3.width_pt), round(p3.height_pt)) == (842, 595)
    heading = next(e for e in report.elements if e.page_no == 3 and "Appendix A" in e.text)
    assert heading.bbox.t < 100 and heading.bbox.r < 842  # near the top of the landscape page


def test_scanned_page_goes_through_ocr(docling_parser, pdfs):
    scan = docling_parser.parse(pdfs["scan"])
    assert scan.pages[1].ocr_cells > 0
    text = " ".join(e.text for e in scan.elements).lower()
    assert "inspection notice" in text and "pass" in text
    assert all(e.method.endswith("+ocr") for e in scan.elements)
