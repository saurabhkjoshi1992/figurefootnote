import hashlib

import pytest

from figurefootnote.pdf import (
    BBox,
    bbox_within,
    crop_box_px,
    open_pdf,
    page_geometry,
    page_text_layer,
    render_page,
    to_top_left,
)

pytestmark = pytest.mark.unit


def test_bottom_left_bbox_is_flipped_to_top_left():
    # A box 100pt from the bottom of an 800pt page, 20pt tall.
    b = to_top_left(10, 120, 50, 100, bottom_left=True, page_h=800)
    assert b == BBox(10, 680, 50, 700)


def test_top_left_bbox_is_normalised_only():
    assert to_top_left(50, 30, 10, 10, bottom_left=False, page_h=800) == BBox(10, 10, 50, 30)


def test_crop_box_pads_scales_and_clamps():
    # 144 dpi -> 2 px per pt; 4pt padding = 8px; clamped at 0 and image edge.
    assert crop_box_px(BBox(2, 10, 50, 40), 144, 4, 90, 1000) == (0, 12, 90, 88)


def test_crop_box_rejects_degenerate_regions():
    assert crop_box_px(BBox(10, 10, 10.5, 10.5), 72, 0, 500, 500) is None


def test_bbox_within_tolerance():
    assert bbox_within(BBox(-1, 0, 101, 50), 100, 50, tol=2)
    assert not bbox_within(BBox(0, 0, 110, 50), 100, 50, tol=2)
    assert not bbox_within(BBox(5, 5, 5, 9), 100, 50, tol=2)


def test_rotated_page_geometry_uses_displayed_space(pdfs):
    doc = open_pdf(pdfs["report"])
    g = page_geometry(doc[2], 3)
    assert g.rotation == 90
    assert (round(g.width_pt), round(g.height_pt)) == (842, 595)  # displayed landscape
    assert g.mediabox[2] < g.mediabox[3]  # stored portrait
    img = render_page(doc[2], 72)
    assert img.width > img.height
    assert "Appendix A" in page_text_layer(doc[2])


def test_scanned_fixture_has_no_text_layer(pdfs):
    doc = open_pdf(pdfs["scan"])
    assert page_text_layer(doc[0]).strip() == ""


def test_fixture_generation_is_deterministic(tmp_path, pdfs):
    import make_fixtures

    again = make_fixtures.generate(tmp_path)
    for name in ("report", "scan"):
        assert (
            hashlib.sha256(again[name].read_bytes()).hexdigest()
            == hashlib.sha256(pdfs[name].read_bytes()).hexdigest()
        )
