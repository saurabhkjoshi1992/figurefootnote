import pytest

from figurefootnote.parsing.model import ParsedElement, ParsedLink
from figurefootnote.parsing.relations import infer_links
from figurefootnote.pdf import BBox

pytestmark = pytest.mark.unit


def el(ref, kind, bbox, text="", page=1):
    return ParsedElement(ref, 0, page, kind, kind, "body", BBox(*bbox), text, "test")


def links(elements, existing=()):
    return {
        (lk.from_ref, lk.to_ref, lk.relation)
        for lk in infer_links(elements, list(existing), {1: 800.0})
    }


def test_caption_above_table_and_below_figure():
    els = [
        el("cap1", "paragraph", (50, 90, 300, 100), "Table 2: Results by site"),
        el("tab", "table", (50, 105, 400, 200)),
        el("pic", "picture", (50, 300, 400, 500)),
        el("cap2", "paragraph", (50, 505, 300, 515), "Fig. 3b. Trend"),
    ]
    assert links(els) == {("tab", "cap1", "caption"), ("pic", "cap2", "caption")}


def test_label_type_must_match_target():
    els = [
        el("pic", "picture", (50, 100, 400, 300)),
        el("cap", "paragraph", (50, 305, 300, 315), "Table 4: not about the picture"),
    ]
    assert links(els) == set()


def test_distant_or_unlabelled_text_is_not_a_caption():
    els = [
        el("tab", "table", (50, 100, 400, 200)),
        el("far", "paragraph", (50, 400, 300, 410), "Table 1: far away"),
        el("near", "paragraph", (50, 205, 300, 215), "The table shows results."),
    ]
    assert links(els) == set()


def test_parser_caption_is_kept_and_not_duplicated():
    els = [
        el("tab", "table", (50, 100, 400, 200)),
        el("cap", "caption", (50, 205, 300, 215), "Table 1: x"),
    ]
    existing = [ParsedLink("tab", "cap", "caption", "parser")]
    assert links(els, existing) == set()


def test_footnotes_chain_below_table_until_non_marker():
    els = [
        el("tab", "table", (50, 100, 400, 200)),
        el("f1", "paragraph", (50, 205, 300, 213), "* Restated."),
        el("f2", "paragraph", (50, 215, 300, 223), "Source: annual filings"),
        el("p", "paragraph", (50, 226, 300, 240), "Revenue grew in all regions."),
        el("f3", "paragraph", (50, 242, 300, 250), "a) not reached: chain stopped"),
    ]
    assert links(els) == {("tab", "f1", "footnote"), ("tab", "f2", "footnote")}
