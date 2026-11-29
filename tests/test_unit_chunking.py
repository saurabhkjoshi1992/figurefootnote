"""Chunkers: section boundaries, token limits, header repetition, splitting, determinism."""

from __future__ import annotations

import itertools
import uuid

import pytest

from figurefootnote.index.chunking import (
    BuildContent,
    WhitespaceTokenizer,
    chunk_build,
    page_text_reps,
    prose_chunks,
    table_reps,
    visual_reps,
)

pytestmark = pytest.mark.unit
TOK = WhitespaceTokenizer()


def uid(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


P1, P2 = uid(1001), uid(1002)


def el(seq, kind, text, page=P1, page_no=1, layer="body", payload=None, eid=None):
    return {
        "id": eid or uid(seq + 1),
        "seq": seq,
        "kind": kind,
        "text": text,
        "page_id": page,
        "page_no": page_no,
        "content_layer": layer,
        "payload": payload or {},
    }


def pages(*ids):
    return [
        {"id": p, "page_no": i + 1, "raw_text": "", "extraction_status": "ok"}
        for i, p in enumerate(ids)
    ]


def words(n, w="word"):
    return " ".join(f"{w}{i}" for i in range(n))


# -- prose ----------------------------------------------------------------------------------


def test_prose_never_crosses_a_heading_and_carries_the_heading_path():
    content = BuildContent(
        pages(P1),
        [
            el(0, "title", "Annual Report"),
            el(1, "heading", "6 Results"),
            el(2, "paragraph", "Alpha beta."),
            el(3, "heading", "6.1 Machine Translation"),
            el(4, "paragraph", "Gamma delta."),
            el(5, "heading", "7 Conclusion"),
            el(6, "paragraph", "Epsilon."),
        ],
    )
    reps = prose_chunks(content, TOK)
    assert [r.text.split("\n")[0] for r in reps] == [
        "Annual Report › 6 Results",
        "Annual Report › 6 Results › 6.1 Machine Translation",
        "Annual Report › 7 Conclusion",
    ]
    assert "Gamma" not in reps[0].text and "Alpha" not in reps[1].text
    # The heading element is covered by its section's first chunk.
    assert reps[1].element_ids == [uid(4), uid(5)]


def test_prose_respects_budget_with_one_element_overlap():
    els = [el(i, "paragraph", words(40, f"p{i}w")) for i in range(6)]
    reps = prose_chunks(BuildContent(pages(P1), els), TOK, budget=100)
    assert len(reps) > 1
    assert all(TOK.count(r.text) <= 100 for r in reps)
    for a, b in itertools.pairwise(reps):
        assert a.element_ids[-1] == b.element_ids[0]  # overlap of one element
    covered = {e for r in reps for e in r.element_ids}
    assert covered == {e["id"] for e in els}


def test_single_overlong_element_is_split_on_sentences():
    long = " ".join(f"Sentence number {i} has five words." for i in range(60))
    reps = prose_chunks(BuildContent(pages(P1), [el(0, "paragraph", long)]), TOK, budget=50)
    assert len(reps) > 1 and all(TOK.count(r.text) <= 50 for r in reps)
    assert all(r.text.rstrip().endswith(".") for r in reps)  # cut at sentence ends
    assert {tuple(r.element_ids) for r in reps} == {(uid(1),)}


def test_prose_excludes_furniture_linked_captions_and_breaks_at_pages():
    cap = el(2, "paragraph", "Table 1: Results.")  # a caption the parser called text
    content = BuildContent(
        pages(P1, P2),
        [
            el(0, "page_header", "RUNNING HEAD", layer="furniture"),
            el(1, "paragraph", "First page text."),
            cap,
            el(3, "table", "a | b"),
            el(4, "paragraph", "Second page text.", page=P2, page_no=2),
        ],
        links=[{"from_element_id": uid(4), "to_element_id": cap["id"], "relation": "caption"}],
    )
    reps = prose_chunks(content, TOK)
    text = " ".join(r.text for r in reps)
    assert "RUNNING HEAD" not in text and "Table 1" not in text
    assert [r.page_no for r in reps] == [1, 2]


def test_mislabelled_long_heading_is_prose_not_a_path():
    content = BuildContent(
        pages(P1),
        [
            el(0, "heading", "Quarterly revenue rose steadily in North and South while the chart "
                             "below is drawn with vector primitives only and no bitmap."),
            el(1, "paragraph", "Next."),
        ],
    )  # fmt: skip
    reps = prose_chunks(content, TOK)
    assert len(reps) == 1
    assert reps[0].meta["heading_path"] == []
    assert reps[0].text.startswith("Quarterly revenue")


# -- tables ---------------------------------------------------------------------------------


def cell(r, c, text, header=False, rs=1, cs=1):
    return {"r": r, "c": c, "rs": rs, "cs": cs, "text": text, "column_header": header,
            "row_header": False, "row_section": False}  # fmt: skip


def table_el(rows, header_rows=(0,)):
    cells = [
        cell(r, c, t, r in header_rows) for r, row in enumerate(rows) for c, t in enumerate(row)
    ]
    payload = {
        "num_rows": len(rows),
        "num_cols": len(rows[0]),
        "header_rows": list(header_rows),
        "cells": cells,
    }
    return el(0, "table", "", payload=payload, eid=uid(500))


def test_table_rows_repeat_headers_and_keep_units_attached():
    rows = [["Region", "Revenue (USD m)", "Margin (%)"]] + [
        [f"R{i}", f"{i}.5", f"{i}"] for i in range(30)
    ]
    cap = el(1, "caption", "Table 1: Results by region.", eid=uid(501))
    note = el(2, "footnote", "* restated", eid=uid(502))
    reps = table_reps(table_el(rows), [cap], [note], TOK, budget=60)
    assert len(reps) > 1
    for r in reps:
        assert r.text.startswith("Table: Table 1: Results by region.\nNotes: * restated\n")
        assert "Columns: Region | Revenue (USD m) | Margin (%)" in r.text
        assert r.element_ids == [uid(500), uid(501), uid(502)]
        assert TOK.count(r.text) <= 60
    assert "Region: R3; Revenue (USD m): 3.5; Margin (%): 3" in "\n".join(r.text for r in reps)
    ranges = [r.meta["rows"] for r in reps]
    assert ranges[0][0] == 1 and ranges[-1][1] == 30
    assert all(a[1] < b[0] for a, b in itertools.pairwise(ranges))


def test_overlong_row_splits_into_cell_windows_repeating_the_first_cell():
    # NACA TABLE II style: one OCR cell packing hundreds of values.
    rows = [["M", "values"], ["0.50", " ".join(f"{i / 100:.2f}" for i in range(400))]]
    reps = table_reps(table_el(rows), [], [], TOK, budget=80)
    assert len(reps) > 1
    assert all(TOK.count(r.text) <= 80 for r in reps)
    body_lines = [line for r in reps for line in r.text.split("\n")[2:]]
    assert all(line.startswith("M: 0.50; ") for line in body_lines)
    assert all(r.meta["rows"] == [1, 1] for r in reps)


def test_table_without_grid_falls_back_to_text_and_is_still_covered():
    t = el(0, "table", "", payload={"num_rows": 1, "num_cols": 1, "cells": []}, eid=uid(500))
    reps = table_reps(t, [el(1, "caption", "TABLE II", eid=uid(501))], [], TOK)
    assert len(reps) == 1 and reps[0].element_ids[0] == uid(500)
    assert reps[0].text.startswith("Table: TABLE II")


# -- page text and visual -------------------------------------------------------------------


def test_page_text_uses_text_layer_when_parser_gave_nothing_and_covers_empty_pages():
    pg = pages(P1, P2)
    pg[0]["raw_text"] = "legacy   text layer"
    reps = page_text_reps(BuildContent(pg, []), TOK)
    assert [(r.page_no, r.method, r.text) for r in reps] == [
        (1, "pdf_text_layer", "legacy text layer"),
        (2, "empty_page", "(no text on this page)"),
    ]
    assert all(r.element_ids == [] for r in reps)


def test_page_text_keeps_headers_and_splits_long_pages():
    els = [el(0, "page_header", "HEAD", layer="furniture")] + [
        el(i, "paragraph", words(100, f"e{i}w")) for i in range(1, 8)
    ]
    reps = page_text_reps(BuildContent(pages(P1), els), TOK, budget=250)
    assert reps[0].text.startswith("HEAD")
    assert len(reps) > 1 and all(TOK.count(r.text) <= 250 for r in reps)


def test_visual_card_marks_generated_text_and_includes_printed_values():
    pic = el(
        0, "picture", "", payload={"child_texts": [{"text": "96"}, {"text": "Q1"}]}, eid=uid(600)
    )
    cap = el(1, "caption", "Figure 1: Revenue.", eid=uid(601))
    ann = {
        "classification": {"label": "bar_chart"},
        "description": {
            "description": "Bars rise.",
            "labels": ["revenue"],
            "chart": {"chart_type": "bar", "x_axis": {"label": "Quarter", "unit": None},
                      "y_axis": {"label": "Revenue", "unit": "USD m"},
                      "series": [{"name": "North", "points": [
                          {"x": "Q1", "y": 96, "y_text": "96", "value_status": "printed"}]}]},
        },
        "description_model": "m-1",
    }  # fmt: skip
    (rep,) = visual_reps(pic, [cap], ann, TOK)
    assert rep.derived_from_model == "m-1"
    assert "Figure type: bar chart" in rep.text and "Printed text in figure: 96 Q1" in rep.text
    assert "Description (generated by m-1): Bars rise." in rep.text
    assert "Series North: Q1=96 [printed]" in rep.text and "Y axis: Revenue (USD m)" in rep.text
    (plain,) = visual_reps(pic, [cap], None, TOK)
    assert plain.derived_from_model is None and "generated" not in plain.text


def test_chunk_build_is_deterministic_and_counts_tokens():
    rows = [["A", "B"], ["1", "2"]]
    content = BuildContent(
        pages(P1),
        [
            el(0, "heading", "1 Intro"),
            el(1, "paragraph", "Hello world."),
            {**table_el(rows), "seq": 2},
        ],
    )
    a, b = chunk_build(content, TOK), chunk_build(content, TOK)
    assert [(r.kind, r.text, r.element_ids) for r in a] == [
        (r.kind, r.text, r.element_ids) for r in b
    ]
    assert {r.kind for r in a} == {"prose_chunk", "table_rows", "page_text"}
    assert all(r.token_count == TOK.count(r.text) for r in a)


def test_single_overlong_cell_is_split_once_not_repeated():
    long = words(400, "v")
    reps = table_reps(table_el([["H"], [long]]), [], [], TOK, budget=120)
    assert all(TOK.count(r.text) <= 120 for r in reps)
    body = " ".join(line for r in reps for line in r.text.split("\n")[2:])
    assert body.count("v0 ") == 1 and body.count("v399") == 1  # each value exactly once


def test_long_first_cell_is_not_used_as_a_repeated_label():
    rows = [["A", "B", "C"], [words(200, "a"), "b", "c"]]
    reps = table_reps(table_el(rows), [], [], TOK, budget=100)
    assert all(TOK.count(r.text) <= 100 for r in reps)
    assert sum(r.text.count("a0 ") for r in reps) == 1


def test_classifier_label_is_marked_derived():
    pic = el(0, "picture", "", eid=uid(600))
    ann = {"classification": {"label": "line_chart"}, "classification_model": "clf-1"}
    (rep,) = visual_reps(pic, [], ann, TOK)
    assert rep.derived_from_model == "clf-1"
    assert "Figure type (classified by clf-1): line chart" in rep.text


def test_long_caption_is_capped_so_groups_stay_within_budget():
    rows = [["A", "B"]] + [[f"r{i}", str(i)] for i in range(40)]
    cap = el(1, "caption", words(400, "c"), eid=uid(501))
    reps = table_reps(table_el(rows), [cap], [], TOK, budget=300)
    assert all(TOK.count(r.text) <= 300 for r in reps)
    assert reps[0].element_ids[1] == uid(501)  # the caption is still covered


# -- stage 5: index self-retrieval outcome (found while ingesting NACA TN 708) ----------------


def test_self_retrieval_outcome_sibling_ties_and_real_misses():
    from figurefootnote.index.builder import NEAR_TIE, self_retrieval_outcome

    top = [{"id": 2, "d": 0.10}, {"id": 3, "d": 0.11}, {"id": 4, "d": 0.12}]
    assert self_retrieval_outcome(3, 0.11, top, {}) == "hit"
    assert self_retrieval_outcome(9, 0.12 + NEAR_TIE / 2, top, {}) == "near_tie"
    table = {9: ["T"], 2: ["T"], 3: ["T", "cap"], 4: ["T"]}  # row groups of one table
    assert self_retrieval_outcome(9, 0.30, top, table) == "sibling_tie"
    mixed = {9: ["T"], 2: ["T"], 3: ["other"], 4: ["T"]}  # an unrelated chunk ranks above
    assert self_retrieval_outcome(9, 0.30, top, mixed) == "miss"
    assert self_retrieval_outcome(9, 0.30, top, {9: [], 2: ["T"]}) == "miss"  # no evidence
