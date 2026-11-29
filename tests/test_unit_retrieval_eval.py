"""RRF, grouping by evidence, and the evaluation matching/metrics (no services)."""

from __future__ import annotations

import json
import uuid

import pytest

from figurefootnote import evaluation as ev
from figurefootnote.retrieval import group, group_key, rrf

pytestmark = pytest.mark.unit


def test_rrf_sums_reciprocal_ranks_and_breaks_ties_deterministically():
    fused = rrf({"lexical": [1, 2, 3], "dense": [3, 1, 4]}, k=60)
    scores = {f.rep_id: f.score for f in fused}
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert [f.rep_id for f in fused][:2] == [1, 3]  # 1/61+1/62 > 1/61+1/63
    assert fused[0].ranks == {"lexical": 1, "dense": 2}
    assert rrf({"a": [7, 8], "b": [8, 7]})[0].rep_id == 7  # equal score: best single rank, then id


def _rep(rid, kind, els, page="p1"):
    return {"id": rid, "kind": kind, "element_ids": els, "page_id": page}


def test_grouping_merges_table_row_groups_and_maps_page_hits_to_pages():
    t, f = uuid.uuid4(), uuid.uuid4()
    reps = {
        1: _rep(1, "table_rows", [t]),
        2: _rep(2, "table_rows", [t]),
        3: _rep(3, "visual", [f]),
        4: _rep(4, "page_text", [t, f], page="p9"),
        5: _rep(5, "prose_chunk", [uuid.UUID(int=5), uuid.UUID(int=6)]),
    }
    groups = group(rrf({"lexical": [2, 4, 1, 3, 5]}), reps)
    keys = [g["key"] for g in groups]
    assert keys[0] == ("table", t) and len(groups[0]["reps"]) == 2
    assert ("page", "p9") in keys and ("figure", f) in keys
    assert group_key(reps[5]) == ("passage", (uuid.UUID(int=5), uuid.UUID(int=6)))
    assert len(groups) == 4
    assert groups[0]["score"] == pytest.approx(1 / 61)  # best rep, not the sum


def test_region_matching_uses_containment_and_never_credits_whole_pages():
    gold = {"document": "d", "page": 3, "bbox": [100, 100, 200, 200]}
    res = {"document_key": "d", "page_no": 3, "kind": "table", "bbox": [90, 90, 300, 300]}
    assert ev.matches(res, gold, "region")  # result contains gold
    assert ev.matches({**res, "bbox": [120, 120, 150, 150]}, gold, "region")  # gold contains it
    assert not ev.matches({**res, "bbox": [190, 190, 400, 400]}, gold, "region")  # small overlap
    page_res = {**res, "kind": "page", "bbox": [0, 0, 600, 800]}
    assert ev.matches(page_res, gold, "page") and not ev.matches(page_res, gold, "region")
    assert not ev.matches({**res, "page_no": 4}, gold, "page")
    assert ev.matches(page_res, {"document": "d", "page": 3}, "region")  # no bbox: page = region


def test_metrics_recall_mrr_ndcg():
    gold = [{"document": "d", "page": 2}]
    results = [
        {"document_key": "d", "page_no": p, "kind": "passage", "bbox": [0, 0, 1, 1]}
        for p in (5, 2, 2)
    ]
    m = ev.score_question(results, gold)
    assert m["page_recall@1"] == 0.0 and m["page_recall@5"] == 1.0
    assert m["page_mrr@10"] == pytest.approx(0.5)
    assert m["page_ndcg@10"] == pytest.approx(1 / 1.5849625007)  # credited once, at rank 2
    assert ev.score_question([], gold)["page_recall@20"] == 0.0


def test_held_out_split_is_refused_unless_allowed(tmp_path):
    p = tmp_path / "d.jsonl"
    rows = [
        {"id": "a", "question": "q", "gold": [], "split": "dev"},
        {"id": "b", "question": "q", "gold": [], "split": "held_out"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(PermissionError, match="stage 5"):
        ev.load_dataset(p)
    items, digest = ev.load_dataset(p, allow_held_out=True)
    assert len(items) == 2 and len(digest) == 64


def test_aggregate_breaks_down_by_kind():
    per = [
        {"gold_kind": "table", "metrics": {"region_recall@1": 1.0, "region_first_rank": 1}},
        {"gold_kind": "figure", "metrics": {"region_recall@1": 0.0, "region_first_rank": None}},
    ]
    agg = ev.aggregate(per)
    assert agg["overall"] == {"n": 2, "region_recall@1": 0.5}
    assert agg["by_kind"]["table"]["region_recall@1"] == 1.0


def test_results_without_a_region_never_match_at_region_level():
    gold = {"document": "d", "page": 3, "bbox": [100, 100, 200, 200]}
    res = {"document_key": "d", "page_no": 3, "kind": "table", "bbox": None}
    assert ev.matches(res, gold, "page") and not ev.matches(res, gold, "region")


def test_reversed_gold_bbox_is_rejected(tmp_path):
    p = tmp_path / "d.jsonl"
    row = {
        "id": "a",
        "question": "q",
        "gold": [{"document": "d", "page": 1, "bbox": [200, 100, 100, 200]}],
    }
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="gold bbox"):
        ev.load_dataset(p)


# -- stage 3: answer storage helpers --------------------------------------------------------


def test_question_normalisation_and_canonical_json_hash():
    from figurefootnote.answer.repository import json_sha256, normalise_question, question_sha256

    assert normalise_question("  What   IS\tthe East\nheadcount? ") == "what is the east headcount?"
    assert question_sha256("What is X?") == question_sha256("what  is x?")
    assert json_sha256({"b": 1, "a": [1, 2]}) == json_sha256({"a": [1, 2], "b": 1})
    assert json_sha256({"a": 1}) != json_sha256({"a": 2})
