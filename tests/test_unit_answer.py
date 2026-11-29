"""Stage 3: answer schema, deterministic citation validation, statuses, the fake provider."""

from __future__ import annotations

import pytest

from figurefootnote.answer.contract import AnswerRequest, EvidenceItem, Repair, parse_output
from figurefootnote.answer.providers import FakeAnswerProvider
from figurefootnote.answer.validate import markers_in, normalise, validate
from figurefootnote.providers.base import CallBudget, ProviderError

pytestmark = pytest.mark.unit


def item(i, text, kind="passage", derived=None, image=None):
    return EvidenceItem(f"E{i}", kind, "report", "Report", 1, text, derived=derived, image=image)


EVIDENCE = [
    item(1, "Table 1: Headcount by region\nRegion | Headcount\nEast | 41\nWest | 37", "table"),
    item(2, "Figure 1: Quarterly revenue by region, USD m", "figure",
         derived="Bar chart. North Q4 = 110 (estimated); Q2 printed 1,204.", image=b"png"),
    item(3, "Revenue grew – strongly – in 2023."),
]  # fmt: skip


def out(answer, claims, status="answered", missing=None):
    return {"status": status, "answer": answer, "claims": claims, "missing": missing}


def claim(text, cites, quotes=()):
    return {"text": text, "citations": list(cites),
            "quotes": [{"evidence": e, "quote": q} for e, q in quotes]}  # fmt: skip


def test_schema_is_strict():
    ok = out("x [E1]", [claim("x", ["E1"])])
    assert parse_output(ok)["status"] == "answered"
    for bad in (
        {**ok, "extra": 1},
        {k: v for k, v in ok.items() if k != "missing"},
        {**ok, "status": "maybe"},
        "not json",
    ):
        with pytest.raises(ProviderError) as e:
            parse_output(bad)
        assert e.value.kind == "invalid_output"


def test_normalisation_and_grouped_markers():
    assert normalise("  Revenue GREW – “strongly” ") == 'revenue grew - "strongly"'
    assert markers_in("a [E1] b [E2, E3] c [ E4 ] d E5") == ["E1", "E2", "E3", "E4"]


def test_valid_answer_with_verified_quote_and_supported_number():
    o = out("East has 41 people [E1].",
            [claim("East has 41 people.", ["E1"], [("E1", "east | 41")])])  # fmt: skip
    r = validate(o, EVIDENCE)
    assert r["status"] == "answered" and not r["hard_errors"] and not r["warnings"]
    [c] = r["claims"][0]["citations"]
    assert (c["quote_status"], c["numbers_supported"], c["derived"]) == ("verified", True, False)
    assert r["counts"]["quotes_verified"] == 1 and r["counts"]["numbers_supported"] == 1


def test_unsupplied_ids_are_hard_errors_everywhere():
    o = out("x [E9] y [E1]", [claim("x", ["E7"], [("E8", "q")])])
    r = validate(o, EVIDENCE)
    assert r["status"] == "citation_failed"
    joined = " ".join(r["hard_errors"])
    assert "E9" in joined and "E7" in joined and "E8" in joined
    assert r["counts"]["citations"] == 1 and r["counts"]["valid_citations"] == 0


def test_coverage_rules_for_answered():
    r = validate(out("text without markers", [claim("x", [])]), EVIDENCE)
    assert r["status"] == "citation_failed"
    assert any("no citation" in e for e in r["hard_errors"])
    assert any("no [E#]" in e for e in r["hard_errors"])
    assert validate(out("x [E1]", []), EVIDENCE)["status"] == "citation_failed"


def test_insufficient_evidence_needs_no_citations():
    r = validate(out("", [], status="insufficient_evidence", missing="EN-RO BLEU"), EVIDENCE)
    assert r["status"] == "insufficient_evidence" and not r["hard_errors"]


def test_unverified_quote_and_unsupported_number_are_warnings():
    o = out("East has 42 [E1].", [claim("East has 42.", ["E1"], [("E1", "East has 42")])])
    r = validate(o, EVIDENCE)
    assert r["status"] == "answered_with_warnings" and not r["hard_errors"]
    assert any("not in its text" in w for w in r["warnings"])
    assert any("42" in w and "not found" in w for w in r["warnings"])


def test_text_item_without_quote_warns_but_visual_item_does_not():
    r = validate(out("Revenue grew [E3].", [claim("Revenue grew.", ["E3"])]), EVIDENCE)
    assert r["status"] == "answered_with_warnings"
    r = validate(out("Revenue by region [E2].", [claim("Revenue by region.", ["E2"])]), EVIDENCE)
    assert r["status"] == "answered" and r["claims"][0]["citations"][0]["visual"] is True


def test_quote_or_numbers_only_in_the_derived_note_mark_the_citation_derived():
    o = out("North Q4 was about 110 [E2].",
            [claim("North Q4 was about 110.", ["E2"], [("E2", "North Q4 = 110")])])  # fmt: skip
    c = validate(o, EVIDENCE)["claims"][0]["citations"][0]
    assert c["quote_status"] == "verified_derived" and c["derived"] is True
    o = out("Q2 was 1,204 [E2].", [claim("Q2 was 1,204.", ["E2"])])
    c = validate(o, EVIDENCE)["claims"][0]["citations"][0]
    assert c["derived"] is True and c["numbers_supported"] is True


def test_dash_and_case_insensitive_quote_matching_and_markers_not_counted_as_numbers():
    o = out(
        "Revenue grew [E3].",
        [claim("Revenue grew strongly [E3].", ["E3"], [("E3", "REVENUE grew - strongly")])],
    )
    r = validate(o, EVIDENCE)
    assert r["status"] == "answered", r  # the 3 in [E3] is not a claimed number


def test_quoted_item_counts_as_cited():
    o = out("East 41 [E1].", [claim("East 41.", [], [("E1", "East | 41")])])
    assert validate(o, EVIDENCE)["status"] == "answered"


def test_fake_provider_modes_and_budget():
    req = AnswerRequest("q", EVIDENCE)
    ok = FakeAnswerProvider().answer(req, CallBudget(5))
    assert validate(ok.output, EVIDENCE)["status"] == "answered"
    assert ok.output["claims"][0]["quotes"][0]["quote"] == "Table 1: Headcount by region"

    once = FakeAnswerProvider("invalid_once")
    first = once.answer(req, CallBudget(5))
    assert validate(first.output, EVIDENCE)["status"] == "citation_failed"
    second = once.answer(req, CallBudget(5), Repair(first.raw, ["E99 not supplied"]))
    assert validate(second.output, EVIDENCE)["status"] == "answered"

    assert FakeAnswerProvider("refuse").answer(req, CallBudget(1)).output["status"] == (
        "insufficient_evidence"
    )
    with pytest.raises(ProviderError) as e:
        FakeAnswerProvider().answer(req, CallBudget(0))
    assert e.value.kind == "budget"
    with pytest.raises(ValueError):
        FakeAnswerProvider("nope")


# -- packing rules --------------------------------------------------------------------------


def test_suspect_table_rule():
    from figurefootnote.answer.package import suspect_table

    assert suspect_table({"num_rows": 2, "cells": []}, "") == "2 grid row(s)"
    dense = {"num_rows": 5, "cells": [{"text": " ".join(str(i) for i in range(45))}]}
    assert suspect_table(dense, "") == "a cell with more than 40 numbers"
    assert (
        suspect_table({"num_rows": 5, "cells": []}, "N | 1.0 · 1020") == "a flattened superscript"
    )
    assert suspect_table({"num_rows": 5, "cells": [{"text": "East"}]}, "East | 1,110") is None


def test_images_are_capped_on_the_longest_side():
    import io

    from PIL import Image

    from figurefootnote.answer.package import _png_capped

    buf = io.BytesIO()
    Image.new("RGB", (3000, 1000), "white").save(buf, format="PNG")
    out = _png_capped(buf.getvalue(), 1600)
    with Image.open(io.BytesIO(out)) as im:
        assert im.size == (1600, 533)
    small = io.BytesIO()
    Image.new("RGB", (100, 50)).save(small, format="PNG")
    assert _png_capped(small.getvalue(), 1600) == small.getvalue()  # untouched


# -- OpenAI answerer over a mock transport ---------------------------------------------------


def _openai(handler, **kw):
    import httpx

    from figurefootnote.answer.providers import OpenAIAnswerProvider

    return OpenAIAnswerProvider(
        "sk-test-SECRET", "gpt-test", client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kw,
    )  # fmt: skip


def _reply(content, model="gpt-test-2026", refusal=None):
    import httpx

    return httpx.Response(200, json={
        "model": model,
        "choices": [{"message": {"content": content, "refusal": refusal},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
    })  # fmt: skip


GOOD_ANSWER = (
    '{"status": "answered", "answer": "East: 41 [E1].\\u0000", "claims": [{"text": "East 41",'
    ' "citations": ["E1"], "quotes": [{"evidence": "E1", "quote": "East | 41"}]}],'
    ' "missing": null}'
)


def test_openai_answer_request_shape_with_images_and_success():
    import json as _json

    seen = []

    def handler(request):
        seen.append(_json.loads(request.content))
        assert request.headers["authorization"] == "Bearer sk-test-SECRET"
        return _reply(GOOD_ANSWER)

    p = _openai(handler, price_input_per_mtok=1.0, price_output_per_mtok=10.0)
    budget = CallBudget(5)
    r = p.answer(AnswerRequest("East headcount?", EVIDENCE), budget)
    body = seen[0]
    assert body["model"] == "gpt-test" and body["reasoning_effort"] == "medium"
    assert body["response_format"]["json_schema"]["strict"] is True
    content = body["messages"][1]["content"]
    texts = " ".join(c["text"] for c in content if c["type"] == "text")
    assert (
        '<evidence id="E1" kind="table"' in texts and "untrusted" in body["messages"][0]["content"]
    )
    assert '<derived_note for="E2"' in texts
    images = [c for c in content if c["type"] == "image_url"]
    assert len(images) == 1 and images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert r.output["answer"] == "East: 41 [E1]."  # NUL stripped
    assert (r.attempts, r.model_reported, budget.calls) == (1, "gpt-test-2026", 1)
    assert r.cost_estimate == pytest.approx((1000 * 1.0 + 100 * 10.0) / 1e6)
    assert "SECRET" not in repr(p.chat)


def test_openai_retries_count_against_the_budget_and_budget_mid_call(monkeypatch):
    import httpx

    monkeypatch.setattr("figurefootnote.providers.http_json.time.sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "0"}) if len(calls) < 3 else _reply(
            GOOD_ANSWER)  # fmt: skip

    budget = CallBudget(5)
    r = _openai(handler).answer(AnswerRequest("q", EVIDENCE), budget)
    assert r.attempts == 3 and budget.calls == 3

    calls.clear()
    with pytest.raises(ProviderError) as e:
        _openai(handler).answer(AnswerRequest("q", EVIDENCE), CallBudget(2))
    assert e.value.kind == "budget" and e.value.attempts == 2


def test_openai_refusal_invalid_output_and_image_capability_fallback():
    import httpx

    with pytest.raises(ProviderError) as e:
        _openai(lambda r: _reply(None, refusal="no")).answer(AnswerRequest("q", EVIDENCE),
                                                             CallBudget(5))  # fmt: skip
    assert e.value.kind == "refusal"
    with pytest.raises(ProviderError) as e:
        _openai(lambda r: _reply('{"status": "answered"}')).answer(
            AnswerRequest("q", EVIDENCE), CallBudget(5))  # fmt: skip
    assert e.value.kind == "invalid_output" and e.value.attempts == 1

    bodies = []

    def handler(request):
        import json as _json

        bodies.append(_json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(400, text="this model does not support image input")
        return _reply(GOOD_ANSWER)

    budget = CallBudget(5)
    r = _openai(handler).answer(AnswerRequest("q", EVIDENCE), budget)
    assert r.images_dropped is True and r.attempts == 2 and budget.calls == 2
    assert not any(c["type"] == "image_url" for c in bodies[1]["messages"][1]["content"])


def test_openai_repair_request_carries_errors_and_previous_output():
    import json as _json

    seen = []

    def handler(request):
        seen.append(_json.loads(request.content))
        return _reply(GOOD_ANSWER)

    _openai(handler).answer(
        AnswerRequest("q", EVIDENCE),
        CallBudget(5),
        Repair('{"prev": 1}', ["claim 1 cites E9, which was not supplied"]),
    )
    msgs = seen[0]["messages"]
    assert msgs[2] == {"role": "assistant", "content": '{"prev": 1}'}
    assert "E9" in msgs[3]["content"] and "E1, E2, E3" in msgs[3]["content"]


def test_answer_provider_from_settings():
    from figurefootnote.answer.providers import OpenAIAnswerProvider, answer_provider_from_settings
    from figurefootnote.config import Settings

    base = Settings(_env_file=None)
    assert answer_provider_from_settings(base) is None
    with pytest.raises(ValueError, match="needs FF_ANSWER_MODEL"):
        answer_provider_from_settings(base.model_copy(update={"answer_provider": "openai"}))
    with pytest.raises(ValueError, match="not implemented"):
        answer_provider_from_settings(base.model_copy(update={"answer_provider": "ollama"}))
    p = answer_provider_from_settings(
        base.model_copy(update={"answer_provider": "openai", "answer_model": "gpt-x"})
    )
    assert isinstance(p, OpenAIAnswerProvider) and p.model == "gpt-x"


# -- answer evaluation ----------------------------------------------------------------------


def test_key_fact_matching_numbers_text_formulas_and_alternatives():
    from figurefootnote.answer.evaluation import fact_present

    assert fact_present("East has 1,110 people [E1].", "1110")
    assert not fact_present("East has 1,110 people [E1].", "1")  # marker digits do not count
    assert fact_present("Adam with β1 = 0.9 and β2 = 0.98", "0.98")
    assert not fact_present("β2 = 0.98", "0.9")
    assert fact_present("Inspector: Field Team B.", "field team B")
    assert fact_present("O(n²·d) for self-attention", "n2d")
    assert fact_present("γ = (n + 2)/n", ["(n+2)/n", "1+2/n"])
    assert fact_present("about 4.5M sentence pairs", ["million", "4.5m"])
    assert not fact_present("", "x")


def test_score_and_aggregate_rates():
    from figurefootnote.answer.evaluation import aggregate, score

    def ans(status, text, cited=True, valid=1):
        ev = [{"id": "E1", "kind": "table", "document_key": "report", "page_no": 1,
               "bbox": [0, 0, 100, 100]}]  # fmt: skip
        counts = {"citations": 1, "valid_citations": valid, "quotes": 1, "quotes_verified": 1,
                  "claims_with_numbers": 1, "numbers_supported": 1}  # fmt: skip
        return {"id": "a", "status": status, "answer_text": text, "attempts": 1,
                "latency_ms": 10, "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "evidence": ev, "citations": [{"marker": "E1"}] if cited else [],
                "validation": {"requests": [{"counts": counts}], "counts": counts}}  # fmt: skip

    gold = [{"document": "report", "page": 1, "bbox": [10, 10, 50, 50], "kind": "table"}]
    q = {"id": "q", "question": "?", "gold": gold, "key_facts": ["1110"]}
    u = {"id": "u", "question": "?", "gold": [], "key_facts": [], "answerable": False}
    rows = [
        score(q, ans("answered", "1,110 [E1]")),
        score(q, ans("answered_with_warnings", "1,111 [E1]")),
        score(q, ans("insufficient_evidence", "", cited=False)),
        score(u, ans("insufficient_evidence", "", cited=False)),
        score(u, ans("answered", "made up [E1]")),
    ]
    m = aggregate(rows)
    assert m["key_fact_accuracy"] == {"n": 3, "k": 1, "rate": 0.3333}
    assert m["gold_cited_region"]["rate"] == 1.0 and m["gold_cited_region"]["n"] == 2
    assert m["abstention_unanswerable"] == {"n": 2, "k": 1, "rate": 0.5}
    assert m["false_abstention_answerable"]["k"] == 1
    assert m["status"]["insufficient_evidence"] == 2


# -- review fixes: the prose is checked too, markers, short quotes, ranges -------------------


def test_answer_prose_numbers_and_uncited_sentences_are_flagged():
    # The reviewer's case: the claims are fine, the prose users read is not.
    o = out("East has 52 people [E1]. It was founded in 1850 by aliens.",
            [claim("East has 41 people", ["E1"], [("E1", "East | 41")])])  # fmt: skip
    r = validate(o, EVIDENCE)
    assert r["status"] == "answered_with_warnings"
    joined = " ".join(r["warnings"])
    assert "sentence 1: number(s) 52 not in its cited evidence" in joined
    assert "sentence 2 has numbers but no citation" in joined
    assert r["counts"]["sentences"] == 2 and r["counts"]["sentences_cited"] == 1

    o = out(
        "Revenue grew strongly in 2023 [E3]. Nothing else is known here at all.",
        [claim("Revenue grew strongly in 2023", ["E3"], [("E3", "revenue grew - strongly")])],
    )
    r = validate(o, EVIDENCE)
    assert any("sentence 2 has no citation" in w for w in r["warnings"])


def test_prose_marker_that_no_claim_cites_is_a_warning():
    o = out("East 41 [E1][E3].", [claim("East 41", ["E1"], [("E1", "East | 41")])])
    assert any("answer cites E3, but no claim cites it" in w
               for w in validate(o, EVIDENCE)["warnings"])  # fmt: skip


def test_malformed_markers_are_hard_errors():
    for bad in ("[E1 E99]", "[E1-E3]", "[E1–E3]", "[see E1]"):
        o = out(f"East 41 {bad}.", [claim("East 41", ["E1"], [("E1", "East | 41")])])
        r = validate(o, EVIDENCE)
        assert r["status"] == "citation_failed", bad
        assert any("malformed citation marker" in e for e in r["hard_errors"])
    assert markers_in("[E1, E2] and [E3; E4]") == ["E1", "E2", "E3", "E4"]


def test_short_quotes_prove_nothing():
    o = out("Revenue grew [E3].", [claim("Revenue grew", ["E3"], [("E3", "the")])])
    r = validate(o, EVIDENCE)
    c = r["claims"][0]["citations"][0]
    assert c["quote_status"] == "unverified" and r["counts"]["quotes_verified"] == 0
    assert any("too short to verify" in w for w in r["warnings"])
    o = out("East 41 [E1].", [claim("East 41", ["E1"], [("E1", "East | 41")])])
    assert validate(o, EVIDENCE)["claims"][0]["citations"][0]["quote_status"] == "verified"


def test_digit_ranges_are_not_negative_numbers():
    from figurefootnote.answer.validate import numbers_of

    assert numbers_of("Revenue 1990-1995 [E2]") == {1990.0, 1995.0}
    ev = [item(1, "Revenue rose from 1990 to 1995.")]
    o = out(
        "Revenue rose in 1990-1995 [E1].",
        [claim("Revenue rose in 1990-1995", ["E1"], [("E1", "revenue rose from 1990")])],
    )
    assert validate(o, ev)["status"] == "answered"


def test_openai_non_json_200_is_a_transport_error():
    import httpx

    with pytest.raises(ProviderError) as e:
        _openai(lambda r: httpx.Response(200, text="<html>proxy</html>")).answer(
            AnswerRequest("q", EVIDENCE), CallBudget(1))  # fmt: skip
    assert e.value.kind == "transport" and "non-JSON" in str(e.value)


# -- stage 5: validate-v3 (elided quotes) and the content-only evidence key -----------------


def test_elided_quotes_are_checked_fragment_by_fragment():
    from figurefootnote.answer.validate import VALIDATOR_VERSION, quote_status

    assert VALIDATOR_VERSION == "validate-v4"
    meaning = normalise("The model was accurate on the test set.")
    assert quote_status("the model was ... not ... accurate", meaning, "") == "unverified"
    t = normalise("We linearly project the queries, keys and values h times. Then we perform "
                  "the attention function in parallel.")  # fmt: skip
    assert quote_status("linearly project the queries … perform the attention function", t, "") == (
        "verified"
    )
    assert quote_status("linearly project the queries ... perform the attention function", t,
                        "") == "verified"  # fmt: skip
    assert quote_status("linearly project the queries … an invented continuation", t, "") == (
        "unverified"
    )
    assert quote_status("a … the … of", t, "") == "too_short"
    assert quote_status("project the queries … North Q4 = 110", t, normalise("North Q4 = 110")) == (
        "verified_derived"
    )


def test_the_evidence_key_ignores_database_ids():
    from figurefootnote.answer.package import CONTENT_KEYS, content_view

    rec = [{"id": "E1", "kind": "table", "document_key": "r", "page_no": 1, "bbox": [1, 2, 3, 4],
            "text_sha256": "t", "build_id": "b1", "index_version_id": "i1", "document_id": "d1",
            "element_ids": ["e1"], "region_url": "/x?build=b1", "image_artifact_id": "a1",
            "image_sha256": "s"}]  # fmt: skip
    other = [
        dict(
            rec[0],
            build_id="b2",
            index_version_id="i2",
            document_id="d2",
            element_ids=["e2"],
            region_url="/x?build=b2",
            image_artifact_id="a2",
        )
    ]
    assert content_view(rec) == content_view(other)
    assert not {"build_id", "element_ids", "image_artifact_id"} & set(CONTENT_KEYS)
    assert content_view(rec) != content_view([dict(rec[0], image_sha256="other")])


def test_scientific_notation_and_false_premise_scoring():
    from figurefootnote.answer.evaluation import aggregate, fact_present, score

    for good in ("weight decay 0.0001", "1e-4", "1 × 10^-4", "1x10^-4", "10⁻⁴", "10^-4"):
        assert fact_present(good, "0.0001"), good
    for bad in ("0.001 over 104 epochs", "the rate 1.04", "weight decay 1e4"):
        assert not fact_present(bad, "0.0001"), bad

    def ans(status, text):
        return {"id": "a", "status": status, "answer_text": text, "attempts": 1, "latency_ms": 1,
                "usage": {}, "evidence": [], "citations": [], "validation": {}}  # fmt: skip

    fp = {"id": "h", "question": "?", "gold": [], "key_facts": ["CIFAR"], "answerable": False,
          "false_premise": True}  # fmt: skip
    plain = {"id": "u", "question": "?", "gold": [], "key_facts": [], "answerable": False}
    rows = [score(fp, ans("insufficient_evidence", "")),
            score(fp, ans("answered", "The 1202-layer net was only trained on CIFAR-10 [E1].")),
            score(fp, ans("answered", "It reaches 3.1% top-5 error [E1].")),
            score(plain, ans("insufficient_evidence", ""))]  # fmt: skip
    m = aggregate(rows)
    assert m["false_premise_handled"] == {"n": 3, "k": 2, "rate": 0.6667}
    assert m["abstention_unanswerable"] == {"n": 1, "k": 1, "rate": 1.0}  # premise ones apart
