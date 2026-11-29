"""Describer contract, OpenAI adapter over a mock transport, provenance, secrets."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from figurefootnote.config import Settings
from figurefootnote.enrich.describer import (
    CallBudget,
    DescriberError,
    FigureContext,
    OpenAIDescriber,
    describer_from_settings,
    validate_output,
)
from figurefootnote.enrich.provenance import verify_chart

pytestmark = pytest.mark.unit

GOOD = {
    "labels": ["bar chart"],
    "description": "Bars.",
    "chart": {
        "chart_type": "bar",
        "x_axis": {"label": "Quarter", "unit": None},
        "y_axis": {"label": "Revenue", "unit": "USD m"},
        "series": [
            {"name": "North", "points": [
                {"x": "Q1", "y": 96, "y_text": "96", "value_status": "printed"},
                {"x": "Q2", "y": 1204, "y_text": "1,204", "value_status": "printed"},
                {"x": "Q3", "y": 103.2, "y_text": None, "value_status": "printed"},
                {"x": "Q4", "y": 110, "y_text": None, "value_status": "estimated"},
            ]},
        ],
    },
}  # fmt: skip
CTX = FigureContext(page_no=2, caption="Figure 1", printed_text=["96", "1204"])


def completion(content, model="m-2026-01-01"):
    return {
        "model": model,
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def describer(handler, **kw):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAIDescriber("sk-test-SECRET", "m-2026-01-01", client=client, **kw)


def test_schema_rejects_extra_or_missing_fields():
    assert validate_output(GOOD)["chart"]["series"][0]["name"] == "North"
    with pytest.raises(ValueError):
        validate_output({**GOOD, "extra": 1})
    with pytest.raises(ValueError):
        validate_output({"labels": [], "description": "x"})
    with pytest.raises(ValueError):
        validate_output("not json")


def test_printed_values_not_in_the_figure_are_downgraded():
    out, stats = verify_chart(GOOD, ["96", "Revenue 1204", "Q1"])
    pts = out["chart"]["series"][0]["points"]
    assert [p["value_status"] for p in pts] == ["printed", "printed", "estimated", "estimated"]
    assert pts[2]["downgraded_from"] == "printed" and "downgraded_from" not in pts[3]
    assert stats == {"printed_claimed": 3, "printed_verified": 2, "downgraded": 1}
    assert out["provenance"] == stats
    assert GOOD["chart"]["series"][0]["points"][2]["value_status"] == "printed"  # input untouched


def test_openai_request_shape_and_success():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json=completion(json.dumps(GOOD)))

    budget = CallBudget(5)
    res = describer(handler, price_input_per_mtok=1.0, price_output_per_mtok=2.0).describe(
        b"\x89PNG", CTX, budget
    )
    body = seen["body"]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert "Caption: Figure 1" in body["messages"][1]["content"][0]["text"]
    assert body["reasoning_effort"] == "low"
    assert seen["auth"] == "Bearer sk-test-SECRET"
    assert res.attempts == 1 and budget.calls == 1
    assert res.usage["prompt_tokens"] == 100 and res.usage["model_reported"] == "m-2026-01-01"
    assert res.cost_estimate == pytest.approx((100 * 1.0 + 20 * 2.0) / 1e6)


def test_invalid_output_is_retried_once_then_fails():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(
            200, json=completion("{bad json" if len(calls) == 1 else json.dumps(GOOD))
        )

    res = describer(handler).describe(b"x", CTX, CallBudget(5))
    assert res.attempts == 2 and len(calls) == 2

    always_bad = describer(lambda req: httpx.Response(200, json=completion("{}")))
    with pytest.raises(DescriberError) as e:
        always_bad.describe(b"x", CTX, CallBudget(5))
    assert e.value.kind == "invalid_output" and e.value.attempts == 2
    assert e.value.usage["prompt_tokens"] == 200


def test_transport_retries_count_against_the_budget(monkeypatch):
    monkeypatch.setattr("figurefootnote.enrich.describer.time.sleep", lambda s: None)
    statuses = iter([429, 503, 200])

    def handler(req):
        code = next(statuses)
        return httpx.Response(code, json=completion(json.dumps(GOOD)) if code == 200 else {})

    budget = CallBudget(10)
    res = describer(handler).describe(b"x", CTX, budget)
    assert res.attempts == 3 and budget.calls == 3

    tight = CallBudget(1)
    with pytest.raises(DescriberError) as e:
        describer(lambda r: httpx.Response(500)).describe(b"x", CTX, tight)
    assert e.value.kind == "budget" and tight.calls == 1


def test_client_errors_and_image_rejection():
    with pytest.raises(DescriberError) as e:
        describer(lambda r: httpx.Response(401, text="bad key")).describe(b"x", CTX, CallBudget(5))
    assert e.value.kind == "transport" and e.value.attempts == 1
    reject = describer(
        lambda r: httpx.Response(400, text="this model does not support image input")
    )
    with pytest.raises(DescriberError) as e:
        reject.describe(b"x", CTX, CallBudget(5))
    assert e.value.kind == "capability"


def test_secret_never_appears_in_repr_errors_or_logs(caplog):
    caplog.set_level(logging.DEBUG)
    s = Settings(openai_api_key="sk-test-SECRET", vlm_provider="openai", vlm_model="m")
    assert "SECRET" not in repr(s) and "SECRET" not in str(s.model_dump())
    d = describer_from_settings(s, client=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(401, text="invalid key"))))  # fmt: skip
    with pytest.raises(DescriberError) as e:
        d.describe(b"x", CTX, CallBudget(2))
    assert "SECRET" not in str(e.value) and "SECRET" not in repr(d.__dict__.get("model"))
    assert "SECRET" not in caplog.text


def test_describer_from_settings():
    assert describer_from_settings(Settings(vlm_provider=None)) is None
    with pytest.raises(ValueError, match="FF_VLM_MODEL"):
        describer_from_settings(Settings(vlm_provider="openai", vlm_model=None))
    with pytest.raises(ValueError, match="not implemented"):
        describer_from_settings(Settings(vlm_provider="gemini", vlm_model="x"))


def test_nul_characters_are_stripped_from_model_output():
    # A real NACA chart description contained "\u0000"; Postgres jsonb rejects it.
    bad = {**GOOD, "description": "values of 1000\u0000 R", "labels": ["a\u0000b"]}
    out = validate_output(json.dumps(bad))
    assert out["description"] == "values of 1000 R" and out["labels"] == ["ab"]


def test_printed_value_must_itself_be_printed_and_agree_with_its_text():
    chart = {**GOOD, "chart": {**GOOD["chart"], "series": [{"name": "s", "points": [
        {"x": "a", "y": 45, "y_text": "2019: 45", "value_status": "printed"},
        {"x": "b", "y": 50, "y_text": "96", "value_status": "printed"},
        {"x": "c", "y": None, "y_text": "96", "value_status": "printed"},
    ]}]}}  # fmt: skip
    out, stats = verify_chart(chart, ["2019", "96"])
    assert [p["value_status"] for p in out["chart"]["series"][0]["points"]] == [
        "estimated", "estimated", "printed",
    ]  # fmt: skip
    assert stats["downgraded"] == 2


def test_budget_exhausted_on_retry_keeps_usage_and_attempts():
    d = describer(
        lambda r: httpx.Response(200, json=completion("{bad")),
        price_input_per_mtok=1.0, price_output_per_mtok=1.0,
    )  # fmt: skip
    budget = CallBudget(1)
    with pytest.raises(DescriberError) as e:
        d.describe(b"x", CTX, budget)
    assert e.value.kind == "budget" and e.value.attempts == 1
    assert e.value.usage["prompt_tokens"] == 100 and "previous answer invalid" in str(e.value)
    assert budget.cost == pytest.approx(120 / 1e6)


def test_printed_without_its_text_is_downgraded_even_if_y_equals_a_tick():
    chart = {**GOOD, "chart": {**GOOD["chart"], "series": [{"name": "s", "points": [
        {"x": "a", "y": 40, "y_text": None, "value_status": "printed"},
    ]}]}}  # fmt: skip
    out, _ = verify_chart(chart, ["0 20 40 60"])
    assert out["chart"]["series"][0]["points"][0]["value_status"] == "estimated"


# -- context fingerprint (stage 3, decision B) ----------------------------------------------


def test_fingerprint_covers_caption_heading_printed_text_and_ignores_the_page():
    from figurefootnote.enrich.enrich import context_diff

    base = FigureContext(page_no=3, caption="CHART 19", printed_text=["1.0", "2.0"], heading="H")
    fp = base.fingerprint()
    assert len(fp) == 64 and fp == FigureContext(3, "CHART 19", ["1.0", "2.0"], "H").fingerprint()
    assert FigureContext(60, "CHART 19", ["1.0", "2.0"], "H").fingerprint() == fp  # page ignored
    for other in (
        FigureContext(3, "CHART 20", ["1.0", "2.0"], "H"),
        FigureContext(3, "CHART 19", ["1.0", "2.5"], "H"),
        FigureContext(3, "CHART 19", ["2.0", "1.0"], "H"),  # order is part of what was sent
        FigureContext(3, "CHART 19", ["1.0", "2.0"], "Other heading"),
    ):
        assert other.fingerprint() != fp
    assert base.as_record()["page_no"] == 3 and "page_no" not in base.fingerprinted()

    new = FigureContext(60, "CHART 20", ["1.0", "2.0"], "H")
    assert context_diff(base.as_record(), new) == "caption: 'CHART 19' → 'CHART 20'"
    assert context_diff(None, new).startswith("context unknown")
    assert context_diff(new.as_record(), new) == "no difference in the stored context"
