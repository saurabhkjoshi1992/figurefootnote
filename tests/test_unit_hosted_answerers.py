"""0.2.0: the Anthropic and Gemini answer adapters, the answer-model picker, and the
shared transport. httpx MockTransport only: no network, no keys, no paid calls."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from figurefootnote.answer.contract import JSON_SCHEMA, AnswerRequest, EvidenceItem, Repair
from figurefootnote.answer.providers_anthropic import AnthropicAnswerProvider
from figurefootnote.answer.providers_gemini import GeminiAnswerProvider
from figurefootnote.config import Settings
from figurefootnote.providers import registry
from figurefootnote.providers.base import CallBudget, ProviderError

PNG = b"\x89PNG\r\n\x1a\nfake"
EVIDENCE = [
    EvidenceItem("E1", "passage", "report", "Report", 1, "East headcount is 42."),
    EvidenceItem("E2", "figure", "report", "Report", 2, "Figure 1", image=PNG, image_kind="crop"),
]
GOOD = {
    "status": "answered",
    "answer": "East has 42 people.[E1]",
    "claims": [
        {
            "text": "East has 42 people.",
            "citations": ["E1"],
            "quotes": [{"evidence": "E1", "quote": "East headcount is 42."}],
        }
    ],
    "missing": None,
}


def _client(handler, seen):
    def wrapped(request: httpx.Request):
        seen.append(request)
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(wrapped))


def _anthropic_reply(text=None, **extra):
    body = {
        "model": "claude-opus-5-5",
        "content": [
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": text or json.dumps(GOOD)},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 5},
    }
    body.update(extra)
    return body


def _gemini_reply(text=None, **extra):
    body = {
        "modelVersion": "gemini-test-001",
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "thinking...", "thought": True},
                        {"text": text or json.dumps(GOOD)},
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 90,
            "candidatesTokenCount": 15,
            "thoughtsTokenCount": 7,
            "totalTokenCount": 112,
        },
    }
    body.update(extra)
    return body


# -- Anthropic --------------------------------------------------------------------------------


def test_anthropic_request_shape_and_reply(monkeypatch):
    seen: list[httpx.Request] = []
    p = AnthropicAnswerProvider(
        "sk-secret",
        "claude-opus-5-5",
        effort="medium",
        client=_client(lambda r: httpx.Response(200, json=_anthropic_reply()), seen),
    )
    r = p.answer(AnswerRequest("East headcount?", EVIDENCE), CallBudget(5))
    req = seen[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "sk-secret" and "sk-secret" not in str(req.url)
    assert req.headers["anthropic-version"] == "2026-10-21"
    assert req.headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    body = json.loads(req.content)
    assert body["model"] == "claude-opus-5-5" and body["fallbacks"] == "default"
    assert body["output_config"] == {
        "format": {"type": "json_schema", "schema": JSON_SCHEMA},
        "effort": "medium",
    }
    assert "tool_choice" not in body and "temperature" not in body and "thinking" not in body
    blocks = body["messages"][0]["content"]
    assert any(b["type"] == "image" and b["source"]["media_type"] == "image/png" for b in blocks)
    assert body["system"].startswith("You answer a question")
    # The reply: text block only (thinking skipped), usage normalised.
    assert r.output["status"] == "answered" and r.model_reported == "claude-opus-5-5"
    assert r.usage["prompt_tokens"] == 105 and r.usage["completion_tokens"] == 20
    assert "sk-secret" not in repr(p)


def test_anthropic_no_fallback_on_models_without_it_and_repair_turn():
    seen: list[httpx.Request] = []
    p = AnthropicAnswerProvider(
        "k",
        "claude-haiku-5-5",
        effort="minimal",
        client=_client(lambda r: httpx.Response(200, json=_anthropic_reply()), seen),
    )
    p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5), Repair('{"x":1}', ["bad citation E9"]))
    body = json.loads(seen[0].content)
    assert "fallbacks" not in body and "anthropic-beta" not in seen[0].headers
    assert body["output_config"]["effort"] == "low"  # 'minimal' has no Claude equivalent
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert "bad citation E9" in body["messages"][2]["content"]


def test_anthropic_refusal_and_fallback_blocks():
    refused = _anthropic_reply(
        stop_reason="refusal",
        content=[],
        stop_details={"type": "refusal", "category": "cyber", "explanation": "no"},
    )
    p = AnthropicAnswerProvider(
        "k", "claude-opus-5-5", client=_client(lambda r: httpx.Response(200, json=refused), [])
    )
    with pytest.raises(ProviderError) as e:
        p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5))
    assert e.value.kind == "refusal" and "cyber" in str(e.value)

    # A server-side fallback: only the text after the last switch point counts.
    switched = _anthropic_reply(
        model="claude-opus-4-8",
        content=[
            {"type": "text", "text": "partial from the declining model"},
            {
                "type": "fallback",
                "from": {"model": "claude-opus-5-5"},
                "to": {"model": "claude-opus-4-8"},
            },
            {"type": "text", "text": json.dumps(GOOD)},
        ],
    )
    p = AnthropicAnswerProvider(
        "k", "claude-opus-5-5", client=_client(lambda r: httpx.Response(200, json=switched), [])
    )
    r = p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5))
    assert r.output["answer"] == GOOD["answer"] and r.model_reported == "claude-opus-4-8"


def test_anthropic_image_rejection_retries_text_only(monkeypatch):
    seen: list[httpx.Request] = []

    def handler(request):
        if any(b["type"] == "image" for b in json.loads(request.content)["messages"][0]["content"]):
            return httpx.Response(
                400, json={"error": {"message": "This model does not support image input"}}
            )
        return httpx.Response(200, json=_anthropic_reply())

    p = AnthropicAnswerProvider("k", "claude-opus-5-5", client=_client(handler, seen))
    r = p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5))
    assert r.images_dropped and r.attempts == 2 and len(seen) == 2


def test_anthropic_overloaded_is_retried_and_budgeted(monkeypatch):
    monkeypatch.setattr("figurefootnote.providers.http_json.time.sleep", lambda s: None)
    replies = iter(
        [
            httpx.Response(529, json={"error": {"type": "overloaded_error"}}),
            httpx.Response(200, json=_anthropic_reply()),
        ]
    )
    p = AnthropicAnswerProvider("k", "claude-opus-5-5", client=_client(lambda r: next(replies), []))
    budget = CallBudget(5)
    r = p.answer(AnswerRequest("q", EVIDENCE), budget)
    assert r.attempts == 2 and budget.calls == 2


# -- Gemini -----------------------------------------------------------------------------------


def test_gemini_request_shape_and_reply():
    seen: list[httpx.Request] = []
    p = GeminiAnswerProvider(
        "g-secret",
        "gemini-test",
        effort="medium",
        client=_client(lambda r: httpx.Response(200, json=_gemini_reply()), seen),
    )
    r = p.answer(AnswerRequest("East headcount?", EVIDENCE), CallBudget(5))
    req = seen[0]
    assert str(req.url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    )
    assert req.headers["x-goog-api-key"] == "g-secret" and "g-secret" not in str(req.url)
    body = json.loads(req.content)
    cfg = body["generationConfig"]
    assert (
        cfg["responseMimeType"] == "application/json" and cfg["responseJsonSchema"] == JSON_SCHEMA
    )
    assert cfg["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
    parts = body["contents"][0]["parts"]
    assert any("inlineData" in x and x["inlineData"]["mimeType"] == "image/png" for x in parts)
    assert body["systemInstruction"]["parts"][0]["text"].startswith("You answer a question")
    # Thought parts skipped; thinking tokens count as output.
    assert r.output["status"] == "answered" and r.model_reported == "gemini-test-001"
    assert r.usage["prompt_tokens"] == 90 and r.usage["completion_tokens"] == 22


def test_gemini_repair_turn_uses_the_model_role():
    seen: list[httpx.Request] = []
    p = GeminiAnswerProvider(
        "k",
        "gemini-test",
        client=_client(lambda r: httpx.Response(200, json=_gemini_reply()), seen),
    )
    p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5), Repair("{}", ["missing claims"]))
    roles = [c["role"] for c in json.loads(seen[0].content)["contents"]]
    assert roles == ["user", "model", "user"]


@pytest.mark.parametrize(
    "reply",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []},
        {"candidates": [{"content": {"parts": []}, "finishReason": "PROHIBITED_CONTENT"}]},
    ],
)
def test_gemini_blocked_is_a_refusal(reply):
    p = GeminiAnswerProvider(
        "k", "gemini-test", client=_client(lambda r: httpx.Response(200, json=reply), [])
    )
    with pytest.raises(ProviderError) as e:
        p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5))
    assert e.value.kind == "refusal"


def test_gemini_truncated_output_is_invalid_output():
    cut = _gemini_reply(text='{"status": "answ')
    cut["candidates"][0]["finishReason"] = "MAX_TOKENS"
    p = GeminiAnswerProvider(
        "k", "gemini-test", client=_client(lambda r: httpx.Response(200, json=cut), [])
    )
    with pytest.raises(ProviderError) as e:
        p.answer(AnswerRequest("q", EVIDENCE), CallBudget(5))
    assert e.value.kind == "invalid_output" and "MAX_TOKENS" in str(e.value)


# -- registry and the picker --------------------------------------------------------------------


def _settings(**kw):
    for k in ("openai_api_key", "anthropic_api_key", "gemini_api_key"):
        if isinstance(kw.get(k), str):
            kw[k] = SecretStr(kw[k])
    base = {
        "answer_provider": "openai",
        "answer_model": "gpt-a",
        "openai_api_key": SecretStr("o"),
        "anthropic_api_key": None,
        "gemini_api_key": None,
        "local_only": False,
        "answer_models": "",
    }
    return Settings(_env_file=None).model_copy(update={**base, **kw})


def test_answer_choices_default_first_deduplicated_and_usability():
    s = _settings(
        answer_models="openai:gpt-a, openai:gpt-b,anthropic:claude-x,gemini:gem-y,vllm:llama,bad",
        anthropic_api_key="a",
    )
    choices = registry.answer_choices(s)
    assert [c.value for c in choices] == [
        "openai:gpt-a",
        "openai:gpt-b",
        "anthropic:claude-x",
        "gemini:gem-y",
        "vllm:llama",
    ]
    usable = {c.value: (c.usable, c.why) for c in choices}
    assert usable["anthropic:claude-x"] == (True, None)
    assert usable["gemini:gem-y"] == (False, "no FF_GEMINI_API_KEY")
    assert usable["vllm:llama"] == (False, "no adapter for this provider yet")

    local = registry.answer_choices(
        _settings(answer_models="anthropic:claude-x", anthropic_api_key="a", local_only=True)
    )
    assert all(not c.usable and c.why == "FF_LOCAL_ONLY=true" for c in local)


@pytest.mark.parametrize(
    ("provider", "cls"), [("anthropic", AnthropicAnswerProvider), ("gemini", GeminiAnswerProvider)]
)
def test_build_answerer_for_new_providers(provider, cls):
    s = _settings(answer_provider=provider, answer_model="m-1", **{f"{provider}_api_key": "k"})
    adapter = registry.build_answerer(s)
    assert isinstance(adapter, cls) and adapter.model == "m-1" and adapter.hosted
    assert registry.profile(provider).hosted
