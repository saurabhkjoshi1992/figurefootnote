"""Stage 5, part A: the provider registry (adapter-ready for stage-4 local backends)."""

from __future__ import annotations

import pytest

from figurefootnote.answer.package import limits_for
from figurefootnote.config import Settings
from figurefootnote.providers import registry
from figurefootnote.providers.registry import ProviderProfile

pytestmark = pytest.mark.unit


@pytest.fixture
def base():
    return Settings(_env_file=None)


def test_openai_is_built_through_the_registry_for_both_tasks(base):
    from figurefootnote.answer.providers import OpenAIAnswerProvider
    from figurefootnote.enrich.describer import OpenAIDescriber

    s = base.model_copy(update={"answer_provider": "openai", "answer_model": "gpt-x",
                                "vlm_provider": "openai", "vlm_model": "gpt-y"})  # fmt: skip
    assert isinstance(registry.build_answerer(s), OpenAIAnswerProvider)
    assert isinstance(registry.build_describer(s), OpenAIDescriber)
    assert registry.build_answerer(base) is None and registry.build_describer(base) is None
    assert registry.profile("openai").hosted is True


def test_unimplemented_backends_fail_with_one_clear_message(base):
    for name in ("vllm", "ollama"):
        with pytest.raises(ValueError, match="deferred to stage 4, which needs a GPU host"):
            registry.build_answerer(base.model_copy(update={"answer_provider": name,
                                                            "answer_model": "m"}))  # fmt: skip
    with pytest.raises(ValueError, match="FF_VLM_PROVIDER=anthropic is not implemented yet;"):
        registry.build_describer(base.model_copy(update={"vlm_provider": "anthropic",
                                                         "vlm_model": "m"}))  # fmt: skip
    with pytest.raises(ValueError, match="needs FF_ANSWER_MODEL"):
        registry.build_answerer(base.model_copy(update={"answer_provider": "openai"}))


def test_a_profile_only_tightens_the_settings(base):
    assert limits_for(base) == limits_for(base, registry.profile("openai"))  # no own limits
    tight = ProviderProfile("x", hosted=False, max_images=1, max_image_px=512,
                            max_evidence_tokens=600)  # fmt: skip
    lim = limits_for(base, tight)
    assert (lim.max_images, lim.image_max_px, lim.text_tokens) == (1, 512, 600)
    loose = ProviderProfile("y", hosted=False, max_images=99, max_image_px=9999,
                            max_evidence_tokens=10**6)  # fmt: skip
    lim = limits_for(base, loose)
    assert (lim.max_images, lim.image_max_px, lim.text_tokens) == (
        base.context_images,
        base.answer_image_max_px,
        base.context_text_tokens,
    )
    text_only = limits_for(base, ProviderProfile("z", hosted=False, supports_images=False))
    assert text_only.images is False and text_only.images_withheld == "z does not take images"
    assert limits_for(base, images=False).images_withheld is None  # the caller's choice


def test_profile_for_prefers_the_registered_profile():
    class Adapter:
        provider, hosted, supports_images = "openai", False, False

    assert registry.profile_for(Adapter()) is registry.profile("openai")

    class Unregistered:
        provider, hosted, supports_images = "somewhere", True, False

    p = registry.profile_for(Unregistered())
    assert (p.name, p.hosted, p.supports_images) == ("somewhere", True, False)


def test_register_and_unregister():
    registry.register(ProviderProfile("ollama", hosted=False), answerer=lambda s, c: "adapter")
    try:
        s = Settings(_env_file=None, answer_provider="ollama", answer_model="m")
        assert registry.build_answerer(s) == "adapter"
    finally:
        registry.unregister("ollama")
    assert registry.profile("ollama") is None and registry.profile("openai") is not None


def test_answer_choices_order_sources_and_added_models(base):
    from figurefootnote.answer import offered

    s = base.model_copy(update={
        "answer_provider": "openai", "answer_model": "gpt-a", "openai_api_key": "sk-test",
        "anthropic_api_key": None, "local_only": False,
        "answer_models": "anthropic:claude-sonnet-5-5, openai:gpt-a",
    })  # fmt: skip
    added = [("openai", "gpt-b"), ("anthropic", "claude-sonnet-5-5")]  # second is a dup of .env
    got = [(c.value, c.usable, c.source) for c in registry.answer_choices(s, added)]
    assert got == [
        ("openai:gpt-a", True, "env"),
        ("anthropic:claude-sonnet-5-5", False, "env"),
        ("openai:gpt-b", True, "ui"),
    ]
    providers = registry.answer_providers()
    assert {"openai", "anthropic", "gemini"} <= set(providers)
    assert offered.check("openai", "gpt-5.4-2026-03-05", providers) is None
    assert offered.check("ollama/x", "m", providers).startswith("unknown provider")
    for bad in ("", " x", "a b", "a,b", "-x", "x" * 129):
        assert offered.check("openai", bad, providers), bad
