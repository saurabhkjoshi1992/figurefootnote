"""Which model backends exist, what each can do, and how to build their adapters.

    profile_for(adapter) -> ProviderProfile        capabilities and limits of a backend
    build_answerer(settings, client=None)          the FF_ANSWER_PROVIDER adapter, or None
    build_describer(settings, client=None)         the FF_VLM_PROVIDER adapter, or None

Adding a backend (vLLM or Ollama in stage 4, once a GPU host exists) is one adapter class
plus one `register(...)` call next to it: no change to the answer service, packing,
validation, the API, the eval or the local-only policy. Local backends set
`hosted=False`, so FF_LOCAL_ONLY allows them and no API key is needed.

Registered: `openai` (answers and figure descriptions), `anthropic` and `gemini` (answers
only, 0.2.0). The adapter modules register themselves when imported; the build_* functions
import them on demand.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass

# Modules whose import registers the built-in adapters.
_BUILTIN_MODULES = (
    "figurefootnote.answer.providers",
    "figurefootnote.answer.providers_anthropic",
    "figurefootnote.answer.providers_gemini",
    "figurefootnote.enrich.describer",
)


@dataclass(frozen=True)
class ProviderProfile:
    """Capabilities and limits of one backend. None means "no limit of its own": the
    FF_* settings apply. A profile can only tighten the settings, never loosen them."""

    name: str
    hosted: bool  # sends document data off this host (blocked by FF_LOCAL_ONLY)
    supports_images: bool = True
    max_images: int | None = None  # images per answer request
    max_image_px: int | None = None  # longest side of an image sent
    max_evidence_tokens: int | None = None  # evidence text per answer request


_PROFILES: dict[str, ProviderProfile] = {
    "openai": ProviderProfile("openai", hosted=True),
}
_ANSWERERS: dict[str, Callable] = {}
_DESCRIBERS: dict[str, Callable] = {}


def register(
    profile: ProviderProfile,
    *,
    answerer: Callable | None = None,
    describer: Callable | None = None,
) -> None:
    """Register a backend. Factories take (settings, client) and return an adapter."""
    _PROFILES[profile.name] = profile
    if answerer is not None:
        _ANSWERERS[profile.name] = answerer
    if describer is not None:
        _DESCRIBERS[profile.name] = describer


def unregister(name: str) -> None:
    """Remove a backend (tests). Built-in profiles are restored by re-registering."""
    _PROFILES.pop(name, None)
    _ANSWERERS.pop(name, None)
    _DESCRIBERS.pop(name, None)


def profile(name: str) -> ProviderProfile | None:
    return _PROFILES.get(name)


def profile_for(adapter) -> ProviderProfile:
    """The registered profile of an adapter's backend, else one derived from the
    adapter's own attributes (fakes and adapters built outside the registry)."""
    registered = _PROFILES.get(getattr(adapter, "provider", ""))
    if registered is not None:
        return registered
    return ProviderProfile(
        name=getattr(adapter, "provider", "") or "",
        hosted=bool(getattr(adapter, "hosted", False)),
        supports_images=bool(getattr(adapter, "supports_images", True)),
    )


def _load_builtins() -> None:
    for mod in _BUILTIN_MODULES:
        importlib.import_module(mod)


def _missing(setting: str, name: str, available: dict) -> ValueError:
    have = ", ".join(sorted(available)) or "none"
    why = (
        " (local adapters are deferred to stage 4, which needs a GPU host)"
        if name in ("vllm", "ollama")
        else ""
    )
    return ValueError(f"{setting}={name} is not implemented yet{why}; implemented: {have}")


def build_answerer(settings, client=None):
    """The configured answer adapter, or None when FF_ANSWER_PROVIDER is not set."""
    name = settings.answer_provider
    if name is None:
        return None
    _load_builtins()
    if name not in _ANSWERERS:
        raise _missing("FF_ANSWER_PROVIDER", name, _ANSWERERS)
    if not settings.answer_model:
        raise ValueError(f"FF_ANSWER_PROVIDER={name} needs FF_ANSWER_MODEL")
    return _ANSWERERS[name](settings, client)


def build_describer(settings, client=None):
    """The configured figure describer, or None when FF_VLM_PROVIDER is not set."""
    name = settings.vlm_provider
    if name is None:
        return None
    _load_builtins()
    if name not in _DESCRIBERS:
        raise _missing("FF_VLM_PROVIDER", name, _DESCRIBERS)
    if not settings.vlm_model:
        raise ValueError(f"FF_VLM_PROVIDER={name} needs FF_VLM_MODEL")
    return _DESCRIBERS[name](settings, client)


# -- the answer-model picker (0.2.0) ---------------------------------------------------------


@dataclass(frozen=True)
class AnswerChoice:
    """One entry of FF_ANSWER_MODELS as the /ask picker shows it."""

    provider: str
    model: str
    usable: bool
    why: str | None = None  # why it cannot be used (shown next to the disabled entry)
    source: str = "env"  # "env" (.env, fixed) or "ui" (added on /models, removable)

    @property
    def value(self) -> str:
        return f"{self.provider}:{self.model}"


def answer_providers() -> list[str]:
    """Providers that have an answer adapter (what a model can be added for)."""
    _load_builtins()
    return sorted(n for n in _ANSWERERS if n in _PROFILES)


def answer_choices(settings, added: list[tuple[str, str]] | tuple = ()) -> list[AnswerChoice]:
    """The models a request may pick: the configured FF_ANSWER_PROVIDER:FF_ANSWER_MODEL
    first, then FF_ANSWER_MODELS (`provider:model`, comma-separated), then `added` (models
    added in the web UI, see `answer.offered`). Nothing else can be picked, so nobody can
    ask for an arbitrary (or costly) model. An entry is usable when its backend is
    registered and, if hosted, its key is set and FF_LOCAL_ONLY is off."""
    _load_builtins()
    pairs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def keep(provider: str, model: str, source: str) -> None:
        if (provider, model) not in seen:
            seen.add((provider, model))
            pairs.append((provider, model, source))

    if settings.answer_provider and settings.answer_model:
        keep(settings.answer_provider, settings.answer_model, "env")
    for item in (settings.answer_models or "").split(","):
        provider, sep, model = item.strip().partition(":")
        if sep and provider.strip() and model.strip():
            keep(provider.strip(), model.strip(), "env")
    for provider, model in added:
        keep(provider, model, "ui")
    out = []
    for provider, model, source in pairs:
        prof = _PROFILES.get(provider)
        if provider not in _ANSWERERS or prof is None:
            why: str | None = "no adapter for this provider yet"
        elif prof.hosted and settings.key_for(provider) is None:
            why = (
                "FF_LOCAL_ONLY=true" if settings.local_only else f"no FF_{provider.upper()}_API_KEY"
            )
        else:
            why = None
        out.append(AnswerChoice(provider, model, why is None, why, source))
    return out
