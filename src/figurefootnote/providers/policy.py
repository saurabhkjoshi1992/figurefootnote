"""Whether document data may be sent to a provider. One rule for every caller:
a hosted provider needs its key, and FF_LOCAL_ONLY=true withholds every hosted key
(`Settings.key_for`), so local-only mode can never make an outbound call."""

from __future__ import annotations


def blocked(settings, adapter) -> str | None:
    """Why `adapter` may not be called, or None. `adapter` has `.provider` and `.hosted`."""
    if adapter.hosted and settings.key_for(adapter.provider) is None:
        return "FF_LOCAL_ONLY=true" if settings.local_only else f"no key for {adapter.provider}"
    return None


def api_key(settings, provider: str) -> str:
    """The key to construct an adapter with; '' when withheld (the adapter is then
    blocked by `blocked` before any call)."""
    key = settings.key_for(provider)
    return key.get_secret_value() if key else ""
