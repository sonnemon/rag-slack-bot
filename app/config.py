"""Runtime configuration and fail-fast startup validation.

The AI provider is chosen with the PROVIDER env var (anthropic | openai) and
governs both embeddings and (later) text generation. At startup we verify the
credentials the selected provider needs, so the API refuses to launch when it is
mis-configured instead of failing on the first request.
"""

from __future__ import annotations

import os

# Which AI provider to use: "anthropic" (Claude + Voyage) or "openai".
PROVIDER = os.environ.get("PROVIDER", "anthropic").strip().lower()

# Optional model override for fast/utility tasks (intent classification, thread
# cleaning). Empty → per-provider default below.
FAST_MODEL = os.environ.get("FAST_MODEL", "").strip() or None

_DEFAULT_FAST_MODEL = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
}

# Environment variables required per provider.
#   anthropic: Claude needs ANTHROPIC_API_KEY; embeddings go through Voyage
#              (VOYAGE_API_KEY) because Anthropic has no native embeddings API.
#   openai:    a single key covers both generation and embeddings.
_REQUIRED_ENV: dict[str, list[str]] = {
    "anthropic": ["ANTHROPIC_API_KEY", "VOYAGE_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
}


def validate_provider_config() -> None:
    """Raise if PROVIDER is unknown or its required env vars are missing/empty."""
    if PROVIDER not in _REQUIRED_ENV:
        raise RuntimeError(
            f"Invalid PROVIDER='{PROVIDER}'. Use one of: {', '.join(_REQUIRED_ENV)}."
        )

    missing = [name for name in _REQUIRED_ENV[PROVIDER] if not os.environ.get(name, "").strip()]
    if missing:
        raise RuntimeError(
            f"PROVIDER='{PROVIDER}' requires these environment variables to be set: "
            f"{', '.join(missing)}. Add them to your .env."
        )


def create_embedder():
    """Create the embedding provider selected by PROVIDER."""
    from .embeddings import create_embedding_provider

    return create_embedding_provider(PROVIDER)


def create_fast_llm():
    """Create the fast/utility LLM (intent classification, thread cleaning)."""
    from .llm import create_llm_provider

    return create_llm_provider(PROVIDER, model=FAST_MODEL or _DEFAULT_FAST_MODEL[PROVIDER])


def create_llm():
    """Create the main LLM (text generation) selected by PROVIDER."""
    from .llm import create_llm_provider

    return create_llm_provider(PROVIDER)
