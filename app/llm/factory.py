"""LLM provider factory.

Pick the provider by name without coupling the rest of the code to a concrete
implementation:

    from llm import create_llm_provider

    llm = create_llm_provider("anthropic")               # Claude (default model)
    fast = create_llm_provider("anthropic", model="claude-haiku-4-5")
"""

from __future__ import annotations

from .base import LLMProvider


def create_llm_provider(provider: str, *, model: str | None = None, **kwargs) -> LLMProvider:
    """Create an LLM provider from its name.

    Args:
        provider: "anthropic" (Claude) or "openai" (GPT).
        model: optional model id override; falls back to the provider's default.
        **kwargs: forwarded to the provider constructor (api_key...).
    """
    key = provider.strip().lower()
    if model is not None:
        kwargs["model"] = model

    if key == "anthropic":
        from .anthropic_provider import AnthropicLLMProvider

        return AnthropicLLMProvider(**kwargs)

    if key == "openai":
        from .openai_provider import OpenAILLMProvider

        return OpenAILLMProvider(**kwargs)

    raise ValueError(f"Unknown LLM provider: '{provider}'. Use 'anthropic' or 'openai'.")
