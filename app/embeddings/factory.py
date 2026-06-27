"""Embedding provider factory.

Lets you pick the provider by name without coupling the rest of the code to a
concrete implementation:

    from embeddings import create_embedding_provider

    embedder = create_embedding_provider("anthropic")  # Voyage AI
    vectors = embedder.embed_documents(["hello", "world"])
"""

from __future__ import annotations

from .base import EmbeddingProvider


def create_embedding_provider(provider: str, **kwargs) -> EmbeddingProvider:
    """Create an embedding provider from its name.

    Args:
        provider: "anthropic" (Voyage AI) or "openai". "local" is planned.
        **kwargs: forwarded to the provider constructor (model, api_key, dimension...).
    """
    key = provider.strip().lower()

    if key == "anthropic":
        from .anthropic_provider import AnthropicEmbeddingProvider

        return AnthropicEmbeddingProvider(**kwargs)

    if key == "openai":
        from .openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(**kwargs)

    if key == "local":
        raise NotImplementedError(
            "Embedding provider 'local' is not implemented yet. "
            "Available: 'anthropic' (Voyage AI), 'openai'."
        )

    raise ValueError(
        f"Unknown embedding provider: '{provider}'. Use 'anthropic' or 'openai'."
    )
