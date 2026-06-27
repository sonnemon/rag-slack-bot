"""The "anthropic" embedding provider — implemented with Voyage AI.

Anthropic does NOT offer a native embeddings API; its official recommendation
is Voyage AI (https://docs.voyageai.com). That is why the "anthropic" provider
uses the `voyageai` SDK under the hood. Requires the VOYAGE_API_KEY environment
variable (or pass `api_key` explicitly to the constructor).
"""

from __future__ import annotations

import os

from .base import EmbeddingProvider

# voyage-3.5 is a general-purpose text embedding model, current, with a
# configurable output dimension (256, 512, 1024 default, 2048).
_DEFAULT_MODEL = "voyage-3.5"
_DEFAULT_DIMENSION = 1024


class AnthropicEmbeddingProvider(EmbeddingProvider):
    """Embeddings via Voyage AI."""

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        dimension: int = _DEFAULT_DIMENSION,
    ) -> None:
        # Lazy import: `voyageai` is only needed if this provider is used.
        import voyageai

        self._client = voyageai.Client(api_key=api_key or os.environ.get("VOYAGE_API_KEY"))
        self._model = model
        self._dimension = dimension

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        result = self._client.embed(
            texts,
            model=self._model,
            input_type="document",
            output_dimension=self._dimension,
        )
        return result.embeddings

    def embed_query(self, text: str) -> list[float]:
        result = self._client.embed(
            [text],
            model=self._model,
            input_type="query",
            output_dimension=self._dimension,
        )
        return result.embeddings[0]
