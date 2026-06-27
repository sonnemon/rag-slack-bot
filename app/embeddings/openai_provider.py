"""The "openai" embedding provider.

Unlike Anthropic, OpenAI offers embeddings natively (text-embedding-3-*), so the
same OPENAI_API_KEY covers both text generation and embeddings. The 3-* models
accept a `dimensions` parameter, so we request 1024 dims to match the database
`vector(1024)` column.
"""

from __future__ import annotations

import os

from .base import EmbeddingProvider

_DEFAULT_MODEL = "text-embedding-3-small"
_DEFAULT_DIMENSION = 1024


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Embeddings via the OpenAI API."""

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        dimension: int = _DEFAULT_DIMENSION,
    ) -> None:
        # Lazy import: `openai` is only needed if this provider is used.
        import openai

        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model
        self._dimension = dimension

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # OpenAI uses the same model for documents and queries (no input_type).
        resp = self._client.embeddings.create(
            input=texts,
            model=self._model,
            dimensions=self._dimension,
        )
        return [item.embedding for item in resp.data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]
