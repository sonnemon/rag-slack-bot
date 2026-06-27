"""Provider-agnostic embedding interface.

Any provider (Anthropic/Voyage, OpenAI, local, ...) implements this same
interface, so the rest of the code (Slack thread ingestion + search) does not
depend on a concrete provider. Switching providers means changing one
parameter, not the code that uses it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Common contract for generating embeddings.

    Documents and queries are intentionally distinct: many models perform
    better when they know whether the text is a document to index
    (`embed_documents`) or a search query (`embed_query`).
    """

    @property
    @abstractmethod
    def model(self) -> str:
        """Name of the embedding model in use."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension (must match the pgvector column)."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents (for indexing). One vector per text."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a query (for searching). Returns a single vector."""
