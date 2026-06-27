"""Provider-agnostic LLM (text generation) interface.

Mirrors embeddings/: any provider (anthropic/Claude, openai/GPT) implements this,
so the rest of the code (intent classification, thread cleaning, future RAG
answering) does not depend on a concrete provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Common contract for text generation."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Name of the model in use."""

    @abstractmethod
    def generate(self, *, system: str, user: str, max_tokens: int = 1024) -> str:
        """Generate a text completion for a system + user prompt."""
