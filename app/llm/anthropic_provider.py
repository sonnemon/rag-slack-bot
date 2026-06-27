"""The "anthropic" LLM provider — Claude via the Anthropic SDK."""

from __future__ import annotations

import os

from .base import LLMProvider

_DEFAULT_MODEL = "claude-opus-4-8"


class AnthropicLLMProvider(LLMProvider):
    """Text generation with Claude."""

    def __init__(self, model: str = _DEFAULT_MODEL, *, api_key: str | None = None) -> None:
        # Lazy import: `anthropic` is only needed if this provider is used.
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def generate(self, *, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()
