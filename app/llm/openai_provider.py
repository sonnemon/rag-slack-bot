"""The "openai" LLM provider — GPT via the OpenAI SDK."""

from __future__ import annotations

import os

from .base import LLMProvider

_DEFAULT_MODEL = "gpt-4o"


class OpenAILLMProvider(LLMProvider):
    """Text generation with OpenAI chat completions."""

    def __init__(self, model: str = _DEFAULT_MODEL, *, api_key: str | None = None) -> None:
        # Lazy import: `openai` is only needed if this provider is used.
        import openai

        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def generate(self, *, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            max_completion_tokens=max_tokens,  # modern param, accepted by all chat models
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
