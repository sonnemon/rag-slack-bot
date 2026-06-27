# Adding a Provider

The bot is provider-agnostic across two layers, both selected by the single
`PROVIDER` environment variable:

| Layer | Package | Selects |
|---|---|---|
| Embeddings | `app/embeddings/` | how text is turned into vectors |
| LLM (generation) | `app/llm/` | how questions are answered / text is generated |

`PROVIDER=anthropic` maps to Voyage embeddings + Claude generation; `PROVIDER=openai`
maps to OpenAI embeddings + OpenAI generation. The **same provider name must be
registered in both factories**, because one `PROVIDER` value governs both layers.

This guide shows how to add a new provider (e.g. `cohere`) end to end.

---

## The interfaces

Embedding provider — `app/embeddings/base.py`:

```python
class EmbeddingProvider(ABC):
    @property
    def model(self) -> str: ...
    @property
    def dimension(self) -> int: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
```

LLM provider — `app/llm/base.py`:

```python
class LLMProvider(ABC):
    @property
    def model(self) -> str: ...
    def generate(self, *, system: str, user: str, max_tokens: int = 1024) -> str: ...
```

Use the existing implementations as templates:
`app/embeddings/openai_provider.py` and `app/llm/openai_provider.py`.

---

## Steps

### 1. Install the SDK and add it to requirements

```bash
.venv/bin/pip install cohere
.venv/bin/pip freeze > requirements.txt
```

### 2. Implement the embedding provider

Create `app/embeddings/cohere_provider.py`. **Lazy-import** the SDK inside
`__init__` so it's only needed when this provider is used. The output
**`dimension` must match the DB `vector(1024)` column** (see Gotchas).

```python
from __future__ import annotations

import os

from .base import EmbeddingProvider

_DEFAULT_MODEL = "embed-v4.0"      # confirm the current model name in the SDK docs
_DEFAULT_DIMENSION = 1024


class CohereEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = _DEFAULT_MODEL, *, api_key: str | None = None,
                 dimension: int = _DEFAULT_DIMENSION) -> None:
        import cohere

        self._client = cohere.Client(api_key or os.environ.get("COHERE_API_KEY"))
        self._model = model
        self._dimension = dimension

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    # NOTE: verify the exact call/return shape against the SDK before relying on it.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embed(texts=texts, model=self._model, input_type="search_document")
        return resp.embeddings

    def embed_query(self, text: str) -> list[float]:
        resp = self._client.embed(texts=[text], model=self._model, input_type="search_query")
        return resp.embeddings[0]
```

> Always confirm the SDK's method signature and response shape (don't guess) — e.g.
> inspect it: `python -c "import cohere, inspect; print(inspect.signature(cohere.Client.embed))"`.

### 3. Implement the LLM provider

Create `app/llm/cohere_provider.py`, mirroring `app/llm/openai_provider.py`:

```python
from __future__ import annotations

import os

from .base import LLMProvider

_DEFAULT_MODEL = "command-r-plus"  # confirm the current model name


class CohereLLMProvider(LLMProvider):
    def __init__(self, model: str = _DEFAULT_MODEL, *, api_key: str | None = None) -> None:
        import cohere

        self._client = cohere.Client(api_key or os.environ.get("COHERE_API_KEY"))
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def generate(self, *, system: str, user: str, max_tokens: int = 1024) -> str:
        resp = self._client.chat(model=self._model, preamble=system, message=user,
                                 max_tokens=max_tokens)
        return (resp.text or "").strip()
```

### 4. Register both in the factories

`app/embeddings/factory.py`:

```python
    if key == "cohere":
        from .cohere_provider import CohereEmbeddingProvider

        return CohereEmbeddingProvider(**kwargs)
```

`app/llm/factory.py`:

```python
    if key == "cohere":
        from .cohere_provider import CohereLLMProvider

        return CohereLLMProvider(**kwargs)
```

### 5. Wire config (validation + fast model)

In `app/config.py`:

```python
_REQUIRED_ENV = {
    "anthropic": ["ANTHROPIC_API_KEY", "VOYAGE_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "cohere": ["COHERE_API_KEY"],          # <-- add
}

_DEFAULT_FAST_MODEL = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
    "cohere": "command-r",                  # <-- add a fast/cheap model
}
```

`validate_provider_config()`, `create_embedder()`, `create_fast_llm()` and
`create_llm()` already read `PROVIDER` — no further changes needed.

### 6. Document the env vars

Add a section to `.env.example`:

```bash
# --- Cohere provider (required when PROVIDER=cohere) ---
COHERE_API_KEY=...
```

### 7. Use it

```bash
PROVIDER=cohere
COHERE_API_KEY=...
```

The app validates `COHERE_API_KEY` at startup and uses Cohere for embeddings,
intent classification, thread cleaning, and answering.

---

## Gotchas

- **Embedding dimension must be 1024.** The DB column is `vector(1024)`. If your
  model outputs a different size, either request 1024 (many models support a
  `dimensions`/`output_dimension` parameter — see `openai_provider.py` and
  `anthropic_provider.py`) or change the migration's column + `match_documents`
  signature and re-embed existing rows. See `docs/database-migration.md`.
- **Register in both factories.** One `PROVIDER` governs embeddings *and*
  generation. If a vendor only offers one (e.g. Voyage = embeddings only), pair it
  with another vendor's LLM under the same provider name — that's exactly how
  `anthropic` uses Voyage for embeddings and Claude for generation.
- **Lazy-import the SDK** inside `__init__` so installing it is optional for users
  on other providers.
- **Verify SDK signatures** before writing the calls — inspect the installed package
  rather than guessing method names or response shapes.
- **Keep code, comments, and strings in English** (project convention).
