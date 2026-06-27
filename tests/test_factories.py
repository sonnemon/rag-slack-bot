"""Provider factories — dispatch + error cases (clients built with dummy keys, no network)."""

import pytest

from app.embeddings import EmbeddingProvider, create_embedding_provider
from app.llm import LLMProvider, create_llm_provider


def test_embedding_unknown_raises():
    with pytest.raises(ValueError):
        create_embedding_provider("nope")


def test_embedding_local_not_implemented():
    with pytest.raises(NotImplementedError):
        create_embedding_provider("local")


def test_embedding_anthropic(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "test")
    emb = create_embedding_provider("anthropic")
    assert isinstance(emb, EmbeddingProvider)
    assert emb.dimension == 1024


def test_embedding_openai():
    emb = create_embedding_provider("openai", api_key="test")
    assert isinstance(emb, EmbeddingProvider)
    assert emb.dimension == 1024


def test_llm_unknown_raises():
    with pytest.raises(ValueError):
        create_llm_provider("nope")


def test_llm_anthropic_model_override():
    llm = create_llm_provider("anthropic", model="claude-haiku-4-5", api_key="test")
    assert isinstance(llm, LLMProvider)
    assert llm.model == "claude-haiku-4-5"


def test_llm_openai():
    llm = create_llm_provider("openai", api_key="test")
    assert isinstance(llm, LLMProvider)
