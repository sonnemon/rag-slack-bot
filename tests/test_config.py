"""Startup provider validation — env monkeypatched, no network."""

import importlib

import pytest

_KEYS = ("PROVIDER", "ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "OPENAI_API_KEY", "FAST_MODEL")


def _reload_config(monkeypatch, **env):
    """Reload app.config with a clean, controlled environment (PROVIDER is read at import)."""
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import app.config as config

    return importlib.reload(config)


def test_anthropic_ok(monkeypatch):
    cfg = _reload_config(monkeypatch, PROVIDER="anthropic", ANTHROPIC_API_KEY="x", VOYAGE_API_KEY="y")
    cfg.validate_provider_config()  # should not raise


def test_anthropic_missing_voyage(monkeypatch):
    cfg = _reload_config(monkeypatch, PROVIDER="anthropic", ANTHROPIC_API_KEY="x")
    with pytest.raises(RuntimeError):
        cfg.validate_provider_config()


def test_openai_ok(monkeypatch):
    cfg = _reload_config(monkeypatch, PROVIDER="openai", OPENAI_API_KEY="x")
    cfg.validate_provider_config()


def test_openai_missing_key(monkeypatch):
    cfg = _reload_config(monkeypatch, PROVIDER="openai")
    with pytest.raises(RuntimeError):
        cfg.validate_provider_config()


def test_unknown_provider(monkeypatch):
    cfg = _reload_config(monkeypatch, PROVIDER="foo", ANTHROPIC_API_KEY="x")
    with pytest.raises(RuntimeError):
        cfg.validate_provider_config()
