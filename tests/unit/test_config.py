"""Tests for configuration module."""

from llm_eval_toolkit.core.config import AppConfig, get_available_providers, is_demo_mode


class TestDemoMode:
    def test_demo_mode_no_keys(self, monkeypatch):
        monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert is_demo_mode() is True

    def test_not_demo_mode_with_key(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
        assert is_demo_mode() is False


class TestAppConfig:
    def test_default_config(self):
        config = AppConfig()
        assert config.provider.default_provider == "mock"
        assert config.evaluator.default_evaluator == "rule_based"
        assert len(config.evaluator.dimensions) == 6

    def test_config_dimensions(self):
        config = AppConfig()
        expected = ["accuracy", "reasoning", "coherence", "relevance", "factuality", "safety"]
        assert config.evaluator.dimensions == expected


class TestAvailableProviders:
    def test_mock_always_available(self):
        providers = get_available_providers()
        mock = next(p for p in providers if p["name"] == "mock")
        assert mock["available"] is True
        assert mock["cost"] == "Free"

    def test_lists_all_providers(self):
        providers = get_available_providers()
        names = [p["name"] for p in providers]
        assert "mock" in names
        assert "huggingface" in names
        assert "gemini" in names
        assert "openai" in names
        assert "anthropic" in names
