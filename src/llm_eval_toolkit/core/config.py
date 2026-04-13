"""Application configuration with demo mode detection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).resolve().parent.parent.parent.parent


def get_data_dir() -> Path:
    """Get the data directory path."""
    return get_project_root() / "data"


class ProviderConfig(BaseModel):
    """Configuration for LLM providers."""

    default_provider: str = "mock"
    huggingface_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    gemini_model: str = "gemini-2.0-flash-lite"
    rate_limit_rpm: int = 15
    cache_enabled: bool = True
    cache_ttl_hours: int = 24


class EvaluatorConfig(BaseModel):
    """Configuration for evaluators."""

    default_evaluator: str = "rule_based"
    judge_provider: str = "gemini"
    judge_model: str = "gemini-2.0-flash-lite"
    dimensions: list[str] = Field(
        default_factory=lambda: [
            "accuracy",
            "reasoning",
            "coherence",
            "relevance",
            "factuality",
            "safety",
        ]
    )


class OutputConfig(BaseModel):
    """Configuration for output and reporting."""

    format: str = "console"
    output_dir: str = "output"
    include_charts: bool = True


class AppConfig(BaseModel):
    """Main application configuration."""

    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    evaluator: EvaluatorConfig = Field(default_factory=EvaluatorConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        """Load config from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    @classmethod
    def default(cls) -> AppConfig:
        """Create default configuration, checking environment for API keys."""
        config = cls()
        if not is_demo_mode():
            if os.getenv("GEMINI_API_KEY"):
                config.provider.default_provider = "gemini"
                config.evaluator.judge_provider = "gemini"
            elif os.getenv("HUGGINGFACE_TOKEN"):
                config.provider.default_provider = "huggingface"
        return config


def is_demo_mode() -> bool:
    """Check if we're running in demo mode (no API keys available)."""
    return not any(
        [
            os.getenv("HUGGINGFACE_TOKEN"),
            os.getenv("GEMINI_API_KEY"),
            os.getenv("OPENAI_API_KEY"),
            os.getenv("ANTHROPIC_API_KEY"),
        ]
    )


def get_available_providers() -> list[dict[str, Any]]:
    """List all providers and their availability status."""
    providers = [
        {
            "name": "mock",
            "description": "Pre-generated responses (no API key needed)",
            "available": True,
            "cost": "Free",
        },
        {
            "name": "huggingface",
            "description": "HuggingFace Inference API",
            "available": bool(os.getenv("HUGGINGFACE_TOKEN")),
            "cost": "Free tier",
        },
        {
            "name": "gemini",
            "description": "Google Gemini API",
            "available": bool(os.getenv("GEMINI_API_KEY")),
            "cost": "Free tier (1500 req/day)",
        },
        {
            "name": "openai",
            "description": "OpenAI API",
            "available": bool(os.getenv("OPENAI_API_KEY")),
            "cost": "Paid",
        },
        {
            "name": "anthropic",
            "description": "Anthropic Claude API",
            "available": bool(os.getenv("ANTHROPIC_API_KEY")),
            "cost": "Paid",
        },
    ]
    return providers
