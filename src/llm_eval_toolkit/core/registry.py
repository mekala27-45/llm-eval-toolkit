"""Plugin registry for providers, evaluators, and metrics."""

from __future__ import annotations

from typing import Any

_providers: dict[str, type] = {}
_evaluators: dict[str, type] = {}
_metrics: dict[str, Any] = {}


def register_provider(name: str):
    """Decorator to register an LLM provider class."""

    def decorator(cls):
        _providers[name] = cls
        return cls

    return decorator


def register_evaluator(name: str):
    """Decorator to register an evaluator class."""

    def decorator(cls):
        _evaluators[name] = cls
        return cls

    return decorator


def register_metric(name: str):
    """Decorator to register a metric function or class."""

    def decorator(func):
        _metrics[name] = func
        return func

    return decorator


def get_provider(name: str, **kwargs):
    """Get a provider instance by name."""
    if name not in _providers:
        available = ", ".join(_providers.keys()) or "none"
        raise KeyError(f"Provider '{name}' not found. Available: {available}")
    return _providers[name](**kwargs)


def get_evaluator(name: str, **kwargs):
    """Get an evaluator instance by name."""
    if name not in _evaluators:
        available = ", ".join(_evaluators.keys()) or "none"
        raise KeyError(f"Evaluator '{name}' not found. Available: {available}")
    return _evaluators[name](**kwargs)


def get_metric(name: str):
    """Get a metric function by name."""
    if name not in _metrics:
        available = ", ".join(_metrics.keys()) or "none"
        raise KeyError(f"Metric '{name}' not found. Available: {available}")
    return _metrics[name]


def list_providers() -> list[str]:
    return list(_providers.keys())


def list_evaluators() -> list[str]:
    return list(_evaluators.keys())


def list_metrics() -> list[str]:
    return list(_metrics.keys())
