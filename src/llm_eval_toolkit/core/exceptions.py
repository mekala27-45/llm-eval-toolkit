"""Custom exception hierarchy for LLM Eval Toolkit."""


class LLMEvalError(Exception):
    """Base exception for all toolkit errors."""


class ProviderError(LLMEvalError):
    """Raised when an LLM provider fails."""


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is not available (missing API key, etc.)."""


class EvaluatorError(LLMEvalError):
    """Raised when an evaluator fails."""


class RubricError(LLMEvalError):
    """Raised when a rubric is invalid or cannot be loaded."""


class DatasetError(LLMEvalError):
    """Raised when a dataset cannot be loaded or is invalid."""


class ConfigError(LLMEvalError):
    """Raised when configuration is invalid."""


class ReporterError(LLMEvalError):
    """Raised when report generation fails."""
