"""Abstract base class for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from llm_eval_toolkit.core.models import ModelResponse


class BaseLLMProvider(ABC):
    """Base class for all LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> ModelResponse:
        """Generate a response for the given prompt."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is ready to use."""

    def __repr__(self) -> str:
        status = "available" if self.is_available() else "unavailable"
        return f"<{self.__class__.__name__} ({status})>"
