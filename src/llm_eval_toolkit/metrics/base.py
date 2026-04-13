"""Abstract base class for metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseMetric(ABC):
    """Base class for evaluation metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Metric identifier."""

    @abstractmethod
    def compute(self, **kwargs) -> float:
        """Compute the metric value. Returns 0.0-1.0."""
