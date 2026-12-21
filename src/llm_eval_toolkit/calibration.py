"""Calibration report over predicted confidence and outcomes.

A judge or classifier that says 90 percent should be right 90
percent of the time. Calibration bins predictions by confidence and
compares mean confidence with observed accuracy per bin, reporting
expected calibration error and the worst bin.

Bins with no predictions are named empty instead of interpolated.
Confidence outside the unit range is rejected, not clamped, because
a clamped score hides a broken producer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalibrationBin:
    """Confidence versus accuracy for one bin."""

    lower: float
    upper: float
    count: int
    mean_confidence: float | None
    accuracy: float | None

    @property
    def gap(self) -> float | None:
        if self.mean_confidence is None or self.accuracy is None:
            return None
        return self.mean_confidence - self.accuracy

    def to_dict(self) -> dict:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "gap": self.gap,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Calibration shape across confidence bins."""

    predictions: int
    bins: tuple[CalibrationBin, ...] = field(default_factory=tuple)
    expected_calibration_error: float | None = None

    @property
    def worst_bin(self) -> CalibrationBin | None:
        filled = [item for item in self.bins if item.gap is not None]
        if not filled:
            return None
        return max(filled, key=lambda item: abs(item.gap or 0.0))

    def to_dict(self) -> dict:
        worst = self.worst_bin
        return {
            "predictions": self.predictions,
            "expected_calibration_error": self.expected_calibration_error,
            "worst_bin": worst.to_dict() if worst else None,
            "bins": [item.to_dict() for item in self.bins],
        }

    def to_markdown(self) -> str:
        error = self.expected_calibration_error
        error_text = "n/a" if error is None else f"{error:.3f}"
        return (
            "## Calibration\n\n"
            f"Predictions: {self.predictions}. Expected calibration "
            f"error: {error_text}.\n"
        )


def calibration_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    bins: int = 10,
) -> CalibrationReport:
    """Bin confidence against outcomes into calibration measures."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    counts = [0] * bins
    confidence_sums = [0.0] * bins
    correct = [0] * bins
    total = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("rows must be mappings")
        confidence = row.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, int | float):
            raise ValueError("rows need a numeric confidence")
        value = float(confidence)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        outcome = row.get("correct", row.get("outcome"))
        if not isinstance(outcome, bool):
            raise ValueError("rows need a boolean correct")
        index = min(int(value * bins), bins - 1)
        counts[index] += 1
        confidence_sums[index] += value
        correct[index] += int(outcome)
        total += 1
    report_bins = []
    weighted_gap = 0.0
    for index in range(bins):
        count = counts[index]
        mean_confidence = confidence_sums[index] / count if count else None
        accuracy = correct[index] / count if count else None
        report_bins.append(
            CalibrationBin(
                lower=index / bins,
                upper=(index + 1) / bins,
                count=count,
                mean_confidence=mean_confidence,
                accuracy=accuracy,
            )
        )
        if count and total:
            weighted_gap += (count / total) * abs((mean_confidence or 0.0) - (accuracy or 0.0))
    return CalibrationReport(
        predictions=total,
        bins=tuple(report_bins),
        expected_calibration_error=weighted_gap if total else None,
    )
