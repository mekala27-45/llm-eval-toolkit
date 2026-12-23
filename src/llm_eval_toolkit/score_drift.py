"""Score drift report between two evaluation windows.

Band migration tracks items. Drift tracks the distribution: mean
and spread movement between windows, with a standardized shift so a
small move on a tight distribution is not read as noise and a large
move on a wide one is not read as signal.

Windows are score lists as supplied. Item pairing belongs to the
migration report. This one needs no shared items.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreDriftReport:
    """Distribution movement between two score windows."""

    before_count: int
    after_count: int
    before_mean: float | None
    after_mean: float | None
    mean_shift: float | None
    standardized_shift: float | None

    @property
    def direction(self) -> str:
        if self.mean_shift is None or self.mean_shift == 0:
            return "flat"
        return "up" if self.mean_shift > 0 else "down"

    def to_dict(self) -> dict:
        return {
            "before_count": self.before_count,
            "after_count": self.after_count,
            "before_mean": self.before_mean,
            "after_mean": self.after_mean,
            "mean_shift": self.mean_shift,
            "standardized_shift": self.standardized_shift,
            "direction": self.direction,
        }

    def to_markdown(self) -> str:
        shift = self.mean_shift
        shift_text = "n/a" if shift is None else f"{shift:+.3f}"
        return (
            "## Score drift\n\n"
            f"Before: {self.before_count} scores. After: "
            f"{self.after_count} scores. Mean shift: {shift_text} "
            f"({self.direction}).\n"
        )


def _clean(values: Iterable[float], label: str) -> list[float]:
    cleaned = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{label} scores must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{label} scores must be finite")
        cleaned.append(number)
    return cleaned


def score_drift_report(
    before: Iterable[float],
    after: Iterable[float],
) -> ScoreDriftReport:
    """Compare score distributions between two windows."""
    before_values = _clean(before, "before")
    after_values = _clean(after, "after")
    before_mean = statistics.fmean(before_values) if before_values else None
    after_mean = statistics.fmean(after_values) if after_values else None
    shift = None
    standardized = None
    if before_mean is not None and after_mean is not None:
        shift = after_mean - before_mean
        spreads = []
        if len(before_values) > 1:
            spreads.append(statistics.pstdev(before_values))
        if len(after_values) > 1:
            spreads.append(statistics.pstdev(after_values))
        pooled = statistics.fmean(spreads) if spreads else 0.0
        standardized = shift / pooled if pooled > 0 else None
    return ScoreDriftReport(
        before_count=len(before_values),
        after_count=len(after_values),
        before_mean=before_mean,
        after_mean=after_mean,
        mean_shift=shift,
        standardized_shift=standardized,
    )
