"""Calibration of evaluation scores against pass outcomes.

A score is only useful as a confidence signal when it means what it says:
items scored near 0.8 should pass about 80 percent of the time. This module
bins scored items by score, compares each bin mean score with the observed
pass rate (the reliability table), and summarizes the mismatch as the
expected calibration error (ECE), the count-weighted mean absolute gap
between bin mean score and bin pass rate. The maximum calibration error
(MCE) and the Brier score are reported alongside, since ECE alone can hide
one badly miscalibrated bin or reward a constant base-rate score.

Scores must lie in [0, 1] and are read as predicted pass probabilities.
Bins are equal width by default; the last bin includes its upper edge so a
score of exactly 1.0 is counted. Empty bins stay in the table with ``None``
statistics instead of being dropped, so gaps in score coverage stay visible.

The module uses only the standard library. Items may be ``(score, passed)``
pairs, mappings with ``score`` and ``passed`` keys, or objects with those
attributes, so results from any evaluator can be checked without reshaping.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CalibrationReport",
    "ReliabilityBin",
    "calibration_report",
    "calibration_report_from_scores",
]


@dataclass(frozen=True)
class ReliabilityBin:
    """One score bin: mean predicted score versus observed pass rate."""

    lower: float
    upper: float
    count: int
    mean_score: float | None
    pass_rate: float | None

    @property
    def gap(self) -> float | None:
        """Pass rate minus mean score; positive means underconfident."""
        if self.mean_score is None or self.pass_rate is None:
            return None
        return self.pass_rate - self.mean_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "mean_score": self.mean_score,
            "pass_rate": self.pass_rate,
            "gap": self.gap,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Reliability table plus ECE, MCE, and Brier score for one run."""

    count: int
    mean_score: float
    pass_rate: float
    expected_calibration_error: float
    maximum_calibration_error: float
    brier_score: float
    bins: tuple[ReliabilityBin, ...]

    @property
    def worst_bin(self) -> ReliabilityBin | None:
        """Largest absolute gap among occupied bins, ties in bin order."""
        occupied = [bin_ for bin_ in self.bins if bin_.gap is not None]
        return max(occupied, key=lambda bin_: abs(bin_.gap or 0.0), default=None)

    def to_markdown(self) -> str:
        """Render the existing Markdown reliability report."""
        from llm_eval_toolkit.reporters.calibration_reporter import (
            generate_calibration_markdown_report,
        )

        return generate_calibration_markdown_report(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_score": self.mean_score,
            "pass_rate": self.pass_rate,
            "expected_calibration_error": self.expected_calibration_error,
            "maximum_calibration_error": self.maximum_calibration_error,
            "brier_score": self.brier_score,
            "bins": [bin_.to_dict() for bin_ in self.bins],
        }


def _validate_score(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"score must be a number in [0, 1], got {value!r}")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"score must be finite and in [0, 1], got {value!r}")
    return score


def _validate_outcome(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise TypeError(f"passed must be a bool or 0/1, got {value!r}")


def _coerce_item(item: Any) -> tuple[float, bool]:
    if isinstance(item, Mapping):
        if "score" not in item or "passed" not in item:
            raise TypeError("mapping items need score and passed keys")
        return _validate_score(item["score"]), _validate_outcome(item["passed"])
    if isinstance(item, Sequence) and not isinstance(item, str | bytes):
        if len(item) != 2:
            raise TypeError("pair items must hold exactly (score, passed)")
        return _validate_score(item[0]), _validate_outcome(item[1])
    if hasattr(item, "score") and hasattr(item, "passed"):
        return _validate_score(item.score), _validate_outcome(item.passed)
    raise TypeError(
        "items must be (score, passed) pairs, mappings, or objects "
        "with score and passed attributes"
    )


def _bin_edges(n_bins: int, bin_edges: Sequence[float] | None) -> list[float]:
    if bin_edges is not None:
        if n_bins != 10:
            raise ValueError("pass either n_bins or bin_edges, not both")
        edges = [_validate_score(edge) for edge in bin_edges]
        if len(edges) < 2 or edges[0] != 0.0 or edges[-1] != 1.0:
            raise ValueError("bin_edges must start at 0.0 and end at 1.0")
        if any(upper <= lower for lower, upper in zip(edges, edges[1:], strict=False)):
            raise ValueError("bin_edges must be strictly increasing")
        return edges
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    return [index / n_bins for index in range(n_bins + 1)]


def _build(pairs: list[tuple[float, bool]], edges: list[float]) -> CalibrationReport:
    if not pairs:
        raise ValueError("at least one scored item is required")
    bin_count = len(edges) - 1
    counts = [0] * bin_count
    score_sums = [0.0] * bin_count
    pass_counts = [0] * bin_count
    for score, passed in pairs:
        # Last bin is closed on both ends so a score of 1.0 lands in it.
        index = bin_count - 1
        for candidate in range(bin_count):
            if edges[candidate] <= score < edges[candidate + 1]:
                index = candidate
                break
        counts[index] += 1
        score_sums[index] += score
        pass_counts[index] += int(passed)

    bins = tuple(
        ReliabilityBin(
            lower=edges[index],
            upper=edges[index + 1],
            count=counts[index],
            mean_score=score_sums[index] / counts[index] if counts[index] else None,
            pass_rate=pass_counts[index] / counts[index] if counts[index] else None,
        )
        for index in range(bin_count)
    )
    total = len(pairs)
    gaps = [abs(bin_.gap) for bin_ in bins if bin_.gap is not None]
    return CalibrationReport(
        count=total,
        mean_score=math.fsum(score for score, _ in pairs) / total,
        pass_rate=sum(int(passed) for _, passed in pairs) / total,
        expected_calibration_error=math.fsum(
            bin_.count / total * abs(bin_.gap or 0.0) for bin_ in bins
        ),
        maximum_calibration_error=max(gaps) if gaps else 0.0,
        brier_score=math.fsum((score - int(passed)) ** 2 for score, passed in pairs) / total,
        bins=bins,
    )


def calibration_report(
    items: Iterable[Any],
    *,
    n_bins: int = 10,
    bin_edges: Sequence[float] | None = None,
) -> CalibrationReport:
    """Build a calibration report from scored pass/fail items.

    Each item is a ``(score, passed)`` pair, a mapping with ``score`` and
    ``passed`` keys, or an object with those attributes. Scores are read as
    predicted pass probabilities in [0, 1]. Bins are equal width unless
    explicit ``bin_edges`` (starting at 0.0, ending at 1.0) are given.
    """
    edges = _bin_edges(n_bins, bin_edges)
    return _build([_coerce_item(item) for item in items], edges)


def calibration_report_from_scores(
    scores: Sequence[float],
    outcomes: Sequence[bool],
    *,
    n_bins: int = 10,
    bin_edges: Sequence[float] | None = None,
) -> CalibrationReport:
    """Build a calibration report from parallel score and outcome sequences."""
    if len(scores) != len(outcomes):
        raise ValueError(f"scores and outcomes must align, got {len(scores)} and {len(outcomes)}")
    return calibration_report(
        zip(scores, outcomes, strict=True), n_bins=n_bins, bin_edges=bin_edges
    )
