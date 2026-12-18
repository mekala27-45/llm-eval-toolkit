"""Score distribution summary and drift between two score sets.

A mean score can hold steady while the shape underneath it rots:
fewer excellent answers, more barely passing ones, same average. This
module summarizes a score set with percentiles and a fixed bucket
histogram, then compares two sets with population stability index
over those buckets. PSI near zero means the shape held. A large PSI
means the current scores come from a different distribution than the
baseline, which is the early warning a mean cannot give.

Buckets are fixed edges over [0, 1] so two summaries are always
comparable. Empty buckets get a small floor in the PSI sum instead of
dividing by zero, and the floor is reported in the result.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
PSI_FLOOR = 0.0001


def _clean_scores(scores: Iterable[float]) -> list[float]:
    cleaned: list[float] = []
    for score in scores:
        if isinstance(score, bool) or not isinstance(score, int | float):
            raise ValueError("scores must be numeric")
        value = float(score)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("scores must be finite and within [0, 1]")
        cleaned.append(value)
    return cleaned


def _percentile(sorted_scores: list[float], fraction: float) -> float | None:
    if not sorted_scores:
        return None
    if len(sorted_scores) == 1:
        return sorted_scores[0]
    position = fraction * (len(sorted_scores) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_scores[int(position)]
    weight = position - lower
    return sorted_scores[lower] * (1 - weight) + sorted_scores[upper] * weight


@dataclass(frozen=True)
class DistributionSummary:
    """Percentiles and bucket shares for one score set."""

    count: int
    mean: float | None
    p10: float | None
    p25: float | None
    median: float | None
    p75: float | None
    p90: float | None
    bucket_edges: tuple[float, ...]
    bucket_shares: tuple[float, ...]

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "mean": self.mean,
            "p10": self.p10,
            "p25": self.p25,
            "median": self.median,
            "p75": self.p75,
            "p90": self.p90,
            "bucket_edges": list(self.bucket_edges),
            "bucket_shares": list(self.bucket_shares),
        }


def summarize_distribution(
    scores: Iterable[float],
    *,
    edges: Iterable[float] = DEFAULT_EDGES,
) -> DistributionSummary:
    """Summarize scores with percentiles and fixed bucket shares."""
    bucket_edges = tuple(float(edge) for edge in edges)
    if len(bucket_edges) < 2 or any(
        bucket_edges[i] >= bucket_edges[i + 1] for i in range(len(bucket_edges) - 1)
    ):
        raise ValueError("bucket edges must be strictly increasing")
    if bucket_edges[0] > 0.0 or bucket_edges[-1] < 1.0:
        raise ValueError("bucket edges must cover [0, 1]")
    values = sorted(_clean_scores(scores))
    counts = [0] * (len(bucket_edges) - 1)
    for value in values:
        for index in range(len(bucket_edges) - 1):
            low, high = bucket_edges[index], bucket_edges[index + 1]
            if low <= value < high or (index == len(bucket_edges) - 2 and value == high):
                counts[index] += 1
                break
    total = len(values)
    shares = tuple(count / total if total else 0.0 for count in counts)
    return DistributionSummary(
        count=total,
        mean=sum(values) / total if total else None,
        p10=_percentile(values, 0.10),
        p25=_percentile(values, 0.25),
        median=_percentile(values, 0.50),
        p75=_percentile(values, 0.75),
        p90=_percentile(values, 0.90),
        bucket_edges=bucket_edges,
        bucket_shares=shares,
    )


@dataclass(frozen=True)
class DistributionDrift:
    """Population stability index and shape movement between two sets."""

    baseline: DistributionSummary
    current: DistributionSummary
    psi: float | None
    band: str

    def to_dict(self) -> dict:
        return {
            "psi": self.psi,
            "band": self.band,
            "psi_floor": PSI_FLOOR,
            "baseline": self.baseline.to_dict(),
            "current": self.current.to_dict(),
        }

    def to_markdown(self) -> str:
        psi_text = "n/a" if self.psi is None else f"{self.psi:.3f}"
        return (
            "## Score distribution drift\n\n"
            f"Population stability index: {psi_text} ({self.band}). "
            f"Baseline cases: {self.baseline.count}. "
            f"Current cases: {self.current.count}.\n"
        )


def _band(psi: float | None) -> str:
    if psi is None:
        return "unknown"
    if psi < 0.1:
        return "stable"
    if psi < 0.25:
        return "watch"
    return "shifted"


def distribution_drift(
    baseline_scores: Iterable[float],
    current_scores: Iterable[float],
    *,
    edges: Iterable[float] = DEFAULT_EDGES,
) -> DistributionDrift:
    """Compare two score sets by bucket population stability index."""
    bucket_edges = tuple(float(edge) for edge in edges)
    baseline = summarize_distribution(baseline_scores, edges=bucket_edges)
    current = summarize_distribution(current_scores, edges=bucket_edges)
    if baseline.count == 0 or current.count == 0:
        return DistributionDrift(baseline, current, None, "unknown")
    psi = 0.0
    for base_share, current_share in zip(
        baseline.bucket_shares, current.bucket_shares, strict=True
    ):
        base = max(base_share, PSI_FLOOR)
        now = max(current_share, PSI_FLOOR)
        psi += (now - base) * math.log(now / base)
    return DistributionDrift(baseline, current, psi, _band(psi))
