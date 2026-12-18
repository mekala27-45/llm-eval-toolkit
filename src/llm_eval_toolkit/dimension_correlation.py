"""Rubric dimension correlation over scored items.

A rubric with six dimensions only earns its keep when the dimensions
measure different things. Two dimensions that move in lockstep are one
judgment counted twice, and a dimension that never moves is a
constant wearing a score. This report computes pairwise Pearson
correlation between dimension score series, names near duplicate
pairs, and flags flat dimensions whose variance is too small to
separate any two answers.

Correlation needs paired observations. Items missing a dimension are
skipped for that pair and the pair count is reported next to every
coefficient, so a strong number built on four items reads as what it
is.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DimensionPair:
    """Correlation between two rubric dimensions."""

    left: str
    right: str
    correlation: float | None
    pairs: int

    def to_dict(self) -> dict:
        return {
            "left": self.left,
            "right": self.right,
            "correlation": self.correlation,
            "pairs": self.pairs,
        }


@dataclass(frozen=True)
class CorrelationReport:
    """Pairwise dimension correlation with redundancy flags."""

    dimensions: tuple[str, ...]
    pairs: tuple[DimensionPair, ...]
    flat_dimensions: tuple[str, ...]
    redundancy_threshold: float

    @property
    def redundant_pairs(self) -> tuple[DimensionPair, ...]:
        return tuple(
            pair
            for pair in self.pairs
            if pair.correlation is not None and abs(pair.correlation) >= self.redundancy_threshold
        )

    def to_dict(self) -> dict:
        return {
            "dimensions": list(self.dimensions),
            "pairs": [pair.to_dict() for pair in self.pairs],
            "flat_dimensions": list(self.flat_dimensions),
            "redundant_pairs": [pair.to_dict() for pair in self.redundant_pairs],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Rubric dimension correlation",
            "",
            f"Dimensions: {len(self.dimensions)}. "
            f"Redundant pairs: {len(self.redundant_pairs)}. "
            f"Flat dimensions: {len(self.flat_dimensions)}.",
        ]
        for pair in self.redundant_pairs:
            lines.append(
                f"- {pair.left} and {pair.right}: {pair.correlation:.3f} "
                f"over {pair.pairs} items"
            )
        return "\n".join(lines) + "\n"


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if denom_x == 0 or denom_y == 0:
        return None
    return numerator / (denom_x * denom_y)


def dimension_correlation(
    items: Iterable[Mapping[str, Any]],
    *,
    dimensions: Iterable[str] | None = None,
    redundancy_threshold: float = 0.9,
    flat_stddev: float = 0.01,
) -> CorrelationReport:
    """Correlate rubric dimensions across scored items."""
    if not 0.0 <= redundancy_threshold <= 1.0:
        raise ValueError("redundancy_threshold must be within [0, 1]")
    rows = list(items)
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("items must be mappings")
    if dimensions is None:
        found: set[str] = set()
        for row in rows:
            scores = row.get("scores", row)
            if isinstance(scores, Mapping):
                found.update(str(key) for key in scores)
        names = tuple(sorted(found))
    else:
        names = tuple(dict.fromkeys(dimensions))

    series: dict[str, list[float | None]] = {name: [] for name in names}
    for row in rows:
        scores = row.get("scores", row)
        for name in names:
            value = scores.get(name) if isinstance(scores, Mapping) else None
            if isinstance(value, bool) or not isinstance(value, int | float):
                series[name].append(None)
            else:
                number = float(value)
                series[name].append(number if math.isfinite(number) else None)

    flat: list[str] = []
    for name in names:
        values = [v for v in series[name] if v is not None]
        if len(values) >= 2:
            mean = sum(values) / len(values)
            stddev = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
            if stddev <= flat_stddev:
                flat.append(name)

    pairs: list[DimensionPair] = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            paired = [
                (x, y)
                for x, y in zip(series[left], series[right], strict=True)
                if x is not None and y is not None
            ]
            pairs.append(
                DimensionPair(
                    left,
                    right,
                    _pearson([x for x, _ in paired], [y for _, y in paired]),
                    len(paired),
                )
            )
    return CorrelationReport(names, tuple(pairs), tuple(flat), redundancy_threshold)
