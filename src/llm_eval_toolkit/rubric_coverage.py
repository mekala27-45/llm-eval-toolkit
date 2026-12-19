"""Rubric coverage report over scored dimensions.

A rubric dimension nobody scores is decoration. A dimension scored
on a tenth of items cannot carry the weight the rubric assigns it.
This report folds per item dimension scores into coverage per
dimension, names thin dimensions, and reports items missing any
dimension.

Coverage counts presence, not quality. A dimension scored everywhere
with one repeated value passes coverage and fails usefulness, which
the correlation report catches separately.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RubricCoverageReport:
    """Dimension coverage shape across scored items."""

    items: int
    coverage: dict[str, int] = field(default_factory=dict)
    thin_dimensions: tuple[str, ...] = ()
    incomplete_items: tuple[str, ...] = ()
    min_coverage: float = 0.8

    def share(self, dimension: str) -> float | None:
        if not self.items:
            return None
        return self.coverage.get(dimension, 0) / self.items

    def to_dict(self) -> dict:
        return {
            "items": self.items,
            "coverage": self.coverage,
            "thin_dimensions": list(self.thin_dimensions),
            "incomplete_items": list(self.incomplete_items),
            "min_coverage": self.min_coverage,
        }

    def to_markdown(self) -> str:
        return (
            "## Rubric coverage\n\n"
            f"Items: {self.items}. Dimensions: {len(self.coverage)}. "
            f"Thin dimensions: {len(self.thin_dimensions)}. "
            f"Incomplete items: {len(self.incomplete_items)}.\n"
        )


def rubric_coverage_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    dimensions: Iterable[str] | None = None,
    min_coverage: float = 0.8,
) -> RubricCoverageReport:
    """Fold dimension scores per item into coverage measures."""
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be within (0, 1]")
    expected = set(dimensions) if dimensions is not None else None
    coverage: dict[str, int] = {}
    incomplete: list[str] = []
    items = 0
    seen_dimensions: set[str] = set()
    parsed: list[tuple[str, set[str]]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("rows must be mappings")
        item = row.get("item")
        if not isinstance(item, str) or not item.strip():
            raise ValueError("rows need an item")
        scores = row.get("scores", row.get("dimensions"))
        if not isinstance(scores, Mapping):
            raise ValueError("rows need a scores mapping")
        present = {str(name) for name, value in scores.items() if value is not None}
        items += 1
        seen_dimensions |= present
        for name in present:
            coverage[name] = coverage.get(name, 0) + 1
        parsed.append((item, present))
    universe = expected if expected is not None else seen_dimensions
    for name in universe:
        coverage.setdefault(name, 0)
    for item, present in parsed:
        if universe - present:
            incomplete.append(item)
    thin = tuple(
        sorted(name for name in universe if items and coverage.get(name, 0) / items < min_coverage)
    )
    return RubricCoverageReport(
        items=items,
        coverage=dict(sorted(coverage.items())),
        thin_dimensions=thin,
        incomplete_items=tuple(sorted(incomplete)),
        min_coverage=float(min_coverage),
    )
