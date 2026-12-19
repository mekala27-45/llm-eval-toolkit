"""Score band migration report between two evaluation runs.

Mean score movement hides churn. Items crossing band boundaries in
both directions can cancel in the mean while the system changed
underneath. This report pairs item scores across runs, buckets each
run into score bands, and reports the migration matrix with upward
and downward movers named.

Bands are equal width over the supplied score range. Items present
in one run only count as unpaired, never as migration.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BandMigrationReport:
    """Band movement shape between two runs."""

    paired: int
    unpaired: int
    bands: int
    matrix: dict[str, int] = field(default_factory=dict)
    upward: tuple[str, ...] = ()
    downward: tuple[str, ...] = ()

    @property
    def churn_share(self) -> float | None:
        if not self.paired:
            return None
        return (len(self.upward) + len(self.downward)) / self.paired

    def to_dict(self) -> dict:
        return {
            "paired": self.paired,
            "unpaired": self.unpaired,
            "bands": self.bands,
            "matrix": self.matrix,
            "upward": list(self.upward),
            "downward": list(self.downward),
            "churn_share": self.churn_share,
        }

    def to_markdown(self) -> str:
        return (
            "## Score band migration\n\n"
            f"Paired items: {self.paired}. Upward: {len(self.upward)}. "
            f"Downward: {len(self.downward)}. Unpaired: {self.unpaired}.\n"
        )


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def band_migration_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    bands: int = 5,
    low: float = 0.0,
    high: float = 5.0,
) -> BandMigrationReport:
    """Pair run scores per item into a band migration matrix."""
    if bands < 2:
        raise ValueError("bands must be at least 2")
    if high <= low:
        raise ValueError("high must exceed low")
    width = (high - low) / bands

    def band_of(value: float) -> int:
        index = int((value - low) / width)
        return min(max(index, 0), bands - 1)

    matrix: dict[str, int] = {}
    upward: list[str] = []
    downward: list[str] = []
    paired = 0
    unpaired = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("rows must be mappings")
        item = row.get("item")
        if not isinstance(item, str) or not item.strip():
            raise ValueError("rows need an item")
        before = _score(row.get("before", row.get("baseline")))
        after = _score(row.get("after", row.get("variant")))
        if before is None or after is None:
            unpaired += 1
            continue
        paired += 1
        start, end = band_of(before), band_of(after)
        key = f"{start}->{end}"
        matrix[key] = matrix.get(key, 0) + 1
        if end > start:
            upward.append(item)
        elif end < start:
            downward.append(item)
    return BandMigrationReport(
        paired=paired,
        unpaired=unpaired,
        bands=bands,
        matrix=dict(sorted(matrix.items())),
        upward=tuple(sorted(upward)),
        downward=tuple(sorted(downward)),
    )
