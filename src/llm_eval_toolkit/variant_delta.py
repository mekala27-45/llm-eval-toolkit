"""Prompt variant delta report over paired item scores.

A prompt change ships on a mean improvement. The paired delta shows
whether that mean is broad or carried by a few items while most
items quietly regress. This report pairs baseline and variant scores
per item and reports win, loss, and tie counts, mean delta, and the
worst regressions by item.

Unpaired items are counted apart. Comparing means over different
item sets manufactures deltas from item difficulty.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VariantDeltaReport:
    """Paired score movement between two prompt variants."""

    paired: int
    unpaired: int
    wins: int
    losses: int
    ties: int
    mean_delta: float | None
    worst_regressions: tuple[tuple[str, float], ...] = field(default_factory=tuple)

    @property
    def win_share(self) -> float | None:
        if not self.paired:
            return None
        return self.wins / self.paired

    def to_dict(self) -> dict:
        return {
            "paired": self.paired,
            "unpaired": self.unpaired,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_share": self.win_share,
            "mean_delta": self.mean_delta,
            "worst_regressions": [list(pair) for pair in self.worst_regressions],
        }

    def to_markdown(self) -> str:
        delta = self.mean_delta
        delta_text = "n/a" if delta is None else f"{delta:+.3f}"
        return (
            "## Prompt variant delta\n\n"
            f"Paired items: {self.paired}. Wins: {self.wins}. "
            f"Losses: {self.losses}. Ties: {self.ties}. "
            f"Mean delta: {delta_text}.\n"
        )


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def variant_delta_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    epsilon: float = 1e-9,
    worst_limit: int = 5,
) -> VariantDeltaReport:
    """Pair baseline and variant scores per item into delta measures."""
    if epsilon < 0:
        raise ValueError("epsilon must be non negative")
    deltas: list[tuple[str, float]] = []
    unpaired = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("rows must be mappings")
        item = row.get("item")
        if not isinstance(item, str) or not item.strip():
            raise ValueError("rows need an item")
        baseline = _score(row.get("baseline"))
        variant = _score(row.get("variant"))
        if baseline is None or variant is None:
            unpaired += 1
            continue
        deltas.append((item, variant - baseline))
    wins = sum(1 for _, delta in deltas if delta > epsilon)
    losses = sum(1 for _, delta in deltas if delta < -epsilon)
    ties = len(deltas) - wins - losses
    worst = tuple(
        sorted(
            (pair for pair in deltas if pair[1] < -epsilon),
            key=lambda pair: pair[1],
        )[:worst_limit]
    )
    return VariantDeltaReport(
        paired=len(deltas),
        unpaired=unpaired,
        wins=wins,
        losses=losses,
        ties=ties,
        mean_delta=statistics.fmean(d for _, d in deltas) if deltas else None,
        worst_regressions=worst,
    )
