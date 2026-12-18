"""Item difficulty report over per item scores.

Dimension correlation asks whether rubric axes measure different
things. Item difficulty asks which prompts separate models at all.
An item every model aces and an item every model fails both carry no
ranking signal, and a benchmark full of them reports precision it does
not have. This report folds per item score lists into mean, spread,
and pass share, and names saturated, floor, and discriminating items.

Scores are read per item across judges or models. The item count and
score count ride next to every flag, because saturation over two
scores is a rumor, not a finding.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ItemDifficulty:
    """Score shape for one evaluated item."""

    item_id: str
    scores: int
    mean: float | None
    spread: float | None
    pass_share: float | None
    flags: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "scores": self.scores,
            "mean": self.mean,
            "spread": self.spread,
            "pass_share": self.pass_share,
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class ItemDifficultyReport:
    """Saturated, floor, and discriminating items in one set."""

    items: tuple[ItemDifficulty, ...]

    @property
    def saturated(self) -> tuple[str, ...]:
        return tuple(i.item_id for i in self.items if "saturated" in i.flags)

    @property
    def floor_items(self) -> tuple[str, ...]:
        return tuple(i.item_id for i in self.items if "floor" in i.flags)

    @property
    def discriminating(self) -> tuple[str, ...]:
        return tuple(i.item_id for i in self.items if "discriminating" in i.flags)

    def to_dict(self) -> dict:
        return {
            "item_count": len(self.items),
            "saturated": list(self.saturated),
            "floor_items": list(self.floor_items),
            "discriminating": list(self.discriminating),
            "items": [item.to_dict() for item in self.items],
        }

    def to_markdown(self) -> str:
        return (
            "## Item difficulty\n\n"
            f"Items: {len(self.items)}. Saturated: {len(self.saturated)}. "
            f"Floor: {len(self.floor_items)}. "
            f"Discriminating: {len(self.discriminating)}.\n"
        )


def _clean(values: Iterable[Any]) -> list[float]:
    cleaned: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        number = float(value)
        if math.isfinite(number) and 0.0 <= number <= 1.0:
            cleaned.append(number)
    return cleaned


def item_difficulty_report(
    items: Iterable[Mapping[str, Any]],
    *,
    pass_threshold: float = 0.7,
    saturated_mean: float = 0.95,
    floor_mean: float = 0.2,
    discriminating_spread: float = 0.25,
    min_scores: int = 3,
) -> ItemDifficultyReport:
    """Flag saturated, floor, and discriminating items by score shape."""
    measured: list[ItemDifficulty] = []
    for index, row in enumerate(items):
        if not isinstance(row, Mapping):
            raise ValueError("items must be mappings")
        raw_id = row.get("id", row.get("item_id"))
        item_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else f"item-{index}"
        raw_scores = row.get("scores", [])
        scores = _clean(raw_scores if isinstance(raw_scores, Iterable) else [])
        mean = sum(scores) / len(scores) if scores else None
        spread = statistics.pstdev(scores) if len(scores) >= 2 else None
        pass_share = (
            sum(1 for score in scores if score >= pass_threshold) / len(scores) if scores else None
        )
        flags: list[str] = []
        if len(scores) < min_scores:
            flags.append("thin_evidence")
        elif mean is not None and mean >= saturated_mean:
            flags.append("saturated")
        elif mean is not None and mean <= floor_mean:
            flags.append("floor")
        elif spread is not None and spread >= discriminating_spread:
            flags.append("discriminating")
        measured.append(
            ItemDifficulty(item_id, len(scores), mean, spread, pass_share, tuple(flags))
        )
    measured.sort(key=lambda item: (item.mean is None, item.mean or 0.0, item.item_id))
    return ItemDifficultyReport(tuple(measured))
