"""Judge leniency report over per judge scores.

Agreement statistics say judges move together. Leniency says where
each judge sits. A judge scoring half a point above the cohort on
the same items inflates every system it grades, and rotating judges
between runs turns that offset into fake progress. This report
centers each judge against the cohort mean on shared items and flags
judges whose offset clears a threshold.

Offsets use shared items only. A judge grading easier items is not
lenient, and this report refuses to call it that.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class JudgeOffset:
    """One judge mean offset against the cohort on shared items."""

    judge: str
    items: int
    mean_score: float
    offset: float

    def to_dict(self) -> dict:
        return {
            "judge": self.judge,
            "items": self.items,
            "mean_score": self.mean_score,
            "offset": self.offset,
        }


@dataclass(frozen=True)
class JudgeLeniencyReport:
    """Judge offsets against the cohort, most lenient first."""

    judges: tuple[JudgeOffset, ...] = field(default_factory=tuple)
    threshold: float = 0.25

    @property
    def lenient(self) -> tuple[str, ...]:
        return tuple(j.judge for j in self.judges if j.offset >= self.threshold)

    @property
    def harsh(self) -> tuple[str, ...]:
        return tuple(j.judge for j in self.judges if j.offset <= -self.threshold)

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "lenient": list(self.lenient),
            "harsh": list(self.harsh),
            "judges": [j.to_dict() for j in self.judges],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Judge leniency",
            "",
            f"Judges: {len(self.judges)}. Lenient: {len(self.lenient)}. Harsh: {len(self.harsh)}.",
            "",
        ]
        for judge in self.judges:
            lines.append(f"- {judge.judge}: offset {judge.offset:+.3f}")
        return "\n".join(lines) + "\n"


def judge_leniency_report(
    scores: Iterable[Mapping[str, Any]],
    *,
    threshold: float = 0.25,
    min_items: int = 3,
) -> JudgeLeniencyReport:
    """Center each judge against the cohort mean on shared items.

    Each judge/item pair has one score. Identical retries are ignored;
    conflicting scores raise ValueError. Judges below min_items still
    contribute to the cohort mean on the items they rated.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if min_items < 1:
        raise ValueError("min_items must be at least 1")
    by_item: dict[str, dict[str, float]] = {}
    for row in scores:
        if not isinstance(row, Mapping):
            raise ValueError("scores must be mappings")
        judge = row.get("judge")
        item = row.get("item")
        value = row.get("score")
        if not isinstance(judge, str) or not judge.strip():
            raise ValueError("score rows need a judge")
        if not isinstance(item, str) or not item.strip():
            raise ValueError("score rows need an item")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("score rows need a numeric score")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("scores must be finite")
        item_scores = by_item.setdefault(item, {})
        if judge in item_scores:
            if item_scores[judge] != number:
                raise ValueError(f"conflicting scores for judge {judge!r} on item {item!r}")
            continue
        item_scores[judge] = number

    offsets: dict[str, list[float]] = {}
    means: dict[str, list[float]] = {}
    for item in sorted(by_item):
        item_scores = by_item[item]
        if len(item_scores) < 2:
            continue
        cohort = statistics.fmean(item_scores[judge] for judge in sorted(item_scores))
        for judge, value in item_scores.items():
            offsets.setdefault(judge, []).append(value - cohort)
            means.setdefault(judge, []).append(value)

    judges = tuple(
        sorted(
            (
                JudgeOffset(
                    judge=judge,
                    items=len(values),
                    mean_score=statistics.fmean(means[judge]),
                    offset=statistics.fmean(values),
                )
                for judge, values in offsets.items()
                if len(values) >= min_items
            ),
            key=lambda j: (-j.offset, j.judge),
        )
    )
    return JudgeLeniencyReport(judges, float(threshold))
