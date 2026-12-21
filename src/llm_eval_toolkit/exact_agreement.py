"""Exact agreement report over paired judge labels.

Correlation rewards judges who move together. Exact agreement
rewards judges who land on the same label, which is what a routing
rule consuming the label actually needs. This report pairs labels
per item across two judges into agreement rate, confusion counts,
and the label pairs carrying disagreement.

Labels compare as supplied after trimming. Near labels count as
disagreement, because downstream rules see them as different.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


def _pair_name(pair: tuple[str, str]) -> str:
    """Keep common pairs readable and quote labels that could collide."""
    if any('"' in label or " vs " in f" {label} " or not label.isprintable() for label in pair):
        return " vs ".join(json.dumps(label, ensure_ascii=False) for label in pair)
    return " vs ".join(pair)


@dataclass(frozen=True)
class ExactAgreementReport:
    """Label agreement shape between two judges."""

    paired: int
    agreed: int
    counts: dict[tuple[str, str], int] = field(default_factory=dict)

    @property
    def confusion(self) -> dict[str, int]:
        return {_pair_name(pair): count for pair, count in self.counts.items()}

    @property
    def agreement_rate(self) -> float | None:
        if not self.paired:
            return None
        return self.agreed / self.paired

    @property
    def top_confusion(self) -> str | None:
        disagreements = (pair for pair in self.counts if pair[0] != pair[1])
        top = max(disagreements, key=lambda pair: (self.counts[pair], pair), default=None)
        return _pair_name(top) if top is not None else None

    def to_dict(self) -> dict[str, object]:
        return {
            "paired": self.paired,
            "agreed": self.agreed,
            "agreement_rate": self.agreement_rate,
            "top_confusion": self.top_confusion,
            "confusion": self.confusion,
        }

    def to_markdown(self) -> str:
        rate = self.agreement_rate
        rate_text = "n/a" if rate is None else f"{rate:.1%}"
        top = self.top_confusion
        top_text = "n/a"
        if top is not None:
            top_text = "".join(
                ch if ch.isalnum() or ch in " .-" else f"&#{ord(ch)};" for ch in top
            )
        return (
            "## Exact agreement\n\n"
            f"Paired items: {self.paired}. Agreement: {rate_text}. "
            f"Top confusion: {top_text}.\n"
        )


def exact_agreement_report(
    rows: Iterable[Mapping[str, Any]],
) -> ExactAgreementReport:
    """Pair judge labels per item into agreement measures."""
    counts: dict[tuple[str, str], int] = {}
    paired = 0
    agreed = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("rows must be mappings")
        left = row.get("judge_a", row.get("left"))
        right = row.get("judge_b", row.get("right"))
        if not isinstance(left, str) or not left.strip():
            raise ValueError("rows need judge_a label")
        if not isinstance(right, str) or not right.strip():
            raise ValueError("rows need judge_b label")
        paired += 1
        pair = (left.strip(), right.strip())
        counts[pair] = counts.get(pair, 0) + 1
        if pair[0] == pair[1]:
            agreed += 1
    return ExactAgreementReport(paired, agreed, dict(sorted(counts.items())))
