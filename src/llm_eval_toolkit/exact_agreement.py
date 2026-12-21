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

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExactAgreementReport:
    """Label agreement shape between two judges."""

    paired: int
    agreed: int
    confusion: dict[str, int] = field(default_factory=dict)

    @property
    def agreement_rate(self) -> float | None:
        if not self.paired:
            return None
        return self.agreed / self.paired

    @property
    def top_confusion(self) -> str | None:
        disagreements = {
            pair: count
            for pair, count in self.confusion.items()
            if pair.split(" vs ")[0] != pair.split(" vs ")[-1]
        }
        if not disagreements:
            return None
        return max(disagreements, key=lambda pair: (disagreements[pair], pair))

    def to_dict(self) -> dict:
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
        return (
            "## Exact agreement\n\n"
            f"Paired items: {self.paired}. Agreement: {rate_text}. "
            f"Top confusion: {self.top_confusion}.\n"
        )


def exact_agreement_report(
    rows: Iterable[Mapping[str, Any]],
) -> ExactAgreementReport:
    """Pair judge labels per item into agreement measures."""
    confusion: dict[str, int] = {}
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
        pair = f"{left.strip()} vs {right.strip()}"
        confusion[pair] = confusion.get(pair, 0) + 1
        if left.strip() == right.strip():
            agreed += 1
    return ExactAgreementReport(paired, agreed, dict(sorted(confusion.items())))
