"""Agreement statistics for two judges rating the same items.

Percent agreement alone flatters judges who mostly pick one label, so this
module reports it next to Cohen kappa, which corrects observed agreement
for the agreement expected from each judge label distribution alone. The
confusion counts and per label breakdown show where disagreement sits,
which a single kappa value hides. A bootstrap interval over items gives a
sense of how much of the kappa value is sampling noise.

Labels may be any hashable values, such as strings, integers, or booleans.
Both sequences must cover the same items in the same order. Empty input
and mismatched lengths raise ``ValueError`` rather than returning a
misleading zero. When both judges use a single shared label, expected
agreement is 1 and kappa is undefined. For compatibility the point score
uses 1.0 in this case. Bootstrap intervals exclude such draws.
When each judge uses a single different label, kappa is 0.0.

The module uses only the standard library.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BootstrapInterval",
    "JudgeAgreementReport",
    "LabelAgreement",
    "bootstrap_kappa_interval",
    "cohen_kappa",
    "confusion_counts",
    "judge_agreement_report",
    "observed_agreement",
    "per_label_agreement",
    "percent_agreement",
]


@dataclass(frozen=True)
class LabelAgreement:
    """Agreement detail for one label.

    ``support`` counts items where at least one judge used the label and
    ``agreed`` counts items where both did. ``agreement_rate`` is agreed
    over support, a Jaccard style rate that stays defined for every label
    that appears. ``rate_given_a`` and ``rate_given_b`` condition on one
    judge using the label and are ``None`` when that judge never did.
    """

    label: Hashable
    count_a: int
    count_b: int
    support: int
    agreed: int
    agreement_rate: float
    rate_given_a: float | None
    rate_given_b: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": str(self.label),
            "count_a": self.count_a,
            "count_b": self.count_b,
            "support": self.support,
            "agreed": self.agreed,
            "agreement_rate": self.agreement_rate,
            "rate_given_a": self.rate_given_a,
            "rate_given_b": self.rate_given_b,
        }


@dataclass(frozen=True)
class BootstrapInterval:
    """Kappa point score and percentile bounds over defined paired draws."""

    estimate: float
    lower: float | None
    upper: float | None
    confidence: float
    resamples: int
    seed: int
    undefined_resamples: int = 0

    @property
    def undefined_fraction(self) -> float:
        return self.undefined_resamples / self.resamples

    @property
    def interval_basis(self) -> str:
        if self.undefined_resamples == self.resamples:
            return "unavailable"
        if self.undefined_resamples:
            return "conditional_on_defined"
        return "all_resamples"

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
            "resamples": self.resamples,
            "undefined_resamples": self.undefined_resamples,
            "undefined_fraction": self.undefined_fraction,
            "interval_basis": self.interval_basis,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class JudgeAgreementReport:
    """Full agreement summary for two judges over the same items."""

    count: int
    labels: tuple[Hashable, ...]
    observed_agreement: float
    percent_agreement: float
    expected_agreement: float
    cohen_kappa: float
    confusion: dict[Hashable, dict[Hashable, int]]
    per_label: tuple[LabelAgreement, ...]
    bootstrap: BootstrapInterval | None

    def to_dict(self) -> dict[str, Any]:
        """Export string labels without silently dropping confusion counts.

        Distinct native labels must have distinct string forms, because
        JSON object keys are strings.
        """
        if len({str(label) for label in self.labels}) != len(self.labels):
            raise ValueError("distinct labels have the same string representation")
        return {
            "count": self.count,
            "labels": [str(label) for label in self.labels],
            "observed_agreement": self.observed_agreement,
            "percent_agreement": self.percent_agreement,
            "expected_agreement": self.expected_agreement,
            "cohen_kappa": self.cohen_kappa,
            "confusion": {
                str(row): {str(col): n for col, n in cols.items()}
                for row, cols in self.confusion.items()
            },
            "per_label": [entry.to_dict() for entry in self.per_label],
            "bootstrap": self.bootstrap.to_dict() if self.bootstrap else None,
        }


def _validate(
    labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]
) -> tuple[list[Hashable], list[Hashable]]:
    a = list(labels_a)
    b = list(labels_b)
    if len(a) != len(b):
        raise ValueError(f"label sequences differ in length: {len(a)} versus {len(b)}")
    if not a:
        raise ValueError("agreement needs at least one rated item")
    return a, b


def _labels_in_order(a: list[Hashable], b: list[Hashable]) -> list[Hashable]:
    seen: dict[Hashable, None] = {}
    for label in a:
        seen.setdefault(label)
    for label in b:
        seen.setdefault(label)
    return list(seen)


def _expected_agreement(a: list[Hashable], b: list[Hashable], labels: list[Hashable]) -> float:
    n = len(a)
    total = 0.0
    for label in labels:
        total += (a.count(label) / n) * (b.count(label) / n)
    return total


def _kappa_from_pairs(pairs: list[tuple[Hashable, Hashable]]) -> float | None:
    a = [pair[0] for pair in pairs]
    b = [pair[1] for pair in pairs]
    labels = _labels_in_order(a, b)
    observed = sum(1 for x, y in pairs if x == y) / len(pairs)
    expected = _expected_agreement(a, b, labels)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def _point_kappa(pairs: list[tuple[Hashable, Hashable]]) -> float:
    # Keep the historical single-label convention out of the bootstrap distribution.
    value = _kappa_from_pairs(pairs)
    return 1.0 if value is None else value


def observed_agreement(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Fraction of items where both judges chose the same label, in [0, 1]."""
    a, b = _validate(labels_a, labels_b)
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def percent_agreement(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Observed agreement as a percentage in [0, 100]."""
    return 100.0 * observed_agreement(labels_a, labels_b)


def cohen_kappa(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Cohen kappa for two judges: 1 is perfect, 0 is chance level."""
    a, b = _validate(labels_a, labels_b)
    return _point_kappa(list(zip(a, b)))


def confusion_counts(
    labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]
) -> dict[Hashable, dict[Hashable, int]]:
    """Counts by label pair, rows for judge A and columns for judge B.

    Every observed label appears as both a row and a column, with zero
    counts filled in, so the shape stays stable across runs.
    """
    a, b = _validate(labels_a, labels_b)
    labels = _labels_in_order(a, b)
    counts: dict[Hashable, dict[Hashable, int]] = {
        row: {col: 0 for col in labels} for row in labels
    }
    for x, y in zip(a, b):
        counts[x][y] += 1
    return counts


def per_label_agreement(
    labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]
) -> tuple[LabelAgreement, ...]:
    """One agreement entry per observed label, in first seen order."""
    a, b = _validate(labels_a, labels_b)
    labels = _labels_in_order(a, b)
    entries = []
    for label in labels:
        count_a = a.count(label)
        count_b = b.count(label)
        agreed = sum(1 for x, y in zip(a, b) if x == label and y == label)
        support = count_a + count_b - agreed
        entries.append(
            LabelAgreement(
                label=label,
                count_a=count_a,
                count_b=count_b,
                support=support,
                agreed=agreed,
                agreement_rate=agreed / support if support else 0.0,
                rate_given_a=agreed / count_a if count_a else None,
                rate_given_b=agreed / count_b if count_b else None,
            )
        )
    return tuple(entries)


def bootstrap_kappa_interval(
    labels_a: Sequence[Hashable],
    labels_b: Sequence[Hashable],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 20261218,
) -> BootstrapInterval:
    """Percentile bootstrap interval for kappa, resampling items.

    The seed is fixed by default so repeated runs on the same labels give
    the same interval. Draws with one shared label count toward the
    undefined fraction only. If all draws are undefined, both bounds
    are None. The estimate retains the point score convention.

    If the percentile ranks cross, use the middle draw (or the two
    middle draws) to keep the interval centered on the sample median.
    """
    a, b = _validate(labels_a, labels_b)
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between 0 and 1, exclusive")
    pairs = list(zip(a, b))
    estimate = _point_kappa(pairs)
    rng = random.Random(seed)
    n = len(pairs)
    values = []
    for _ in range(resamples):
        value = _kappa_from_pairs([pairs[rng.randrange(n)] for _ in range(n)])
        if value is not None:
            values.append(value)

    defined = len(values)
    lower = upper = None
    if defined:
        values.sort()
        tail = (1.0 - confidence) / 2.0
        low = int(tail * defined)
        high = int((1.0 - tail) * defined) - 1
        if high < low:
            low, high = (defined - 1) // 2, defined // 2
        lower, upper = values[low], values[high]
    return BootstrapInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=confidence,
        resamples=resamples,
        undefined_resamples=resamples - defined,
        seed=seed,
    )


def judge_agreement_report(
    labels_a: Sequence[Hashable],
    labels_b: Sequence[Hashable],
    *,
    bootstrap_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 20261218,
) -> JudgeAgreementReport:
    """Build the full report. Pass ``bootstrap_resamples=0`` to skip it."""
    a, b = _validate(labels_a, labels_b)
    if bootstrap_resamples < 0:
        raise ValueError("bootstrap_resamples must not be negative")
    labels = _labels_in_order(a, b)
    observed = sum(1 for x, y in zip(a, b) if x == y) / len(a)
    bootstrap = None
    if bootstrap_resamples:
        bootstrap = bootstrap_kappa_interval(
            a,
            b,
            resamples=bootstrap_resamples,
            confidence=confidence,
            seed=seed,
        )
    return JudgeAgreementReport(
        count=len(a),
        labels=tuple(labels),
        observed_agreement=observed,
        percent_agreement=100.0 * observed,
        expected_agreement=_expected_agreement(a, b, labels),
        cohen_kappa=_point_kappa(list(zip(a, b))),
        confusion=confusion_counts(a, b),
        per_label=per_label_agreement(a, b),
        bootstrap=bootstrap,
    )
