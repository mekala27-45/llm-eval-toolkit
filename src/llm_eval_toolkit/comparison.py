"""Paired comparison of two evaluation runs over the same prompts.

Comparing run averages alone can hide per-question regressions: a candidate
can win on average while badly losing on a few prompts, and two runs scored
on different prompt subsets are not directly comparable at all. This module
pairs results by ``prompt_id`` (for example a grounded system against a
schema-only system answering the same questions, both scored against the
same verified references), then reports per-item and per-dimension deltas,
win/loss/tie counts, an exact sign test, a deterministic confidence interval
for the mean delta, and the worst regressions.

Only dimensions scored in both runs for a prompt enter that prompt's overall
delta, so a dimension added or dropped between runs cannot manufacture a
gain. Prompts present in only one run, and prompts with no dimension in
common, are excluded from the paired statistics and reported by id instead
of being silently dropped.

The module uses only the standard library and accepts either ``EvalRun``
objects or plain dictionaries with the same shape (for example the JSON
written by the JSON reporter), so a comparison can run anywhere the result
files can be read.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_eval_toolkit.core.models import EvalRun

# Two-sided 97.5th percentile of Student's t distribution by degrees of
# freedom, used for the deterministic mean-delta interval. Beyond 30 degrees
# of freedom the normal value 1.96 is used.
_T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}  # fmt: skip


@dataclass(frozen=True)
class ItemDelta:
    """Candidate minus baseline for one paired prompt."""

    prompt_id: str
    baseline_overall: float
    candidate_overall: float
    overall_delta: float
    dimension_deltas: dict[str, float]
    outcome: str  # "win", "loss", or "tie" for the candidate

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "baseline_overall": self.baseline_overall,
            "candidate_overall": self.candidate_overall,
            "overall_delta": self.overall_delta,
            "dimension_deltas": dict(self.dimension_deltas),
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class DeltaSummary:
    """Aggregate statistics for a set of paired deltas."""

    count: int
    mean_delta: float
    median_delta: float
    std_delta: float
    mean_delta_ci95: tuple[float, float]
    wins: int
    losses: int
    ties: int
    sign_test_p_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_delta": self.mean_delta,
            "median_delta": self.median_delta,
            "std_delta": self.std_delta,
            "mean_delta_ci95": list(self.mean_delta_ci95),
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "sign_test_p_value": self.sign_test_p_value,
        }


@dataclass(frozen=True)
class DimensionDelta(DeltaSummary):
    """Aggregate statistics for one scoring dimension."""

    dimension: str = ""
    baseline_mean: float = 0.0
    candidate_mean: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            **super().to_dict(),
        }


@dataclass(frozen=True)
class PairedComparison:
    """Full paired comparison of a candidate run against a baseline run."""

    baseline_label: str
    candidate_label: str
    overall: DeltaSummary
    dimensions: dict[str, DimensionDelta]
    items: tuple[ItemDelta, ...]
    regressions: tuple[ItemDelta, ...]
    unmatched_baseline_ids: tuple[str, ...] = field(default_factory=tuple)
    unmatched_candidate_ids: tuple[str, ...] = field(default_factory=tuple)
    incomparable_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def paired_count(self) -> int:
        return len(self.items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_label": self.baseline_label,
            "candidate_label": self.candidate_label,
            "paired_count": self.paired_count,
            "overall": self.overall.to_dict(),
            "dimensions": {name: dim.to_dict() for name, dim in self.dimensions.items()},
            "items": [item.to_dict() for item in self.items],
            "regressions": [item.to_dict() for item in self.regressions],
            "unmatched_baseline_ids": list(self.unmatched_baseline_ids),
            "unmatched_candidate_ids": list(self.unmatched_candidate_ids),
            "incomparable_ids": list(self.incomparable_ids),
        }


def sign_test_p_value(wins: int, losses: int) -> float:
    """Exact two-sided sign test p-value for paired wins and losses.

    Ties carry no sign and are excluded by the caller. Under the null
    hypothesis each non-tied pair is equally likely to favour either run,
    so the p-value is twice the smaller binomial tail, capped at 1.
    """
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be non-negative")
    n = wins + losses
    if n == 0:
        return 1.0
    # Build successive binomial counts in integers. At 1,024 pairs even
    # the denominator alone overflows a float, although the ratio fits.
    term = tail = 1
    for i in range(1, min(wins, losses) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, 2 * tail / 2**n)


def _summarize(deltas: list[float], tie_epsilon: float) -> DeltaSummary:
    wins = sum(1 for d in deltas if d > tie_epsilon)
    losses = sum(1 for d in deltas if d < -tie_epsilon)
    ties = len(deltas) - wins - losses
    mean = statistics.fmean(deltas)
    std = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    if len(deltas) > 1 and std > 0.0:
        critical = _T_CRITICAL_95.get(len(deltas) - 1, 1.96)
        margin = critical * std / math.sqrt(len(deltas))
        ci95 = (mean - margin, mean + margin)
    else:
        ci95 = (mean, mean)
    return DeltaSummary(
        count=len(deltas),
        mean_delta=mean,
        median_delta=statistics.median(deltas),
        std_delta=std,
        mean_delta_ci95=ci95,
        wins=wins,
        losses=losses,
        ties=ties,
        sign_test_p_value=sign_test_p_value(wins, losses),
    )


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _select_results(run: Any, model: str | None, side: str) -> tuple[str, dict[str, Any]]:
    """Return the selected model label and its results keyed by prompt id."""
    results = _get(run, "results") or []
    models = sorted({_get(r, "model_name", "") for r in results})
    if model is None:
        if len(models) > 1:
            raise ValueError(
                f"{side} run contains multiple models {models}; "
                f"pass {side}_model to choose which one to compare"
            )
        model = models[0] if models else ""
    selected: dict[str, Any] = {}
    for result in results:
        if _get(result, "model_name", "") != model:
            continue
        prompt_id = _get(result, "prompt_id")
        if prompt_id in selected:
            raise ValueError(
                f"{side} run has duplicate results for prompt {prompt_id!r} "
                f"and model {model!r}; pairing would be ambiguous"
            )
        selected[prompt_id] = result
    if not selected:
        raise ValueError(f"{side} run has no results for model {model!r}")
    return model, selected


def _scores_by_dimension(result: Any, side: str, prompt_id: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for entry in _get(result, "scores") or []:
        dimension = _get(entry, "dimension")
        score = _get(entry, "score")
        if dimension in scores:
            raise ValueError(
                f"{side} result for prompt {prompt_id!r} scores dimension "
                f"{dimension!r} more than once"
            )
        if not isinstance(score, int | float) or not math.isfinite(score):
            raise ValueError(
                f"{side} score for prompt {prompt_id!r} dimension {dimension!r} "
                f"is not a finite number: {score!r}"
            )
        if not 0.0 <= score <= 1.0:
            raise ValueError(
                f"{side} score for prompt {prompt_id!r} dimension {dimension!r} "
                f"is outside the normalized 0 to 1 range: {score!r}"
            )
        scores[dimension] = float(score)
    return scores


def compare_runs(
    baseline: EvalRun | dict[str, Any],
    candidate: EvalRun | dict[str, Any],
    *,
    baseline_model: str | None = None,
    candidate_model: str | None = None,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    tie_epsilon: float = 1e-9,
    regression_limit: int = 10,
) -> PairedComparison:
    """Compare a candidate run against a baseline run on the same prompts.

    Deltas are candidate minus baseline, so a positive delta is an
    improvement. Results pair by ``prompt_id``. When a run holds several
    models, name the one to compare with ``baseline_model`` or
    ``candidate_model``. ``tie_epsilon`` is the largest absolute overall
    delta still counted as a tie. ``regressions`` holds up to
    ``regression_limit`` items with the worst overall drops, worst first.

    Raises:
        ValueError: On ambiguous model selection, duplicate prompt results,
            invalid scores, or when no prompt can be paired on a shared
            dimension. An empty comparison must never read as a pass.
    """
    if not math.isfinite(tie_epsilon) or tie_epsilon < 0:
        raise ValueError("tie_epsilon must be a finite non-negative number")
    if regression_limit < 0:
        raise ValueError("regression_limit must be non-negative")

    baseline_name, baseline_results = _select_results(baseline, baseline_model, "baseline")
    candidate_name, candidate_results = _select_results(candidate, candidate_model, "candidate")

    shared_ids = sorted(set(baseline_results) & set(candidate_results))
    unmatched_baseline = tuple(sorted(set(baseline_results) - set(candidate_results)))
    unmatched_candidate = tuple(sorted(set(candidate_results) - set(baseline_results)))

    items: list[ItemDelta] = []
    incomparable: list[str] = []
    dimension_pairs: dict[str, list[tuple[float, float]]] = {}
    for prompt_id in shared_ids:
        baseline_scores = _scores_by_dimension(baseline_results[prompt_id], "baseline", prompt_id)
        candidate_scores = _scores_by_dimension(
            candidate_results[prompt_id], "candidate", prompt_id
        )
        common = sorted(set(baseline_scores) & set(candidate_scores))
        if not common:
            incomparable.append(prompt_id)
            continue
        dimension_deltas = {dim: candidate_scores[dim] - baseline_scores[dim] for dim in common}
        baseline_overall = statistics.fmean(baseline_scores[dim] for dim in common)
        candidate_overall = statistics.fmean(candidate_scores[dim] for dim in common)
        overall_delta = candidate_overall - baseline_overall
        if overall_delta > tie_epsilon:
            outcome = "win"
        elif overall_delta < -tie_epsilon:
            outcome = "loss"
        else:
            outcome = "tie"
        items.append(
            ItemDelta(
                prompt_id=prompt_id,
                baseline_overall=baseline_overall,
                candidate_overall=candidate_overall,
                overall_delta=overall_delta,
                dimension_deltas=dimension_deltas,
                outcome=outcome,
            )
        )
        for dim in common:
            dimension_pairs.setdefault(dim, []).append(
                (baseline_scores[dim], candidate_scores[dim])
            )

    if not items:
        raise ValueError(
            "no prompt could be paired on a shared dimension "
            f"(unmatched baseline: {list(unmatched_baseline)}, "
            f"unmatched candidate: {list(unmatched_candidate)}, "
            f"incomparable: {incomparable})"
        )

    dimensions: dict[str, DimensionDelta] = {}
    for dim in sorted(dimension_pairs):
        pairs = dimension_pairs[dim]
        summary = _summarize([cand - base for base, cand in pairs], tie_epsilon)
        dimensions[dim] = DimensionDelta(
            **{**summary.__dict__},
            dimension=dim,
            baseline_mean=statistics.fmean(base for base, _ in pairs),
            candidate_mean=statistics.fmean(cand for _, cand in pairs),
        )

    regressions = tuple(
        sorted(
            (item for item in items if item.outcome == "loss"),
            key=lambda item: (item.overall_delta, item.prompt_id),
        )[:regression_limit]
    )

    return PairedComparison(
        baseline_label=baseline_label or baseline_name,
        candidate_label=candidate_label or candidate_name,
        overall=_summarize([item.overall_delta for item in items], tie_epsilon),
        dimensions=dimensions,
        items=tuple(items),
        regressions=regressions,
        unmatched_baseline_ids=unmatched_baseline,
        unmatched_candidate_ids=unmatched_candidate,
        incomparable_ids=tuple(incomparable),
    )
