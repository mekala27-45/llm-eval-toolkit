from __future__ import annotations

import pytest

from llm_eval_toolkit.distribution import distribution_drift, summarize_distribution

BASE = [0.95, 0.92, 0.9, 0.88, 0.85, 0.82, 0.8, 0.78, 0.75, 0.7]


def test_summary_percentiles_and_buckets():
    summary = summarize_distribution(BASE)
    assert summary.count == 10
    assert summary.median == pytest.approx(0.835)
    assert sum(summary.bucket_shares) == pytest.approx(1.0)
    assert summary.p90 > summary.median > summary.p10


def test_identical_sets_are_stable():
    drift = distribution_drift(BASE, BASE)
    assert drift.psi == pytest.approx(0.0)
    assert drift.band == "stable"


def test_shifted_scores_flagged():
    drift = distribution_drift(BASE, [0.3, 0.35, 0.4, 0.42, 0.45] * 2)
    assert drift.psi is not None and drift.psi > 0.25
    assert drift.band == "shifted"


def test_empty_set_is_unknown_not_zero():
    drift = distribution_drift(BASE, [])
    assert drift.psi is None
    assert drift.band == "unknown"
    assert drift.current.mean is None


def test_out_of_range_scores_rejected():
    with pytest.raises(ValueError, match="within"):
        summarize_distribution([1.2])
    with pytest.raises(ValueError, match="numeric"):
        summarize_distribution(["high"])


def test_bad_edges_rejected():
    with pytest.raises(ValueError, match="increasing"):
        summarize_distribution(BASE, edges=[0.0, 0.5, 0.5, 1.0])
    with pytest.raises(ValueError, match="cover"):
        summarize_distribution(BASE, edges=[0.2, 1.0])


def test_single_score_summary():
    summary = summarize_distribution([0.5])
    assert summary.median == 0.5
    assert summary.p10 == 0.5


def test_markdown_names_band():
    assert "stable" in distribution_drift(BASE, BASE).to_markdown()


def test_dict_form_carries_floor():
    payload = distribution_drift(BASE, BASE).to_dict()
    assert payload["psi_floor"] > 0
    assert payload["baseline"]["count"] == 10
