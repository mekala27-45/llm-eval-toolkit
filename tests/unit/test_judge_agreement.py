"""Tests for judge agreement statistics."""

import json

import pytest

from llm_eval_toolkit.judge_agreement import (
    bootstrap_kappa_interval,
    cohen_kappa,
    confusion_counts,
    judge_agreement_report,
    observed_agreement,
    per_label_agreement,
    percent_agreement,
)


def test_perfect_agreement():
    labels = ["pass", "fail", "pass", "borderline"]
    assert observed_agreement(labels, labels) == 1.0
    assert percent_agreement(labels, labels) == 100.0
    assert cohen_kappa(labels, labels) == pytest.approx(1.0)


def test_kappa_hand_checked_value():
    a = ["yes", "yes", "no", "no", "yes", "no"]
    b = ["yes", "no", "no", "no", "yes", "yes"]
    # Observed agreement 4/6, both marginals split evenly, expected 1/2.
    assert observed_agreement(a, b) == pytest.approx(4 / 6)
    assert percent_agreement(a, b) == pytest.approx(200 / 3)
    assert cohen_kappa(a, b) == pytest.approx(1 / 3)


def test_kappa_at_chance_and_below():
    a = ["yes", "yes", "no", "no"]
    assert cohen_kappa(a, ["yes", "no", "yes", "no"]) == pytest.approx(0.0)
    assert cohen_kappa(a, ["no", "no", "yes", "yes"]) == pytest.approx(-1.0)


def test_confusion_counts_zero_filled():
    counts = confusion_counts(["pass", "pass", "fail"], ["pass", "fail", "fail"])
    assert counts == {
        "pass": {"pass": 1, "fail": 1},
        "fail": {"pass": 0, "fail": 1},
    }


def test_per_label_agreement_rates():
    a = ["pass", "pass", "fail", "fail"]
    b = ["pass", "fail", "fail", "fail"]
    entries = {entry.label: entry for entry in per_label_agreement(a, b)}
    assert entries["pass"].count_a == 2
    assert entries["pass"].count_b == 1
    assert entries["pass"].agreed == 1
    assert entries["pass"].support == 2
    assert entries["pass"].agreement_rate == pytest.approx(0.5)
    assert entries["pass"].rate_given_a == pytest.approx(0.5)
    assert entries["pass"].rate_given_b == pytest.approx(1.0)
    assert entries["fail"].agreement_rate == pytest.approx(2 / 3)


def test_per_label_seen_by_one_judge_only():
    entries = {entry.label: entry for entry in per_label_agreement(["a"], ["b"])}
    assert entries["a"].rate_given_b is None
    assert entries["b"].rate_given_a is None
    assert entries["a"].agreement_rate == 0.0


def test_empty_input_raises():
    with pytest.raises(ValueError):
        cohen_kappa([], [])
    with pytest.raises(ValueError):
        judge_agreement_report([], [])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        percent_agreement(["pass"], ["pass", "fail"])
    with pytest.raises(ValueError):
        confusion_counts(["pass", "fail"], ["pass"])


def test_single_shared_label_kappa_is_one():
    assert cohen_kappa(["pass"] * 5, ["pass"] * 5) == 1.0
    report = judge_agreement_report(["pass"] * 5, ["pass"] * 5)
    assert report.expected_agreement == 1.0
    assert report.cohen_kappa == 1.0


def test_single_different_labels_kappa_is_zero():
    assert cohen_kappa(["pass"] * 4, ["fail"] * 4) == pytest.approx(0.0)
    assert percent_agreement(["pass"] * 4, ["fail"] * 4) == 0.0


def test_bootstrap_interval_is_deterministic_for_a_seed():
    a = ["yes", "no"] * 20
    b = ["yes", "no"] * 18 + ["no", "yes"] * 2
    first = bootstrap_kappa_interval(a, b, resamples=200, seed=7)
    second = bootstrap_kappa_interval(a, b, resamples=200, seed=7)
    assert first == second
    assert first.undefined_fraction == 0.0
    assert first.interval_basis == "all_resamples"
    assert first.lower <= first.estimate <= first.upper
    assert first.lower >= -1.0
    assert first.upper <= 1.0


def test_bootstrap_excludes_single_label_draws_from_imbalanced_pairs():
    a = ["A"] * 98 + ["A", "B"]
    b = ["A"] * 98 + ["B", "A"]
    report = judge_agreement_report(a, b, bootstrap_resamples=1000, seed=7)
    assert report.percent_agreement == 98.0
    assert report.cohen_kappa == pytest.approx(-1 / 99)
    interval = report.bootstrap
    assert interval is not None
    # With no B/B pair, every defined draw has kappa at or below zero.
    assert interval.upper == 0.0
    assert interval.lower < interval.estimate
    assert interval.resamples == 1000
    assert interval.undefined_resamples == 123
    assert interval.undefined_fraction == pytest.approx(0.123)
    assert interval.interval_basis == "conditional_on_defined"


def test_bootstrap_narrow_interval_after_excluding_undefined_draw():
    # The three defined draws sort to -0.8, -0.5, 0.0.
    interval = bootstrap_kappa_interval(
        ["A", "A", "B"], ["A", "B", "A"], resamples=4, seed=2, confidence=0.1
    )
    assert interval.undefined_resamples == 1
    assert interval.lower == interval.upper == pytest.approx(-0.5)


def test_bootstrap_retains_both_middle_draws_when_tail_rounds_to_half():
    # The four draws sort to -0.8, -0.5, 0.0, 0.0.
    interval = bootstrap_kappa_interval(
        ["A", "A", "B"], ["A", "B", "A"], resamples=4, seed=3, confidence=1e-20
    )
    assert interval.undefined_resamples == 0
    assert interval.lower == pytest.approx(-0.5)
    assert interval.upper == 0.0


def test_bootstrap_shared_label_exports_null_bounds():
    report = judge_agreement_report(["A"] * 5, ["A"] * 5, bootstrap_resamples=20)
    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))["bootstrap"]
    assert data["undefined_resamples"] == 20
    assert data["undefined_fraction"] == 1.0
    assert data["interval_basis"] == "unavailable"
    assert data["lower"] is None
    assert data["upper"] is None


def test_bootstrap_can_miss_all_defined_draws_with_a_defined_estimate():
    # Seed 3 draws the first pair twice, then the second pair twice.
    interval = bootstrap_kappa_interval(["A", "B"], ["A", "B"], resamples=2, seed=3)
    assert interval.estimate == 1.0
    assert interval.undefined_resamples == 2
    assert interval.lower is None
    assert interval.upper is None


def test_bootstrap_keeps_different_constant_labels():
    interval = bootstrap_kappa_interval(["A"] * 5, ["B"] * 5, resamples=20)
    assert interval.undefined_resamples == 0
    assert interval.lower == interval.upper == 0.0


def test_bootstrap_rejects_bad_parameters():
    with pytest.raises(ValueError):
        bootstrap_kappa_interval(["a"], ["a"], resamples=0)
    with pytest.raises(ValueError):
        bootstrap_kappa_interval(["a"], ["a"], confidence=1.0)


def test_report_shape_and_json_export():
    a = ["pass", "fail", "pass", "fail", "pass"]
    b = ["pass", "fail", "fail", "fail", "pass"]
    report = judge_agreement_report(a, b, bootstrap_resamples=100, seed=3)
    assert report.count == 5
    assert report.labels == ("pass", "fail")
    assert report.bootstrap is not None
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["confusion"]["pass"]["fail"] == 1
    assert payload["bootstrap"]["seed"] == 3
    assert payload["per_label"][0]["label"] == "pass"


def test_report_can_skip_bootstrap():
    report = judge_agreement_report(["a", "b"], ["a", "a"], bootstrap_resamples=0)
    assert report.bootstrap is None
    assert report.to_dict()["bootstrap"] is None


@pytest.mark.parametrize("labels", [(1, "1"), (True, "True"), ((1, 2), "(1, 2)")])
def test_report_export_rejects_colliding_label_strings(labels):
    a, b = labels
    report = judge_agreement_report([a, b, a], [a, b, b], bootstrap_resamples=0)
    assert report.confusion == {a: {a: 1, b: 1}, b: {a: 0, b: 1}}
    assert report.count == 3
    with pytest.raises(ValueError, match="distinct labels have the same string representation"):
        report.to_dict()


def test_report_export_preserves_mixed_labels_with_distinct_strings():
    report = judge_agreement_report([1, "pass", 1], [1, "pass", "pass"], bootstrap_resamples=0)
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["labels"] == ["1", "pass"]
    assert payload["confusion"] == {"1": {"1": 1, "pass": 1}, "pass": {"1": 0, "pass": 1}}
    assert sum(sum(row.values()) for row in payload["confusion"].values()) == payload["count"]
