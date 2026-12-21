"""Tests for score calibration against pass outcomes."""

import json
from types import SimpleNamespace

import pytest

from llm_eval_toolkit.calibration import (
    calibration_report,
    calibration_report_from_scores,
)
from llm_eval_toolkit.reporters.calibration_reporter import (
    generate_calibration_json_report,
    generate_calibration_markdown_report,
    save_calibration_markdown_report,
)


def test_perfectly_calibrated_bin_has_zero_error():
    items = [(0.5, True)] * 5 + [(0.5, False)] * 5
    report = calibration_report(items)
    assert report.count == 10
    assert report.mean_score == pytest.approx(0.5)
    assert report.pass_rate == pytest.approx(0.5)
    assert report.expected_calibration_error == pytest.approx(0.0)
    assert report.maximum_calibration_error == pytest.approx(0.0)
    assert report.brier_score == pytest.approx(0.25)
    occupied = [bin_ for bin_ in report.bins if bin_.count]
    assert len(occupied) == 1
    assert occupied[0].gap == pytest.approx(0.0)


def test_overconfident_bin_gap_and_brier():
    report = calibration_report([(0.9, True), (0.9, True), (0.9, False), (0.9, False)])
    assert report.expected_calibration_error == pytest.approx(0.4)
    assert report.maximum_calibration_error == pytest.approx(0.4)
    # (2 * 0.1**2 + 2 * 0.9**2) / 4
    assert report.brier_score == pytest.approx(0.41)
    top = report.bins[-1]
    assert (top.lower, top.upper, top.count) == (0.9, 1.0, 4)
    assert top.gap == pytest.approx(-0.4)


def test_ece_weights_bins_by_count():
    items = [(0.1, False)] * 3 + [(0.9, True)]
    report = calibration_report(items)
    # 3/4 * |0.0 - 0.1| + 1/4 * |1.0 - 0.9|
    assert report.expected_calibration_error == pytest.approx(0.1)
    assert report.maximum_calibration_error == pytest.approx(0.1)


def test_boundary_scores_land_in_first_and_last_bins():
    report = calibration_report([(0.0, False), (1.0, True)], n_bins=4)
    assert report.bins[0].count == 1
    assert report.bins[-1].count == 1
    assert report.bins[-1].upper == 1.0
    assert report.expected_calibration_error == pytest.approx(0.0)


def test_empty_bins_stay_in_table_with_none_statistics():
    report = calibration_report([(0.95, True)], n_bins=10)
    assert len(report.bins) == 10
    empty = report.bins[0]
    assert empty.count == 0
    assert empty.mean_score is None
    assert empty.pass_rate is None
    assert empty.gap is None


def test_custom_bin_edges():
    items = [(0.2, False), (0.4, True), (0.8, True), (0.9, False)]
    report = calibration_report(items, bin_edges=[0.0, 0.5, 1.0])
    assert [bin_.count for bin_ in report.bins] == [2, 2]
    assert report.bins[0].mean_score == pytest.approx(0.3)
    assert report.bins[0].pass_rate == pytest.approx(0.5)
    assert report.bins[1].mean_score == pytest.approx(0.85)
    assert report.bins[1].pass_rate == pytest.approx(0.5)
    # 1/2 * 0.2 + 1/2 * 0.35
    assert report.expected_calibration_error == pytest.approx(0.275)


def test_accepts_mappings_objects_and_parallel_sequences():
    from_pairs = calibration_report([(0.8, True), (0.2, False)])
    from_mappings = calibration_report([{"score": 0.8, "passed": 1}, {"score": 0.2, "passed": 0}])
    from_objects = calibration_report(
        [SimpleNamespace(score=0.8, passed=True), SimpleNamespace(score=0.2, passed=False)]
    )
    from_scores = calibration_report_from_scores([0.8, 0.2], [True, False])
    assert from_pairs == from_mappings == from_objects == from_scores


def test_order_does_not_change_report():
    items = [(0.15, False), (0.85, True), (0.55, True), (0.55, False)]
    assert calibration_report(items) == calibration_report(list(reversed(items)))


@pytest.mark.parametrize(
    "items",
    [
        [],
        [(1.2, True)],
        [(-0.1, False)],
        [(float("nan"), True)],
        [(float("inf"), True)],
        [(True, True)],
        [("0.8", True)],
        [(0.8, "yes")],
        [(0.8,)],
        [{"score": 0.8}],
        [object()],
    ],
)
def test_invalid_items_raise(items):
    with pytest.raises((TypeError, ValueError)):
        calibration_report(items)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_bins": 0},
        {"n_bins": -3},
        {"n_bins": 2.5},
        {"n_bins": True},
        {"bin_edges": [0.0]},
        {"bin_edges": [0.1, 1.0]},
        {"bin_edges": [0.0, 0.9]},
        {"bin_edges": [0.0, 0.5, 0.5, 1.0]},
        {"bin_edges": [0.0, 1.0], "n_bins": 4},
    ],
)
def test_invalid_binning_raises(kwargs):
    with pytest.raises((TypeError, ValueError)):
        calibration_report([(0.5, True)], **kwargs)


def test_misaligned_sequences_raise():
    with pytest.raises(ValueError, match="must align"):
        calibration_report_from_scores([0.5, 0.6], [True])


def test_markdown_report_has_reliability_table_and_empty_bins():
    report = calibration_report([(0.9, True), (0.9, False)], n_bins=2)
    markdown = generate_calibration_markdown_report(report, title="Judge | v2")
    assert markdown.startswith("# Judge \\| v2\n")
    assert "| Expected calibration error | 0.4000 |" in markdown
    assert "| [0.00, 0.50) | 0 | - | - | - |" in markdown
    assert "| [0.50, 1.00] | 2 | 0.9000 | 0.5000 | -0.4000 |" in markdown
    assert "positive is underconfident" in markdown


def test_json_report_round_trips(tmp_path):
    report = calibration_report([(0.9, True), (0.1, False)])
    payload = json.loads(generate_calibration_json_report(report))
    assert payload["count"] == 2
    assert payload["expected_calibration_error"] == pytest.approx(0.1)
    assert len(payload["bins"]) == 10
    assert payload["bins"][0]["mean_score"] is None

    path = save_calibration_markdown_report(report, tmp_path / "nested" / "cal.md")
    assert path.read_text().startswith("# Score calibration\n")


def test_worst_bin_uses_absolute_gap_and_skips_empty_bins():
    report = calibration_report([(0.2, True), (0.9, False)], n_bins=5)
    assert report.worst_bin == report.bins[-1]
    assert report.worst_bin.gap == pytest.approx(-0.9)
    assert report.maximum_calibration_error == pytest.approx(0.9)


def test_worst_bin_tie_uses_first_occupied_bin():
    report = calibration_report([(0.25, False), (0.75, True)], n_bins=4)
    assert report.worst_bin == report.bins[1]


def test_report_markdown_convenience_preserves_reporter_output():
    report = calibration_report([(0.9, True), (0.9, False)], n_bins=2)
    assert report.to_markdown() == generate_calibration_markdown_report(report)
