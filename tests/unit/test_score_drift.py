from __future__ import annotations

import pytest

from llm_eval_toolkit.score_drift import score_drift_report


def test_upward_drift() -> None:
    report = score_drift_report([3.0, 3.2, 2.8], [3.8, 4.0, 3.6])
    assert report.direction == "up"
    assert report.mean_shift == pytest.approx(0.8)
    assert report.standardized_shift is not None
    assert report.standardized_shift > 2


def test_flat_windows() -> None:
    report = score_drift_report([3.0, 3.0], [3.0, 3.0])
    assert report.direction == "flat"
    assert report.mean_shift == pytest.approx(0.0)
    assert report.standardized_shift is None


def test_downward_drift() -> None:
    report = score_drift_report([4.0, 4.2], [3.0, 3.2])
    assert report.direction == "down"


def test_empty_window() -> None:
    report = score_drift_report([], [3.0])
    assert report.before_count == 0
    assert report.mean_shift is None


def test_bad_scores_rejected() -> None:
    with pytest.raises(ValueError, match="numeric"):
        score_drift_report(["high"], [3.0])  # type: ignore[list-item]
