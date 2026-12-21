from __future__ import annotations

import pytest

from llm_eval_toolkit.calibration import calibration_report

ROWS = (
    [{"confidence": 0.95, "correct": True}] * 9
    + [{"confidence": 0.95, "correct": False}]
    + [{"confidence": 0.55, "correct": True}] * 5
    + [{"confidence": 0.55, "correct": False}] * 5
)


def test_calibration_error_small_when_calibrated() -> None:
    report = calibration_report(ROWS)
    assert report.predictions == 20
    assert report.expected_calibration_error == pytest.approx(0.05)


def test_overconfidence_gap() -> None:
    rows = [{"confidence": 0.95, "correct": False}] * 10
    report = calibration_report(rows)
    assert report.expected_calibration_error == pytest.approx(0.95)
    assert report.worst_bin is not None
    assert report.worst_bin.gap == pytest.approx(0.95)


def test_empty_bins_named() -> None:
    report = calibration_report(ROWS)
    empty = [item for item in report.bins if item.count == 0]
    assert empty
    assert empty[0].accuracy is None


def test_out_of_range_rejected() -> None:
    with pytest.raises(ValueError, match="confidence"):
        calibration_report([{"confidence": 1.5, "correct": True}])


def test_no_predictions() -> None:
    report = calibration_report([])
    assert report.predictions == 0
    assert report.expected_calibration_error is None
