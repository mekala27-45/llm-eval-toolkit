from __future__ import annotations

import pytest

from llm_eval_toolkit.band_migration import band_migration_report

ROWS = [
    {"item": "up", "before": 1.2, "after": 3.4},
    {"item": "down", "before": 4.1, "after": 2.2},
    {"item": "same", "before": 2.1, "after": 2.9},
    {"item": "gone", "before": 3.0},
]


def test_migration_counts() -> None:
    report = band_migration_report(ROWS)
    assert report.paired == 3
    assert report.unpaired == 1
    assert report.upward == ("up",)
    assert report.downward == ("down",)
    assert report.churn_share == pytest.approx(2 / 3)


def test_matrix_keys() -> None:
    report = band_migration_report(ROWS)
    assert report.matrix["1->3"] == 1
    assert report.matrix["2->2"] == 1


def test_edge_scores_clamped() -> None:
    report = band_migration_report([{"item": "x", "before": 5.0, "after": 5.0}])
    assert report.matrix == {"4->4": 1}


def test_empty_rows() -> None:
    report = band_migration_report([])
    assert report.paired == 0
    assert report.churn_share is None


def test_bad_bands_rejected() -> None:
    with pytest.raises(ValueError, match="bands"):
        band_migration_report([], bands=1)
