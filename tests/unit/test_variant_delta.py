from __future__ import annotations

import pytest

from llm_eval_toolkit.variant_delta import variant_delta_report

ROWS = [
    {"item": "a", "baseline": 3.0, "variant": 4.0},
    {"item": "b", "baseline": 4.0, "variant": 4.0},
    {"item": "c", "baseline": 5.0, "variant": 3.0},
    {"item": "d", "baseline": 2.0, "variant": 2.5},
    {"item": "e", "baseline": 3.0},
]


def test_paired_counts() -> None:
    report = variant_delta_report(ROWS)
    assert report.paired == 4
    assert report.unpaired == 1
    assert (report.wins, report.losses, report.ties) == (2, 1, 1)
    assert report.win_share == pytest.approx(0.5)


def test_mean_delta() -> None:
    assert variant_delta_report(ROWS).mean_delta == pytest.approx(-0.125)


def test_worst_regression_named() -> None:
    report = variant_delta_report(ROWS)
    assert report.worst_regressions[0][0] == "c"
    assert report.worst_regressions[0][1] == pytest.approx(-2.0)


def test_no_pairs() -> None:
    report = variant_delta_report([{"item": "x", "baseline": 1.0}])
    assert report.paired == 0
    assert report.mean_delta is None


def test_missing_item_rejected() -> None:
    with pytest.raises(ValueError, match="item"):
        variant_delta_report([{"baseline": 1.0, "variant": 2.0}])


def test_markdown_counts() -> None:
    assert "Wins: 2" in variant_delta_report(ROWS).to_markdown()
