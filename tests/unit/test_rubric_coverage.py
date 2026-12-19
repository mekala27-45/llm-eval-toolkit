from __future__ import annotations

import pytest

from llm_eval_toolkit.rubric_coverage import rubric_coverage_report

ROWS = [
    {"item": "a", "scores": {"accuracy": 4, "tone": 3, "safety": 5}},
    {"item": "b", "scores": {"accuracy": 3, "tone": 4}},
    {"item": "c", "scores": {"accuracy": 5, "tone": None}},
    {"item": "d", "scores": {"accuracy": 2, "tone": 2, "safety": 4}},
]


def test_coverage_counts() -> None:
    report = rubric_coverage_report(ROWS)
    assert report.items == 4
    assert report.coverage == {"accuracy": 4, "safety": 2, "tone": 3}
    assert report.share("safety") == pytest.approx(0.5)


def test_thin_and_incomplete_named() -> None:
    report = rubric_coverage_report(ROWS, min_coverage=0.8)
    assert report.thin_dimensions == ("safety", "tone")
    assert report.incomplete_items == ("b", "c")


def test_expected_dimensions_include_unscored() -> None:
    report = rubric_coverage_report(ROWS, dimensions=["accuracy", "tone", "safety", "cost"])
    assert report.coverage["cost"] == 0
    assert "cost" in report.thin_dimensions


def test_empty_rows() -> None:
    report = rubric_coverage_report([])
    assert report.items == 0
    assert report.share("accuracy") is None


def test_bad_row_rejected() -> None:
    with pytest.raises(ValueError, match="item"):
        rubric_coverage_report([{"scores": {}}])
