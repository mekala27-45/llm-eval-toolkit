from __future__ import annotations

import pytest

from llm_eval_toolkit.exact_agreement import exact_agreement_report

ROWS = [
    {"judge_a": "pass", "judge_b": "pass"},
    {"judge_a": "pass", "judge_b": "fail"},
    {"judge_a": "fail", "judge_b": "fail"},
    {"judge_a": "pass", "judge_b": "fail"},
]


def test_agreement_rate() -> None:
    report = exact_agreement_report(ROWS)
    assert report.paired == 4
    assert report.agreed == 2
    assert report.agreement_rate == pytest.approx(0.5)


def test_top_confusion() -> None:
    assert exact_agreement_report(ROWS).top_confusion == "pass vs fail"


def test_full_agreement() -> None:
    report = exact_agreement_report([{"judge_a": "x", "judge_b": "x"}])
    assert report.agreement_rate == 1.0
    assert report.top_confusion is None


def test_empty_rows() -> None:
    report = exact_agreement_report([])
    assert report.paired == 0
    assert report.agreement_rate is None


def test_missing_label_rejected() -> None:
    with pytest.raises(ValueError, match="judge_b"):
        exact_agreement_report([{"judge_a": "pass"}])
