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


def test_separator_in_labels_preserves_distinct_pairs() -> None:
    report = exact_agreement_report(
        [
            {"judge_a": "a vs b", "judge_b": "c"},
            {"judge_a": "a", "judge_b": "b vs c"},
            {"judge_a": "a vs b", "judge_b": "c"},
            {"judge_a": "a vs b", "judge_b": "a vs b"},
        ]
    )
    assert report.agreed == 1
    assert report.confusion == {
        '"a vs b" vs "c"': 2,
        '"a" vs "b vs c"': 1,
        '"a vs b" vs "a vs b"': 1,
    }
    assert report.top_confusion == '"a vs b" vs "c"'


def test_agreed_composite_label_is_never_a_confusion() -> None:
    report = exact_agreement_report([{"left": " a vs b ", "right": "a vs b"}])
    assert report.top_confusion is None
    assert "Top confusion: n/a." in report.to_markdown()


def test_markdown_does_not_render_label_markup() -> None:
    report = exact_agreement_report([{"left": "<a>\n# Heading", "right": "b"}])
    assert "<a>" not in report.to_markdown()
    assert "# Heading" not in report.to_markdown()


def test_separator_at_label_boundary_stays_distinct() -> None:
    rows = [{"left": "a vs", "right": "b"}, {"left": "a", "right": "vs b"}]
    report = exact_agreement_report(rows)
    assert len(report.confusion) == 2
