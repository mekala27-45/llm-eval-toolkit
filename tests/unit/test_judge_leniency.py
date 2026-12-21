from __future__ import annotations

import pytest

from llm_eval_toolkit.judge_leniency import judge_leniency_report

SCORES = (
    [{"judge": "soft", "item": f"i{n}", "score": 5.0} for n in range(4)]
    + [{"judge": "strict", "item": f"i{n}", "score": 3.0} for n in range(4)]
    + [{"judge": "mid", "item": f"i{n}", "score": 4.0} for n in range(4)]
)


def test_offsets_centered_on_cohort():
    report = judge_leniency_report(SCORES)
    offsets = {j.judge: j.offset for j in report.judges}
    assert offsets["soft"] == pytest.approx(1.0)
    assert offsets["strict"] == pytest.approx(-1.0)
    assert offsets["mid"] == pytest.approx(0.0)


def test_lenient_and_harsh_named():
    report = judge_leniency_report(SCORES)
    assert report.lenient == ("soft",)
    assert report.harsh == ("strict",)


def test_thin_judge_excluded():
    rows = SCORES + [{"judge": "rare", "item": "i0", "score": 5.0}]
    report = judge_leniency_report(rows)
    offsets = {j.judge: j.offset for j in report.judges}
    assert "rare" not in offsets
    # The rare judge still contributes to the shared item cohort.
    assert offsets["soft"] == pytest.approx(0.9375)
    assert offsets["strict"] == pytest.approx(-1.0625)
    assert offsets["mid"] == pytest.approx(-0.0625)


def test_unshared_items_ignored():
    rows = [{"judge": "solo", "item": f"x{n}", "score": 5.0} for n in range(5)]
    assert judge_leniency_report(rows).judges == ()


def test_bad_rows_rejected():
    with pytest.raises(ValueError, match="judge"):
        judge_leniency_report([{"item": "i", "score": 1}])


def test_markdown_lists_offsets():
    assert "soft: offset +1.000" in judge_leniency_report(SCORES).to_markdown()


def test_conflicting_retry_rejected_in_either_order():
    rows = [
        {"judge": judge, "item": f"i{n}", "score": 4.0}
        for judge in ("A", "B")
        for n in range(3)
    ]
    rows.append({"judge": "A", "item": "i0", "score": 2.0})
    for ordered in (rows, list(reversed(rows))):
        with pytest.raises(ValueError, match="conflicting scores for judge 'A' on item 'i0'"):
            judge_leniency_report(ordered)


def test_identical_retry_counts_each_item_once():
    rows = SCORES + [dict(SCORES[0])] * 3
    baseline = judge_leniency_report(SCORES)
    assert judge_leniency_report(rows) == baseline
    assert judge_leniency_report(reversed(rows)) == baseline
    assert all(j.items == 4 for j in baseline.judges)


def test_tied_offsets_have_stable_judge_order():
    rows = [
        {"judge": judge, "item": f"i{n}", "score": 4.0}
        for judge in ("B", "A")
        for n in range(3)
    ]
    report = judge_leniency_report(rows)
    assert tuple(j.judge for j in report.judges) == ("A", "B")
    assert judge_leniency_report(reversed(rows)) == report
    assert report.lenient == report.harsh == ()
