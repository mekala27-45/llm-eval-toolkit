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
    assert "rare" not in {j.judge for j in report.judges}


def test_unshared_items_ignored():
    rows = [{"judge": "solo", "item": f"x{n}", "score": 5.0} for n in range(5)]
    assert judge_leniency_report(rows).judges == ()


def test_bad_rows_rejected():
    with pytest.raises(ValueError, match="judge"):
        judge_leniency_report([{"item": "i", "score": 1}])


def test_markdown_lists_offsets():
    assert "soft: offset +1.000" in judge_leniency_report(SCORES).to_markdown()
