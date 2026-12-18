from __future__ import annotations

import pytest

from llm_eval_toolkit.item_difficulty import item_difficulty_report

ITEMS = [
    {"id": "easy", "scores": [0.98, 0.97, 0.99, 0.96]},
    {"id": "hard", "scores": [0.1, 0.15, 0.05, 0.2]},
    {"id": "split", "scores": [0.95, 0.9, 0.2, 0.15]},
    {"id": "thin", "scores": [0.9]},
]


def test_flags_by_shape():
    report = item_difficulty_report(ITEMS)
    assert report.saturated == ("easy",)
    assert report.floor_items == ("hard",)
    assert report.discriminating == ("split",)


def test_thin_evidence_not_flagged_as_saturated():
    report = item_difficulty_report(ITEMS)
    thin = next(i for i in report.items if i.item_id == "thin")
    assert thin.flags == ("thin_evidence",)


def test_pass_share_and_mean():
    report = item_difficulty_report(ITEMS)
    split = next(i for i in report.items if i.item_id == "split")
    assert split.pass_share == 0.5
    assert split.mean == pytest.approx(0.55)


def test_hardest_first_order():
    report = item_difficulty_report(ITEMS)
    assert report.items[0].item_id == "hard"


def test_empty_set():
    report = item_difficulty_report([])
    assert report.items == ()
    assert report.saturated == ()


def test_markdown_counts():
    assert "Saturated: 1" in item_difficulty_report(ITEMS).to_markdown()
