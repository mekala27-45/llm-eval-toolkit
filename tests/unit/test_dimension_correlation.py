from __future__ import annotations

import pytest

from llm_eval_toolkit.dimension_correlation import dimension_correlation

ITEMS = [
    {"scores": {"accuracy": a, "clarity": a, "tone": 0.5, "depth": d}}
    for a, d in [(0.9, 0.2), (0.8, 0.9), (0.6, 0.4), (0.4, 0.7), (0.2, 0.3)]
]


def test_lockstep_dimensions_are_redundant():
    report = dimension_correlation(ITEMS)
    redundant = {(p.left, p.right) for p in report.redundant_pairs}
    assert ("accuracy", "clarity") in redundant


def test_flat_dimension_flagged():
    report = dimension_correlation(ITEMS)
    assert report.flat_dimensions == ("tone",)


def test_pair_counts_reported():
    report = dimension_correlation(ITEMS)
    pair = next(p for p in report.pairs if p.left == "accuracy" and p.right == "depth")
    assert pair.pairs == 5
    assert pair.correlation is not None


def test_missing_scores_skip_pair():
    items = [{"scores": {"a": 0.1, "b": 0.2}}, {"scores": {"a": 0.3}}]
    report = dimension_correlation(items, dimensions=["a", "b"])
    assert report.pairs[0].pairs == 1
    assert report.pairs[0].correlation is None


def test_explicit_dimensions_used():
    report = dimension_correlation(ITEMS, dimensions=["accuracy", "depth"])
    assert report.dimensions == ("accuracy", "depth")
    assert len(report.pairs) == 1


def test_bad_threshold_rejected():
    with pytest.raises(ValueError, match="threshold"):
        dimension_correlation(ITEMS, redundancy_threshold=1.5)


def test_markdown_names_redundant_pair():
    text = dimension_correlation(ITEMS).to_markdown()
    assert "accuracy and clarity" in text
