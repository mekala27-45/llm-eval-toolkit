"""Tests for factuality metrics."""

from llm_eval_toolkit.metrics.factuality import (
    contradiction_check,
    entity_match,
    factuality_score,
    reference_overlap,
)


class TestReferenceOverlap:
    def test_high_overlap(self):
        score = reference_overlap(
            "The capital of France is Paris", "Paris is the capital of France"
        )
        assert score > 0.5

    def test_no_overlap(self):
        score = reference_overlap("Apples are red", "The sky is blue")
        assert score < 0.3

    def test_no_reference(self):
        assert reference_overlap("Some text", "") == 0.5


class TestEntityMatch:
    def test_number_match(self):
        score = entity_match("The answer is 42", "The result is 42")
        assert score > 0.5

    def test_no_reference(self):
        assert entity_match("Some text", "") == 0.5


class TestContradictionCheck:
    def test_no_contradiction(self):
        score = contradiction_check("The sky is blue", "The sky is blue")
        assert score > 0.7

    def test_number_contradiction(self):
        score = contradiction_check("There are 5 planets", "There are 8 planets")
        assert score < 0.5

    def test_no_reference(self):
        score = contradiction_check("Some text", "")
        assert score == 0.8


class TestFactualityScore:
    def test_bounded(self):
        score = factuality_score("The answer is 4", "4")
        assert 0.0 <= score <= 1.0
