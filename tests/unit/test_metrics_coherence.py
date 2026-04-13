"""Tests for coherence metrics."""

from llm_eval_toolkit.metrics.coherence import (
    coherence_score,
    repetition_penalty,
    sentence_flow_score,
    vocabulary_diversity,
)


class TestSentenceFlow:
    def test_consistent_lengths(self):
        text = "The cat sat. The dog ran. The bird flew."
        score = sentence_flow_score(text)
        assert score > 0.5

    def test_single_sentence(self):
        assert sentence_flow_score("Just one sentence here.") == 0.5


class TestRepetitionPenalty:
    def test_no_repetition(self):
        text = "The cat sat on the mat. The dog ran in the park. A bird flew over the tree."
        score = repetition_penalty(text)
        assert score > 0.8

    def test_exact_repetition(self):
        text = "The answer is yes. The answer is yes. The answer is yes."
        score = repetition_penalty(text)
        assert score < 0.8


class TestVocabularyDiversity:
    def test_diverse(self):
        text = "The quick brown fox jumps over the lazy dog near a beautiful garden"
        score = vocabulary_diversity(text)
        assert score > 0.0

    def test_empty(self):
        assert vocabulary_diversity("") == 0.0


class TestCoherenceScore:
    def test_coherent_text(self):
        text = (
            "Machine learning is a subset of artificial intelligence. "
            "Furthermore, it enables computers to learn from data. "
            "Consequently, many industries now rely on these techniques."
        )
        score = coherence_score(text)
        assert 0.0 <= score <= 1.0

    def test_returns_bounded(self):
        score = coherence_score("Short.")
        assert 0.0 <= score <= 1.0
