"""Tests for accuracy metrics."""

from llm_eval_toolkit.metrics.accuracy import (
    accuracy_score,
    bleu_score,
    exact_match,
    numeric_match,
    rouge_l,
    token_f1,
)


class TestExactMatch:
    def test_identical(self):
        assert exact_match("hello world", "hello world") == 1.0

    def test_case_insensitive(self):
        assert exact_match("Hello World", "hello world") == 1.0

    def test_whitespace_normalization(self):
        assert exact_match("hello  world", "hello world") == 1.0

    def test_punctuation_ignored(self):
        assert exact_match("hello, world!", "hello world") == 1.0

    def test_different(self):
        assert exact_match("hello", "goodbye") == 0.0


class TestNumericMatch:
    def test_same_number(self):
        assert numeric_match("The answer is 42", "42") == 1.0

    def test_different_number(self):
        assert numeric_match("The answer is 43", "42") == 0.0

    def test_decimal(self):
        assert numeric_match("3.14", "3.14") == 1.0

    def test_no_number(self):
        assert numeric_match("no number here", "42") == 0.0


class TestTokenF1:
    def test_identical(self):
        assert token_f1("the cat sat", "the cat sat") == 1.0

    def test_partial_overlap(self):
        score = token_f1("the cat sat on the mat", "the cat")
        assert 0.0 < score < 1.0

    def test_no_overlap(self):
        assert token_f1("hello", "goodbye") == 0.0

    def test_empty(self):
        assert token_f1("", "hello") == 0.0


class TestBleuScore:
    def test_identical(self):
        score = bleu_score("the cat sat on the mat", "the cat sat on the mat")
        assert score > 0.9

    def test_partial(self):
        score = bleu_score("the cat sat", "the cat sat on the mat")
        assert 0.0 < score < 1.0

    def test_no_overlap(self):
        score = bleu_score("hello world", "foo bar baz")
        assert score < 0.1


class TestRougeL:
    def test_identical(self):
        assert rouge_l("the cat sat on the mat", "the cat sat on the mat") == 1.0

    def test_partial(self):
        score = rouge_l("the cat sat on mat", "the cat sat on the mat")
        assert 0.5 < score < 1.0

    def test_no_overlap(self):
        assert rouge_l("abc", "xyz") == 0.0


class TestAccuracyScore:
    def test_numeric_answer(self):
        assert accuracy_score("The answer is 4", "4") == 1.0

    def test_exact_text(self):
        assert accuracy_score("Paris", "Paris") == 1.0

    def test_partial_text(self):
        score = accuracy_score("The capital of France is Paris, a beautiful city", "Paris")
        assert score > 0.0
