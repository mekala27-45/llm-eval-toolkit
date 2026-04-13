"""Tests for core data models."""

import pytest

from llm_eval_toolkit.core.models import (
    DimensionScore,
    EvalPrompt,
    EvalResult,
    ModelResponse,
    Rubric,
)


class TestEvalPrompt:
    def test_create_basic(self):
        prompt = EvalPrompt(prompt="What is 2+2?")
        assert prompt.prompt == "What is 2+2?"
        assert prompt.id  # auto-generated
        assert prompt.category == "general"
        assert prompt.reference_answer is None

    def test_create_full(self):
        prompt = EvalPrompt(
            id="q1",
            prompt="What is 2+2?",
            reference_answer="4",
            category="math_reasoning",
            metadata={"difficulty": "easy"},
        )
        assert prompt.id == "q1"
        assert prompt.reference_answer == "4"
        assert prompt.metadata["difficulty"] == "easy"

    def test_serialization_roundtrip(self):
        prompt = EvalPrompt(id="q1", prompt="Test?", reference_answer="Yes")
        data = prompt.model_dump()
        restored = EvalPrompt(**data)
        assert restored == prompt


class TestModelResponse:
    def test_create(self):
        resp = ModelResponse(
            prompt_id="q1",
            model_name="gpt-4",
            provider="openai",
            response_text="The answer is 4.",
        )
        assert resp.model_name == "gpt-4"
        assert resp.latency_ms == 0.0
        assert resp.timestamp is not None


class TestDimensionScore:
    def test_valid_score(self):
        score = DimensionScore(
            dimension="accuracy",
            score=0.8,
            raw_score=4.0,
            max_score=5.0,
        )
        assert score.score == 0.8

    def test_score_bounds(self):
        with pytest.raises(Exception):
            DimensionScore(dimension="x", score=1.5, raw_score=5.0, max_score=5.0)

        with pytest.raises(Exception):
            DimensionScore(dimension="x", score=-0.1, raw_score=0.0, max_score=5.0)


class TestEvalResult:
    def test_overall_score(self, sample_eval_result):
        score = sample_eval_result.overall_score
        assert 0.0 <= score <= 1.0
        expected = (0.9 + 0.8 + 0.85) / 3
        assert abs(score - expected) < 0.001

    def test_overall_score_empty(self):
        result = EvalResult(
            prompt_id="q1",
            model_name="m",
            provider="p",
            response_text="t",
        )
        assert result.overall_score == 0.0

    def test_get_score(self, sample_eval_result):
        assert sample_eval_result.get_score("accuracy") == 0.9
        assert sample_eval_result.get_score("nonexistent") is None


class TestEvalRun:
    def test_dimensions(self, sample_eval_run):
        dims = sample_eval_run.dimensions
        assert "accuracy" in dims
        assert "reasoning" in dims
        assert "coherence" in dims

    def test_get_model_results(self, sample_eval_run):
        results = sample_eval_run.get_model_results("test-model")
        assert len(results) == 1
        assert results[0].model_name == "test-model"

    def test_get_model_avg_scores(self, sample_eval_run):
        avg = sample_eval_run.get_model_avg_scores("test-model")
        assert avg["accuracy"] == 0.9
        assert avg["reasoning"] == 0.8

    def test_leaderboard(self, sample_eval_run):
        lb = sample_eval_run.leaderboard()
        assert len(lb) == 2
        assert lb[0]["rank"] == 1
        assert lb[0]["model"] == "test-model"
        assert lb[1]["model"] == "bad-model"
        assert lb[0]["overall"] > lb[1]["overall"]


class TestRubric:
    def test_normalize_score(self):
        rubric = Rubric(dimension="accuracy", scale_min=1, scale_max=5)
        assert rubric.normalize_score(1) == 0.0
        assert rubric.normalize_score(5) == 1.0
        assert rubric.normalize_score(3) == 0.5
