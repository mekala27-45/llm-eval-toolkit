"""Shared test fixtures."""

import pytest

from llm_eval_toolkit.core.models import (
    DimensionScore,
    EvalPrompt,
    EvalResult,
    EvalRun,
    ModelResponse,
)


@pytest.fixture
def sample_prompt():
    return EvalPrompt(
        id="test_001",
        prompt="What is 2 + 2?",
        reference_answer="4",
        category="math_reasoning",
    )


@pytest.fixture
def sample_response():
    return ModelResponse(
        prompt_id="test_001",
        model_name="test-model",
        provider="mock",
        response_text="The answer is 4. Because 2 + 2 equals 4.",
        latency_ms=150.0,
    )


@pytest.fixture
def sample_bad_response():
    return ModelResponse(
        prompt_id="test_001",
        model_name="bad-model",
        provider="mock",
        response_text="I think the answer might be 5.",
        latency_ms=200.0,
    )


@pytest.fixture
def sample_scores():
    return [
        DimensionScore(
            dimension="accuracy",
            score=0.9,
            raw_score=4.5,
            max_score=5.0,
            explanation="Correct answer",
        ),
        DimensionScore(
            dimension="reasoning",
            score=0.8,
            raw_score=4.0,
            max_score=5.0,
            explanation="Shows clear reasoning",
        ),
        DimensionScore(
            dimension="coherence",
            score=0.85,
            raw_score=4.25,
            max_score=5.0,
            explanation="Well structured",
        ),
    ]


@pytest.fixture
def sample_eval_result(sample_scores):
    return EvalResult(
        prompt_id="test_001",
        model_name="test-model",
        provider="mock",
        response_text="The answer is 4.",
        scores=sample_scores,
        evaluator="test",
    )


@pytest.fixture
def sample_eval_run(sample_eval_result):
    return EvalRun(
        run_id="run_test_001",
        models=["test-model", "bad-model"],
        dataset_name="test_dataset",
        num_prompts=1,
        results=[
            sample_eval_result,
            EvalResult(
                prompt_id="test_001",
                model_name="bad-model",
                provider="mock",
                response_text="I think the answer might be 5.",
                scores=[
                    DimensionScore(
                        dimension="accuracy",
                        score=0.2,
                        raw_score=1.0,
                        max_score=5.0,
                        explanation="Wrong answer",
                    ),
                    DimensionScore(
                        dimension="reasoning",
                        score=0.3,
                        raw_score=1.5,
                        max_score=5.0,
                        explanation="Weak reasoning",
                    ),
                    DimensionScore(
                        dimension="coherence",
                        score=0.5,
                        raw_score=2.5,
                        max_score=5.0,
                        explanation="Somewhat coherent",
                    ),
                ],
                evaluator="test",
            ),
        ],
    )
