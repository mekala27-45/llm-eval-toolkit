"""Tests for rubric loading."""

from llm_eval_toolkit.rubrics.loader import DEFAULTS_DIR, load_default_rubrics, load_rubric


class TestRubricLoader:
    def test_load_accuracy_rubric(self):
        rubric = load_rubric(DEFAULTS_DIR / "accuracy.yaml")
        assert rubric.dimension == "accuracy"
        assert rubric.scale_min == 1
        assert rubric.scale_max == 5
        assert len(rubric.labels) == 5
        assert len(rubric.scoring_criteria) > 0
        assert rubric.llm_judge_prompt != ""

    def test_load_all_defaults(self):
        rubrics = load_default_rubrics()
        expected = {"accuracy", "reasoning", "coherence", "relevance", "factuality", "safety"}
        assert set(rubrics.keys()) == expected

    def test_rubric_normalization(self):
        rubric = load_rubric(DEFAULTS_DIR / "accuracy.yaml")
        assert rubric.normalize_score(1) == 0.0
        assert rubric.normalize_score(5) == 1.0
        assert rubric.normalize_score(3) == 0.5
