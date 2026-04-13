"""Tests for reasoning metrics."""

from llm_eval_toolkit.metrics.reasoning import (
    has_chain_of_thought,
    reasoning_depth_score,
    step_count,
)


class TestStepCount:
    def test_numbered_steps(self):
        text = "Step 1: Read the data. Step 2: Process it. Step 3: Output results."
        assert step_count(text) >= 3

    def test_no_steps(self):
        text = "The answer is 42."
        assert step_count(text) == 0

    def test_ordinal_words(self):
        text = "First, we analyze. Then, we compute. Finally, we conclude."
        assert step_count(text) >= 3


class TestChainOfThought:
    def test_has_cot(self):
        text = (
            "Let me think about this step by step. "
            "First, we know that 2+2=4. "
            "Therefore, the answer is 4. "
            "Because this is basic arithmetic."
        )
        assert has_chain_of_thought(text) is True

    def test_no_cot(self):
        text = "42."
        assert has_chain_of_thought(text) is False


class TestReasoningDepthScore:
    def test_good_reasoning(self):
        text = (
            "Let me solve this step by step. "
            "First, we need to understand the problem. "
            "Since the question asks for the sum of 2 and 2, "
            "we can calculate: 2 + 2 = 4. "
            "Therefore, the answer is 4. "
            "This is because addition is commutative."
        )
        score = reasoning_depth_score(text)
        assert score > 0.4

    def test_poor_reasoning(self):
        text = "4"
        score = reasoning_depth_score(text)
        assert score < 0.3
