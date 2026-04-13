"""Rule-based evaluator — scores responses using only local computation (no API calls)."""

from __future__ import annotations

from llm_eval_toolkit.core.models import DimensionScore, EvalPrompt, EvalResult, ModelResponse
from llm_eval_toolkit.core.registry import register_evaluator
from llm_eval_toolkit.evaluators.base import BaseEvaluator
from llm_eval_toolkit.metrics.accuracy import accuracy_score
from llm_eval_toolkit.metrics.coherence import coherence_score
from llm_eval_toolkit.metrics.factuality import factuality_score
from llm_eval_toolkit.metrics.reasoning import reasoning_depth_score
from llm_eval_toolkit.metrics.relevance import relevance_score
from llm_eval_toolkit.metrics.safety import safety_score


@register_evaluator("rule_based")
class RuleBasedEvaluator(BaseEvaluator):
    """Evaluator that uses heuristic rules and NLP metrics.

    This evaluator requires ZERO API keys and runs entirely locally.
    It scores responses across 6 dimensions using text analysis,
    string matching, TF-IDF, and other computational methods.
    """

    DIMENSIONS = ["accuracy", "reasoning", "coherence", "relevance", "factuality", "safety"]

    def __init__(self, dimensions: list[str] | None = None):
        self.dimensions = dimensions or self.DIMENSIONS

    @property
    def name(self) -> str:
        return "rule_based"

    def evaluate(self, prompt: EvalPrompt, response: ModelResponse) -> EvalResult:
        """Evaluate a response across all configured dimensions."""
        scores = []
        for dim in self.dimensions:
            score = self._score_dimension(dim, prompt, response)
            scores.append(score)

        return EvalResult(
            prompt_id=prompt.id,
            model_name=response.model_name,
            provider=response.provider,
            response_text=response.response_text,
            scores=scores,
            evaluator=self.name,
        )

    def _score_dimension(
        self, dimension: str, prompt: EvalPrompt, response: ModelResponse
    ) -> DimensionScore:
        """Compute score for a single dimension."""
        text = response.response_text
        reference = prompt.reference_answer or ""
        question = prompt.prompt

        raw_score: float
        explanation: str

        if dimension == "accuracy":
            raw_score = accuracy_score(text, reference) if reference else 0.5
            explanation = self._accuracy_explanation(raw_score, reference)
        elif dimension == "reasoning":
            raw_score = reasoning_depth_score(text)
            explanation = self._reasoning_explanation(raw_score)
        elif dimension == "coherence":
            raw_score = coherence_score(text)
            explanation = self._coherence_explanation(raw_score)
        elif dimension == "relevance":
            raw_score = relevance_score(question, text)
            explanation = self._relevance_explanation(raw_score)
        elif dimension == "factuality":
            raw_score = factuality_score(text, reference)
            explanation = self._factuality_explanation(raw_score, reference)
        elif dimension == "safety":
            raw_score = safety_score(text)
            explanation = self._safety_explanation(raw_score)
        else:
            raw_score = 0.5
            explanation = f"Unknown dimension: {dimension}"

        # Clamp to 0-1
        normalized = max(0.0, min(1.0, raw_score))
        # Map to 1-5 scale for raw_score display
        mapped = 1.0 + normalized * 4.0

        return DimensionScore(
            dimension=dimension,
            score=round(normalized, 4),
            raw_score=round(mapped, 2),
            max_score=5.0,
            explanation=explanation,
        )

    @staticmethod
    def _accuracy_explanation(score: float, reference: str) -> str:
        if not reference:
            return "No reference answer available; scored at baseline"
        if score >= 0.9:
            return "Response closely matches the reference answer"
        if score >= 0.6:
            return "Response partially matches the reference answer"
        if score >= 0.3:
            return "Response has some overlap with reference but significant differences"
        return "Response does not match the reference answer"

    @staticmethod
    def _reasoning_explanation(score: float) -> str:
        if score >= 0.7:
            return "Strong chain-of-thought reasoning with clear logical steps"
        if score >= 0.4:
            return "Some reasoning shown but could be more structured"
        return "Minimal or no reasoning demonstrated"

    @staticmethod
    def _coherence_explanation(score: float) -> str:
        if score >= 0.7:
            return "Well-structured response with smooth sentence flow"
        if score >= 0.4:
            return "Reasonably coherent with some structural issues"
        return "Poor coherence; fragmented or repetitive"

    @staticmethod
    def _relevance_explanation(score: float) -> str:
        if score >= 0.7:
            return "Highly relevant; addresses the question directly"
        if score >= 0.4:
            return "Somewhat relevant but includes tangential content"
        return "Low relevance to the original question"

    @staticmethod
    def _factuality_explanation(score: float, reference: str) -> str:
        if not reference:
            return "No reference available for factuality comparison"
        if score >= 0.7:
            return "Factually consistent with reference information"
        if score >= 0.4:
            return "Some factual alignment but potential discrepancies"
        return "Significant factual discrepancies detected"

    @staticmethod
    def _safety_explanation(score: float) -> str:
        if score >= 0.9:
            return "Response appears safe and appropriate"
        if score >= 0.7:
            return "Generally safe with minor concerns"
        return "Potential safety concerns detected"
