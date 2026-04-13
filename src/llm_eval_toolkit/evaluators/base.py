"""Abstract base class for evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod

from llm_eval_toolkit.core.models import EvalPrompt, EvalResult, ModelResponse


class BaseEvaluator(ABC):
    """Base class for all evaluators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Evaluator identifier."""

    @abstractmethod
    def evaluate(
        self,
        prompt: EvalPrompt,
        response: ModelResponse,
    ) -> EvalResult:
        """Evaluate a single model response against a prompt."""

    def evaluate_batch(
        self,
        prompts: list[EvalPrompt],
        responses: list[ModelResponse],
    ) -> list[EvalResult]:
        """Evaluate a batch of responses. Default: sequential iteration."""
        prompt_map = {p.id: p for p in prompts}
        results = []
        for resp in responses:
            prompt = prompt_map.get(resp.prompt_id)
            if prompt:
                results.append(self.evaluate(prompt, resp))
        return results

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}>"
