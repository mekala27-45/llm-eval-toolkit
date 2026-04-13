"""Pydantic data models for the evaluation pipeline."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class EvalPrompt(BaseModel):
    """A single evaluation prompt with optional reference answer."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    prompt: str
    reference_answer: str | None = None
    category: str = "general"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    """An LLM's response to a prompt."""

    prompt_id: str
    model_name: str
    provider: str
    response_text: str
    latency_ms: float = 0.0
    token_count: int | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DimensionScore(BaseModel):
    """Score on a single evaluation dimension."""

    dimension: str
    score: float = Field(ge=0.0, le=1.0, description="Normalized score 0-1")
    raw_score: float = Field(description="Original rubric-scale score")
    max_score: float = Field(default=5.0)
    explanation: str = ""


class EvalResult(BaseModel):
    """Complete evaluation result for one prompt + model pair."""

    prompt_id: str
    model_name: str
    provider: str
    response_text: str
    scores: list[DimensionScore] = Field(default_factory=list)
    evaluator: str = "unknown"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def overall_score(self) -> float:
        """Average normalized score across all dimensions."""
        if not self.scores:
            return 0.0
        return sum(s.score for s in self.scores) / len(self.scores)

    def get_score(self, dimension: str) -> float | None:
        """Get the normalized score for a specific dimension."""
        for s in self.scores:
            if s.dimension == dimension:
                return s.score
        return None


class EvalRun(BaseModel):
    """A complete evaluation run containing all results."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    config: dict[str, Any] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)
    dataset_name: str = ""
    num_prompts: int = 0
    results: list[EvalResult] = Field(default_factory=list)

    @property
    def dimensions(self) -> list[str]:
        """All unique dimensions scored in this run."""
        dims: set[str] = set()
        for r in self.results:
            for s in r.scores:
                dims.add(s.dimension)
        return sorted(dims)

    def get_model_results(self, model_name: str) -> list[EvalResult]:
        """Get all results for a specific model."""
        return [r for r in self.results if r.model_name == model_name]

    def get_model_avg_scores(self, model_name: str) -> dict[str, float]:
        """Get average scores per dimension for a model."""
        results = self.get_model_results(model_name)
        if not results:
            return {}
        dim_scores: dict[str, list[float]] = {}
        for r in results:
            for s in r.scores:
                dim_scores.setdefault(s.dimension, []).append(s.score)
        return {dim: sum(vals) / len(vals) for dim, vals in dim_scores.items()}

    def leaderboard(self) -> list[dict[str, Any]]:
        """Generate a ranked leaderboard of models."""
        rows = []
        for model in self.models:
            avg_scores = self.get_model_avg_scores(model)
            overall = sum(avg_scores.values()) / len(avg_scores) if avg_scores else 0.0
            rows.append(
                {
                    "model": model,
                    "overall": round(overall, 4),
                    **{k: round(v, 4) for k, v in avg_scores.items()},
                }
            )
        rows.sort(key=lambda x: x["overall"], reverse=True)
        for i, row in enumerate(rows, 1):
            row["rank"] = i
        return rows


class HumanAnnotation(BaseModel):
    """One human annotator's scores for a model response."""

    prompt_id: str
    model_name: str
    annotator_id: str
    scores: list[DimensionScore] = Field(default_factory=list)
    notes: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Rubric(BaseModel):
    """Scoring rubric for an evaluation dimension."""

    dimension: str
    description: str = ""
    scale_min: int = 1
    scale_max: int = 5
    labels: dict[int, str] = Field(default_factory=dict)
    scoring_criteria: list[dict[str, Any]] = Field(default_factory=list)
    llm_judge_prompt: str = ""

    def normalize_score(self, raw_score: float) -> float:
        """Normalize a raw score to 0-1 range."""
        score_range = self.scale_max - self.scale_min
        if score_range == 0:
            return 1.0
        return max(0.0, min(1.0, (raw_score - self.scale_min) / score_range))
