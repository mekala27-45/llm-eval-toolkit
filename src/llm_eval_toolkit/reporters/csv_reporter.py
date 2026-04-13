"""CSV reporter — export evaluation results as CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from llm_eval_toolkit.core.models import EvalRun


def generate_csv_report(eval_run: EvalRun) -> str:
    """Generate a CSV string of the evaluation results."""
    df = eval_run_to_dataframe(eval_run)
    return df.to_csv(index=False)


def save_csv_report(eval_run: EvalRun, path: str | Path) -> Path:
    """Save evaluation results to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = eval_run_to_dataframe(eval_run)
    df.to_csv(path, index=False)
    return path


def eval_run_to_dataframe(eval_run: EvalRun) -> pd.DataFrame:
    """Convert an EvalRun to a pandas DataFrame."""
    rows = []
    for result in eval_run.results:
        row = {
            "prompt_id": result.prompt_id,
            "model_name": result.model_name,
            "provider": result.provider,
            "evaluator": result.evaluator,
            "overall_score": result.overall_score,
        }
        for score in result.scores:
            row[f"{score.dimension}_score"] = score.score
            row[f"{score.dimension}_explanation"] = score.explanation
        rows.append(row)

    return pd.DataFrame(rows)


def leaderboard_to_dataframe(eval_run: EvalRun) -> pd.DataFrame:
    """Convert the leaderboard to a pandas DataFrame."""
    return pd.DataFrame(eval_run.leaderboard())
