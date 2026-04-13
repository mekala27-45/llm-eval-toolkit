"""JSON reporter — export evaluation results as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from llm_eval_toolkit.core.models import EvalRun


def generate_json_report(eval_run: EvalRun) -> str:
    """Generate a JSON string of the evaluation results."""
    return eval_run.model_dump_json(indent=2)


def save_json_report(eval_run: EvalRun, path: str | Path) -> Path:
    """Save evaluation results to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(eval_run.model_dump_json(indent=2))
    return path


def load_eval_run(path: str | Path) -> EvalRun:
    """Load an EvalRun from a JSON file."""
    path = Path(path)
    data = json.loads(path.read_text())
    return EvalRun(**data)
