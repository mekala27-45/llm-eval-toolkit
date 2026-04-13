"""Dataset loaders — load benchmark and custom datasets."""

from __future__ import annotations

import json
from pathlib import Path

from llm_eval_toolkit.core.config import get_data_dir
from llm_eval_toolkit.core.exceptions import DatasetError
from llm_eval_toolkit.core.models import EvalPrompt

BENCHMARKS_DIR = get_data_dir() / "benchmarks"

AVAILABLE_DATASETS = {
    "math_reasoning": "Math word problems and arithmetic",
    "code_generation": "Python coding tasks",
    "summarization": "Text summarization tasks",
    "factual_qa": "Factual question-answering",
}


def load_dataset(name: str) -> list[EvalPrompt]:
    """Load a built-in benchmark dataset by name."""
    if name not in AVAILABLE_DATASETS:
        available = ", ".join(AVAILABLE_DATASETS.keys())
        raise DatasetError(f"Dataset '{name}' not found. Available: {available}")

    path = BENCHMARKS_DIR / f"{name}.json"
    return load_json_dataset(path)


def load_json_dataset(path: str | Path) -> list[EvalPrompt]:
    """Load prompts from a JSON file."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Dataset file not found: {path}")

    with open(path) as f:
        data = json.load(f)

    prompts = []
    for entry in data:
        prompts.append(
            EvalPrompt(
                id=entry.get("id", ""),
                prompt=entry["prompt"],
                reference_answer=entry.get("reference_answer"),
                category=entry.get("category", "general"),
                metadata=entry.get("metadata", {}),
            )
        )
    return prompts


def load_csv_dataset(
    path: str | Path, prompt_col: str = "prompt", answer_col: str = "reference_answer"
) -> list[EvalPrompt]:
    """Load prompts from a CSV file."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    prompts = []
    for _, row in df.iterrows():
        prompts.append(
            EvalPrompt(
                prompt=str(row[prompt_col]),
                reference_answer=str(row.get(answer_col, "")) if answer_col in row else None,
                category=str(row.get("category", "general")),
            )
        )
    return prompts


def load_all_benchmarks() -> list[EvalPrompt]:
    """Load all built-in benchmark datasets combined."""
    all_prompts = []
    for name in AVAILABLE_DATASETS:
        try:
            all_prompts.extend(load_dataset(name))
        except DatasetError:
            continue
    return all_prompts


def list_datasets() -> dict[str, str]:
    """List all available built-in datasets."""
    return AVAILABLE_DATASETS.copy()
