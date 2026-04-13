"""Rubric loader — loads YAML rubric files into Rubric models."""

from __future__ import annotations

from pathlib import Path

import yaml

from llm_eval_toolkit.core.exceptions import RubricError
from llm_eval_toolkit.core.models import Rubric

DEFAULTS_DIR = Path(__file__).parent / "defaults"


def load_rubric(path: str | Path) -> Rubric:
    """Load a rubric from a YAML file."""
    path = Path(path)
    if not path.exists():
        raise RubricError(f"Rubric file not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    if not data:
        raise RubricError(f"Empty rubric file: {path}")

    scale = data.get("scale", {})
    return Rubric(
        dimension=data["dimension"],
        description=data.get("description", ""),
        scale_min=scale.get("min", 1),
        scale_max=scale.get("max", 5),
        labels={int(k): v for k, v in scale.get("labels", {}).items()},
        scoring_criteria=data.get("scoring_criteria", []),
        llm_judge_prompt=data.get("llm_judge_prompt", ""),
    )


def load_default_rubrics() -> dict[str, Rubric]:
    """Load all default rubric files."""
    rubrics = {}
    for yaml_file in sorted(DEFAULTS_DIR.glob("*.yaml")):
        rubric = load_rubric(yaml_file)
        rubrics[rubric.dimension] = rubric
    return rubrics


def load_rubrics_from_dir(directory: str | Path) -> dict[str, Rubric]:
    """Load all rubric YAML files from a directory."""
    directory = Path(directory)
    if not directory.exists():
        raise RubricError(f"Rubric directory not found: {directory}")

    rubrics = {}
    for yaml_file in sorted(directory.glob("*.yaml")):
        rubric = load_rubric(yaml_file)
        rubrics[rubric.dimension] = rubric
    return rubrics
