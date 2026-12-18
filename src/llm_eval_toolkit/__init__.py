"""LLM Eval Toolkit - Evaluate and benchmark Large Language Models.

Model classes load lazily so standard-library-only submodules such as
``llm_eval_toolkit.comparison`` stay importable in environments without the
full dependency set installed.
"""

from typing import Any

__version__ = "0.1.0"

_MODEL_EXPORTS = {
    "DimensionScore",
    "EvalPrompt",
    "EvalResult",
    "EvalRun",
    "HumanAnnotation",
    "ModelResponse",
}

__all__ = [
    "__version__",
    "DimensionScore",
    "EvalPrompt",
    "EvalResult",
    "EvalRun",
    "HumanAnnotation",
    "ModelResponse",
]


def __getattr__(name: str) -> Any:
    if name in _MODEL_EXPORTS:
        from llm_eval_toolkit.core import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
