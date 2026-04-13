# API Reference

This page documents the core Python API for LLM Eval Toolkit. Use these classes and functions for programmatic access to the evaluation pipeline.

---

## Core Models

:material-file-code: `llm_eval_toolkit.core.models`

### EvalPrompt

A single evaluation prompt with an optional reference answer.

```python
from llm_eval_toolkit.core.models import EvalPrompt

prompt = EvalPrompt(
    id="math_001",
    prompt="What is 15% of 200?",
    reference_answer="30",
    category="arithmetic",
    metadata={"difficulty": "easy"},
)
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `id` | `str` | auto-generated | Unique identifier |
| `prompt` | `str` | **required** | The question or instruction |
| `reference_answer` | `str \| None` | `None` | Ground truth answer |
| `category` | `str` | `"general"` | Task category |
| `metadata` | `dict[str, Any]` | `{}` | Arbitrary metadata |

### ModelResponse

An LLM's response to a prompt.

```python
from llm_eval_toolkit.core.models import ModelResponse

response = ModelResponse(
    prompt_id="math_001",
    model_name="gemini-flash",
    provider="mock",
    response_text="15% of 200 is 30.",
    latency_ms=150.0,
    token_count=12,
)
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `prompt_id` | `str` | **required** | ID of the prompt this responds to |
| `model_name` | `str` | **required** | Name of the model |
| `provider` | `str` | **required** | Provider identifier |
| `response_text` | `str` | **required** | Generated text |
| `latency_ms` | `float` | `0.0` | Response latency in milliseconds |
| `token_count` | `int \| None` | `None` | Number of tokens generated |
| `timestamp` | `datetime` | now (UTC) | When the response was generated |

### DimensionScore

Score on a single evaluation dimension.

```python
from llm_eval_toolkit.core.models import DimensionScore

score = DimensionScore(
    dimension="accuracy",
    score=0.85,           # Normalized 0-1
    raw_score=4.4,        # Rubric scale (1-5)
    max_score=5.0,
    explanation="Response closely matches the reference answer",
)
```

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `dimension` | `str` | -- | Dimension name (e.g., "accuracy") |
| `score` | `float` | 0.0 - 1.0 | Normalized score |
| `raw_score` | `float` | -- | Original rubric-scale score |
| `max_score` | `float` | default 5.0 | Maximum rubric scale value |
| `explanation` | `str` | default `""` | Human-readable explanation |

### EvalResult

Complete evaluation result for one prompt + model pair.

```python
from llm_eval_toolkit.core.models import EvalResult

result = EvalResult(
    prompt_id="math_001",
    model_name="gemini-flash",
    provider="mock",
    response_text="15% of 200 is 30.",
    scores=[score],  # list of DimensionScore
    evaluator="rule_based",
)

# Properties
result.overall_score        # Average normalized score across all dimensions
result.get_score("accuracy")  # Get score for a specific dimension
```

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `overall_score` | `float` | Average of all dimension scores (property) |
| `get_score(dimension)` | `float \| None` | Normalized score for a specific dimension |

### EvalRun

A complete evaluation run containing all results.

```python
from llm_eval_toolkit.core.models import EvalRun

eval_run = EvalRun(
    models=["gemini-flash", "mistral-7b"],
    dataset_name="math_reasoning",
    num_prompts=25,
    results=all_results,
    config=config.model_dump(),
)

# Properties and methods
eval_run.dimensions                          # All unique dimensions scored
eval_run.get_model_results("gemini-flash")   # Results for one model
eval_run.get_model_avg_scores("gemini-flash")  # Avg scores per dimension
eval_run.leaderboard()                       # Ranked model list
```

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `dimensions` | `list[str]` | All unique dimension names (property) |
| `get_model_results(model)` | `list[EvalResult]` | All results for a model |
| `get_model_avg_scores(model)` | `dict[str, float]` | Average score per dimension |
| `leaderboard()` | `list[dict]` | Ranked models with scores |

### HumanAnnotation

One human annotator's scores for a model response.

```python
from llm_eval_toolkit.core.models import HumanAnnotation

annotation = HumanAnnotation(
    prompt_id="math_001",
    model_name="gemini-flash",
    annotator_id="annotator_1",
    scores=[score],
    notes="Clear and correct answer",
)
```

### Rubric

Scoring rubric for an evaluation dimension.

```python
from llm_eval_toolkit.core.models import Rubric

rubric = Rubric(
    dimension="accuracy",
    description="How accurately does the response answer the question?",
    scale_min=1,
    scale_max=5,
    labels={1: "Completely incorrect", 5: "Perfectly accurate"},
    scoring_criteria=[
        {"name": "factual_correctness", "weight": 0.4, "description": "..."}
    ],
)

# Normalize a raw score to 0-1
normalized = rubric.normalize_score(4.0)  # 0.75
```

---

## Configuration

:material-file-code: `llm_eval_toolkit.core.config`

### AppConfig

```python
from llm_eval_toolkit.core.config import AppConfig

# Load from YAML
config = AppConfig.from_yaml("eval_config.yaml")

# Use defaults (auto-detects API keys)
config = AppConfig.default()

# Access nested config
config.provider.default_provider   # "mock"
config.evaluator.dimensions        # ["accuracy", "reasoning", ...]
config.output.format               # "console"
```

### Utility Functions

```python
from llm_eval_toolkit.core.config import is_demo_mode, get_available_providers

# Check if running in demo mode (no API keys)
if is_demo_mode():
    print("No API keys detected")

# List providers and their status
for p in get_available_providers():
    print(f"{p['name']}: {p['available']}")
```

---

## Plugin Registry

:material-file-code: `llm_eval_toolkit.core.registry`

The registry provides a decorator-based plugin system for providers, evaluators, and metrics.

### Registering Plugins

```python
from llm_eval_toolkit.core.registry import (
    register_provider,
    register_evaluator,
    register_metric,
)

@register_provider("my_provider")
class MyProvider:
    ...

@register_evaluator("my_evaluator")
class MyEvaluator:
    ...

@register_metric("my_metric")
def my_metric(text: str) -> float:
    ...
```

### Retrieving Plugins

```python
from llm_eval_toolkit.core.registry import (
    get_provider,
    get_evaluator,
    get_metric,
    list_providers,
    list_evaluators,
    list_metrics,
)

provider = get_provider("mock", model_name="gemini-flash")
evaluator = get_evaluator("rule_based")
metric_fn = get_metric("my_metric")

print(list_providers())   # ["mock", "huggingface", ...]
print(list_evaluators())  # ["rule_based", ...]
```

---

## Dataset Loading

:material-file-code: `llm_eval_toolkit.datasets.loader`

```python
from llm_eval_toolkit.datasets.loader import (
    load_dataset,
    load_json_dataset,
    load_csv_dataset,
    load_all_benchmarks,
    list_datasets,
)

# Built-in datasets
prompts = load_dataset("math_reasoning")
all_prompts = load_all_benchmarks()

# Custom datasets
prompts = load_json_dataset("my_data.json")
prompts = load_csv_dataset("my_data.csv", prompt_col="question", answer_col="answer")

# List available datasets
datasets = list_datasets()
# {"math_reasoning": "Math word problems...", ...}
```

---

## Providers

:material-file-code: `llm_eval_toolkit.providers`

### BaseLLMProvider

```python
from llm_eval_toolkit.providers.base import BaseLLMProvider

class MyProvider(BaseLLMProvider):
    @property
    def name(self) -> str:
        return "my_provider"

    def generate(self, prompt: str, **kwargs) -> ModelResponse:
        ...

    def is_available(self) -> bool:
        return True
```

### MockProvider

```python
from llm_eval_toolkit.providers.mock import MockProvider

provider = MockProvider(model_name="gemini-flash")
response = provider.generate("What is 2+2?", prompt_id="q1")

# Available mock models
MockProvider.MOCK_MODELS  # ["gemini-flash", "mistral-7b", "phi-3-mini"]
```

---

## Evaluators

:material-file-code: `llm_eval_toolkit.evaluators`

### BaseEvaluator

```python
from llm_eval_toolkit.evaluators.base import BaseEvaluator

class MyEvaluator(BaseEvaluator):
    @property
    def name(self) -> str:
        return "my_evaluator"

    def evaluate(self, prompt: EvalPrompt, response: ModelResponse) -> EvalResult:
        ...

    # Optional: override for custom batch logic
    def evaluate_batch(self, prompts, responses) -> list[EvalResult]:
        ...
```

### RuleBasedEvaluator

```python
from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator

# Use all 6 dimensions
evaluator = RuleBasedEvaluator()

# Use specific dimensions
evaluator = RuleBasedEvaluator(dimensions=["accuracy", "safety"])

result = evaluator.evaluate(prompt, response)
```

---

## Rubric Loading

:material-file-code: `llm_eval_toolkit.rubrics.loader`

```python
from llm_eval_toolkit.rubrics.loader import (
    load_rubric,
    load_default_rubrics,
    load_rubrics_from_dir,
)

# Load one rubric
rubric = load_rubric("path/to/accuracy.yaml")

# Load all defaults (6 rubrics)
rubrics = load_default_rubrics()

# Load from custom directory
rubrics = load_rubrics_from_dir("my_rubrics/")
```

---

## Reporters

:material-file-code: `llm_eval_toolkit.reporters`

```python
from llm_eval_toolkit.reporters.console import print_eval_run
from llm_eval_toolkit.reporters.html import generate_html_report
from llm_eval_toolkit.reporters.json_reporter import save_json_report, load_eval_run
from llm_eval_toolkit.reporters.csv_reporter import save_csv_report

# Console
print_eval_run(eval_run)

# HTML
html = generate_html_report(eval_run)

# JSON (save and load)
save_json_report(eval_run, "results.json")
loaded = load_eval_run("results.json")

# CSV
save_csv_report(eval_run, "results.csv")
```

### Plotly Charts

```python
from llm_eval_toolkit.reporters.plots import (
    radar_chart,
    bar_comparison,
    leaderboard_table,
    score_distribution,
    dimension_heatmap,
    category_breakdown,
)

fig = radar_chart(eval_run)
fig = bar_comparison(eval_run)
fig = leaderboard_table(eval_run)
fig = score_distribution(eval_run)
fig = dimension_heatmap(eval_run)
fig = category_breakdown(eval_run)

# All return plotly.graph_objects.Figure
fig.show()        # Open in browser
fig.to_html()     # Get HTML string
fig.write_image() # Save as PNG (requires kaleido)
```

---

## Complete Example

End-to-end evaluation in Python:

```python
from llm_eval_toolkit.datasets.loader import load_dataset
from llm_eval_toolkit.providers.mock import MockProvider
from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator
from llm_eval_toolkit.core.models import EvalRun
from llm_eval_toolkit.reporters.html import generate_html_report
from llm_eval_toolkit.reporters.plots import radar_chart
from pathlib import Path

# 1. Load dataset
prompts = load_dataset("math_reasoning")

# 2. Setup
models = MockProvider.MOCK_MODELS
evaluator = RuleBasedEvaluator()

# 3. Evaluate all models
all_results = []
for model_name in models:
    provider = MockProvider(model_name=model_name)
    for prompt in prompts:
        response = provider.generate(prompt.prompt, prompt_id=prompt.id)
        result = evaluator.evaluate(prompt, response)
        result.metadata["category"] = prompt.category
        all_results.append(result)

# 4. Create evaluation run
eval_run = EvalRun(
    models=models,
    dataset_name="math_reasoning",
    num_prompts=len(prompts),
    results=all_results,
)

# 5. View leaderboard
for row in eval_run.leaderboard():
    print(f"#{row['rank']} {row['model']}: {row['overall']:.3f}")

# 6. Generate HTML report
html = generate_html_report(eval_run)
Path("full_report.html").write_text(html)

# 7. Create a radar chart
fig = radar_chart(eval_run)
fig.show()
```
