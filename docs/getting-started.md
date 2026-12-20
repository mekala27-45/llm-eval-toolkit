# Getting Started

Get up and running with LLM Eval Toolkit in under 5 minutes. No API keys required.

---

## Installation

The `llm-eval-toolkit` name on PyPI belongs to an unrelated project, so install from source.

=== "From source"

    ```bash
    git clone https://github.com/mekala27-45/llm-eval-toolkit.git
    cd llm-eval-toolkit
    pip install -e ".[all,dev]"
    ```

=== "Docker"

    ```bash
    git clone https://github.com/mekala27-45/llm-eval-toolkit.git
    cd llm-eval-toolkit
    docker compose up
    # Dashboard available at http://localhost:8501
    ```

### Optional Extras

Install additional capabilities as needed:

```bash
# Streamlit dashboard
pip install llm-eval-toolkit[streamlit]

# HuggingFace provider
pip install llm-eval-toolkit[huggingface]

# Google Gemini provider
pip install llm-eval-toolkit[gemini]

# Everything
pip install llm-eval-toolkit[all]
```

!!! info "Python Version"
    LLM Eval Toolkit requires **Python 3.10 or later**. It is tested on Python 3.10, 3.11, 3.12, and 3.13.

---

## Quick Start -- Demo Mode

The fastest way to explore the toolkit is **demo mode**, which uses pre-generated model responses so you don't need any API keys.

### Run from the CLI

```bash
# Run a full evaluation with demo data
llm-eval run --demo
```

You'll see a Rich-formatted console output with:

- A leaderboard ranking 3 models (gemini-flash, mistral-7b, phi-3-mini)
- Scores across all 6 evaluation dimensions
- Per-prompt breakdowns with explanations

### Generate an HTML Report

```bash
llm-eval run --demo --format html --output report.html
```

Open `report.html` in your browser to see interactive Plotly charts: radar plots, heatmaps, leaderboard tables, and more.

### Export Results

```bash
# JSON export (for programmatic consumption)
llm-eval run --demo --format json --output results.json

# CSV export (for spreadsheet analysis)
llm-eval run --demo --format csv --output results.csv
```

---

## First Evaluation Walkthrough

Let's walk through a complete evaluation step by step using the Python API.

### Step 1: Load a Benchmark Dataset

```python
from llm_eval_toolkit.datasets.loader import load_dataset

# Load the math reasoning benchmark (25 prompts)
prompts = load_dataset("math_reasoning")
print(f"Loaded {len(prompts)} prompts")

# Inspect a prompt
prompt = prompts[0]
print(f"Prompt: {prompt.prompt}")
print(f"Reference: {prompt.reference_answer}")
print(f"Category: {prompt.category}")
```

### Step 2: Generate Responses with a Provider

```python
from llm_eval_toolkit.providers.mock import MockProvider

# MockProvider returns pre-generated responses (no API key)
provider = MockProvider(model_name="gemini-flash")

# Generate a response
response = provider.generate(prompt.prompt, prompt_id=prompt.id)
print(f"Model: {response.model_name}")
print(f"Response: {response.response_text[:200]}...")
```

### Step 3: Evaluate the Response

```python
from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator

evaluator = RuleBasedEvaluator()
result = evaluator.evaluate(prompt, response)

# View scores across all 6 dimensions
for score in result.scores:
    print(f"  {score.dimension:<12} {score.score:.3f}  {score.explanation}")
```

### Step 4: Run a Full Evaluation

```python
from llm_eval_toolkit.core.models import EvalRun

results = []
for p in prompts:
    resp = provider.generate(p.prompt, prompt_id=p.id)
    res = evaluator.evaluate(p, resp)
    results.append(res)

eval_run = EvalRun(
    models=["gemini-flash"],
    dataset_name="math_reasoning",
    num_prompts=len(prompts),
    results=results,
)

# Print the leaderboard
for row in eval_run.leaderboard():
    print(f"#{row['rank']} {row['model']}: {row['overall']:.3f}")
```

### Step 5: Generate a Report

```python
from llm_eval_toolkit.reporters.html import generate_html_report
from pathlib import Path

html = generate_html_report(eval_run)
Path("my_report.html").write_text(html)
print("Report saved to my_report.html")
```

---

## Configuration Basics

LLM Eval Toolkit can be configured via YAML files.

### Create a Config File

Create `eval_config.yaml`:

```yaml
provider:
  default_provider: gemini          # or mock, huggingface, openai, anthropic
  gemini_model: gemini-2.0-flash-lite
  rate_limit_rpm: 15
  cache_enabled: true

evaluator:
  default_evaluator: rule_based     # or llm_judge
  dimensions:
    - accuracy
    - reasoning
    - coherence
    - relevance
    - factuality
    - safety

output:
  format: html
  output_dir: output
  include_charts: true
```

### Use the Config File

```bash
llm-eval run --config eval_config.yaml --dataset math_reasoning
```

```python
from llm_eval_toolkit.core.config import AppConfig

config = AppConfig.from_yaml("eval_config.yaml")
print(config.provider.default_provider)  # "gemini"
print(config.evaluator.dimensions)       # ["accuracy", "reasoning", ...]
```

---

## Setting Up API Keys

!!! warning "Optional"
    API keys are only needed if you want to evaluate **live** LLM responses. Demo mode works without any keys.

Set environment variables for the providers you want to use:

```bash
# Google Gemini (free tier: 1500 requests/day)
export GEMINI_API_KEY="your-key-here"

# HuggingFace (free tier available)
export HUGGINGFACE_TOKEN="your-token-here"

# OpenAI (paid)
export OPENAI_API_KEY="your-key-here"

# Anthropic (paid)
export ANTHROPIC_API_KEY="your-key-here"
```

Or create a `.env` file in the project root:

```env
GEMINI_API_KEY=your-key-here
HUGGINGFACE_TOKEN=your-token-here
```

Check which providers are available:

```bash
llm-eval list-providers
```

---

## Next Steps

- **[Evaluation Guide](user-guide/evaluation.md)** -- Understand how scoring works across 6 dimensions
- **[Providers](user-guide/providers.md)** -- Configure HuggingFace, Gemini, and other LLM providers
- **[Datasets](user-guide/datasets.md)** -- Explore built-in benchmarks or bring your own data
- **[CLI Reference](cli-reference.md)** -- Full command reference with examples
- **[Streamlit Dashboard](streamlit-app.md)** -- Launch the interactive web UI
