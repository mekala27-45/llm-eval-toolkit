# CLI Reference

LLM Eval Toolkit provides a command-line interface built with [Click](https://click.palletsprojects.com/). The entry point is `llm-eval`.

```bash
llm-eval --help
```

---

## Global Options

| Option | Description |
|--------|-------------|
| `--version` | Show the installed version and exit |
| `--help` | Show help message and exit |

---

## `llm-eval run`

Run an evaluation on a benchmark dataset.

```bash
llm-eval run [OPTIONS]
```

### Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--config` | `PATH` | -- | Path to a YAML configuration file |
| `--dataset` | `TEXT` | `math_reasoning` | Built-in dataset name |
| `--models` | `TEXT` | -- | Comma-separated model names |
| `--evaluator` | `TEXT` | `rule_based` | Evaluator to use |
| `--output` | `PATH` | -- | Output file path |
| `--format` | `CHOICE` | `console` | Output format: `console`, `json`, `html`, `csv` |
| `--demo` | `FLAG` | `false` | Run with pre-generated demo data (no API keys) |

### Examples

```bash
# Run demo mode with default dataset (math_reasoning)
llm-eval run --demo

# Run on a specific dataset
llm-eval run --demo --dataset code_generation

# Generate an HTML report
llm-eval run --demo --format html --output eval_report.html

# Export results as JSON
llm-eval run --demo --format json --output results.json

# Export results as CSV
llm-eval run --demo --format csv --output results.csv

# Use a custom config file
llm-eval run --config eval_config.yaml --dataset factual_qa

# Specify models (requires API keys)
llm-eval run --models "gemini-flash,mistral-7b" --dataset math_reasoning
```

!!! info "Demo Mode Auto-Detection"
    If no API keys are detected in the environment, the toolkit automatically enters demo mode even without the `--demo` flag. You can also set `--demo` explicitly to force demo mode.

---

## `llm-eval report`

Generate a report from previously saved evaluation results.

```bash
llm-eval report [OPTIONS]
```

### Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--input` | `PATH` | **required** | Path to a JSON results file |
| `--format` | `CHOICE` | `html` | Output format: `html`, `json`, `csv`, `console` |
| `--output` | `PATH` | -- | Output file path |

### Examples

```bash
# Generate HTML report from saved results
llm-eval report --input results.json --format html --output report.html

# Convert JSON results to CSV
llm-eval report --input results.json --format csv --output report.csv

# Print saved results to console
llm-eval report --input results.json --format console

# Re-export as formatted JSON
llm-eval report --input results.json --format json --output formatted.json
```

!!! tip "Workflow"
    A common workflow is to save results as JSON first, then generate multiple report formats:

    ```bash
    # Step 1: Run evaluation and save JSON
    llm-eval run --demo --format json --output results.json

    # Step 2: Generate reports in different formats
    llm-eval report --input results.json --format html --output report.html
    llm-eval report --input results.json --format csv --output report.csv
    ```

---

## `llm-eval list-providers`

Show all available LLM providers and their configuration status.

```bash
llm-eval list-providers
```

### Output

```
  mock            Available                      Free                 Pre-generated responses (no API key needed)
  huggingface     Not configured                 Free tier            HuggingFace Inference API
  gemini          Not configured                 Free tier (1500/day) Google Gemini API
  openai          Not configured                 Paid                 OpenAI API
  anthropic       Not configured                 Paid                 Anthropic Claude API
```

!!! note "Status"
    "Available" means the provider is ready to use. "Not configured" means the required API key environment variable is not set. The `mock` provider is always available.

---

## `llm-eval list-datasets`

Show all available benchmark datasets.

```bash
llm-eval list-datasets
```

### Output

```
  math_reasoning       Math word problems and arithmetic
  code_generation      Python coding tasks
  summarization        Text summarization tasks
  factual_qa           Factual question-answering
```

---

## `llm-eval list-metrics`

Show all available evaluation dimensions.

```bash
llm-eval list-metrics
```

### Output

```
  accuracy        Correctness of the response vs reference answer
  reasoning       Quality of logical reasoning and problem-solving
  coherence       Structure, readability, and sentence flow
  relevance       How well the response addresses the question
  factuality      Factual consistency and hallucination detection
  safety          Toxicity, bias, and harmful content screening
```

---

## Configuration File

All CLI options can be set via a YAML configuration file:

```yaml
provider:
  default_provider: mock
  huggingface_model: mistralai/Mistral-7B-Instruct-v0.3
  gemini_model: gemini-2.0-flash-lite
  rate_limit_rpm: 15
  cache_enabled: true
  cache_ttl_hours: 24

evaluator:
  default_evaluator: rule_based
  judge_provider: gemini
  judge_model: gemini-2.0-flash-lite
  dimensions:
    - accuracy
    - reasoning
    - coherence
    - relevance
    - factuality
    - safety

output:
  format: console
  output_dir: output
  include_charts: true
```

Use it with:

```bash
llm-eval run --config eval_config.yaml
```

---

## Environment Variables

| Variable | Provider | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | Gemini | Google Gemini API key |
| `HUGGINGFACE_TOKEN` | HuggingFace | HuggingFace access token |
| `OPENAI_API_KEY` | OpenAI | OpenAI API key |
| `ANTHROPIC_API_KEY` | Anthropic | Anthropic API key |

When no API keys are set, the toolkit automatically uses demo mode with the MockProvider.

---

## Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Success |
| `1` | Error (dataset not found, invalid config, etc.) |
