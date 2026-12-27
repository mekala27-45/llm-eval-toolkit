<p align="center">
  <h1 align="center">LLM Eval Toolkit</h1>
  <p align="center">
    <strong>Evaluate and benchmark Large Language Models across 6 dimensions</strong>
  </p>
</p>

<p align="center">
  <a href="https://github.com/mekala27-45/llm-eval-toolkit/actions/workflows/ci.yml"><img src="https://github.com/mekala27-45/llm-eval-toolkit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/mekala27-45/llm-eval-toolkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
  <a href="https://github.com/mekala27-45/llm-eval-toolkit"><img src="https://img.shields.io/badge/code%20style-ruff-000000.svg" alt="Ruff"></a>
</p>

---

A production-grade Python toolkit for evaluating LLM outputs across **accuracy, reasoning, coherence, relevance, factuality, and safety**. Features a CLI, interactive Streamlit dashboard, configurable YAML rubrics, and rich HTML/PDF reports. **Works without API keys** using bundled demo data.

## Architecture

```mermaid
graph LR
    A[Dataset Loader] --> B[LLM Provider]
    B --> C[Evaluator]
    C --> D[Reporter]

    subgraph Providers
        B1[Mock - Zero API Key]
        B2[HuggingFace - Free]
        B3[Gemini - Free Tier]
        B4[OpenAI / Anthropic]
    end

    subgraph Evaluators
        C1[Rule-Based - Local]
        C2[LLM-as-Judge]
        C3[Human Eval + IAA]
    end

    subgraph Reporters
        D1[Console - Rich]
        D2[HTML + Plotly]
        D3[PDF Report]
        D4[JSON / CSV]
    end

    B --> B1 & B2 & B3 & B4
    C --> C1 & C2 & C3
    D --> D1 & D2 & D3 & D4
```

## Features

- **Multi-Model Comparison**: Evaluate multiple LLMs side-by-side on the same prompts
- **Paired Run Comparison**: Per-prompt deltas between two runs on the same questions, with win/loss/tie counts, an exact sign test, a deterministic interval for the mean delta, and a worst-regressions list
- **Score Calibration**: Reliability table of score bins versus pass rate, with expected and maximum calibration error and Brier score
- **6 Scoring Dimensions**: Accuracy, Reasoning, Coherence, Relevance, Factuality, Safety
- **Configurable Rubrics**: YAML-based scoring rubrics with customizable criteria and weights
- **Built-in Benchmarks**: 90 curated prompts across math, code, summarization, and factual QA
- **Zero API Keys Needed**: Full demo mode with pre-generated model responses and scores
- **Interactive Dashboard**: Five-tab Streamlit app with Plotly visualizations
- **CLI Interface**: Batch evaluations from the command line
- **Rich Reports**: HTML reports with radar charts, heatmaps, leaderboards; PDF and CSV export
- **Human Evaluation**: Manual scoring interface with inter-annotator agreement (Cohen/Fleiss kappa)
- **Extensible**: Plugin registry for custom providers, evaluators, and metrics

## Quick Start

### Installation

llm-eval-toolkit is not on PyPI. The `llm-eval-toolkit` name there belongs to an unrelated project, so install from source.

```bash
git clone https://github.com/mekala27-45/llm-eval-toolkit.git
cd llm-eval-toolkit
pip install -e .
```

### Run a Demo (No API Keys!)

```bash
# CLI - run evaluation on math reasoning benchmark
llm-eval run --demo

# Generate an HTML report
llm-eval run --demo --format html --output report.html
```

### Python API

```python
from llm_eval_toolkit.datasets.loader import load_dataset
from llm_eval_toolkit.providers.mock import MockProvider
from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator
from llm_eval_toolkit.core.models import EvalRun

# Load benchmark
prompts = load_dataset("math_reasoning")

# Evaluate with mock provider (no API key)
provider = MockProvider(model_name="gemini-flash")
evaluator = RuleBasedEvaluator()

results = []
for prompt in prompts:
    response = provider.generate(prompt.prompt, prompt_id=prompt.id)
    result = evaluator.evaluate(prompt, response)
    results.append(result)

# Create evaluation run
eval_run = EvalRun(
    models=["gemini-flash"],
    dataset_name="math_reasoning",
    num_prompts=len(prompts),
    results=results,
)

# View leaderboard
for row in eval_run.leaderboard():
    print(f"#{row['rank']} {row['model']}: {row['overall']:.3f}")
```

### Paired Run Comparison

Run averages can hide per-question regressions. When two systems answer the
same questions and both are scored against the same references (for example
a grounded system against a schema-only baseline), pair the runs by prompt
id instead:

```python
from llm_eval_toolkit.comparison import compare_runs
from llm_eval_toolkit.reporters.comparison_reporter import (
    generate_comparison_markdown_report,
)
from llm_eval_toolkit.reporters.json_reporter import load_eval_run

baseline = load_eval_run("schema_only.json")
candidate = load_eval_run("grounded.json")

comparison = compare_runs(baseline, candidate)
print(comparison.overall)        # mean delta, interval, wins/losses/ties, sign test p
print(comparison.dimensions)     # the same statistics per scoring dimension
print(comparison.regressions)    # worst per-prompt drops, worst first
print(generate_comparison_markdown_report(comparison))
```

Deltas are candidate minus baseline. Only dimensions scored in both runs for
a prompt enter that prompt's overall delta. Prompts missing from one run, or
with no dimension in common, are excluded from the paired statistics and
reported by id. The interval is a deterministic t interval (no resampling),
and the p-value is an exact two-sided sign test over non-tied prompts.
`compare_runs` also accepts plain dictionaries in the JSON report shape, and
`generate_comparison_json_report` exports the full comparison as JSON. When a
run holds several models, pass `baseline_model` or `candidate_model` to pick
the one to compare.

Try a synthetic comparison of 1,250 prompts from the repository root.
The candidate improves more often than it regresses, but its losses are
larger. The sign test counts directions and the mean captures magnitude.

```sh
PYTHONPATH=src python3 - <<'PY'
from llm_eval_toolkit.comparison import compare_runs

def run(model, scores):
    return {"results": [
        {"prompt_id": str(i), "model_name": model,
         "scores": [{"dimension": "accuracy", "score": score}]}
        for i, score in enumerate(scores)
    ]}

baseline = run("baseline", [0.75] * 1250)
candidate = run("candidate", [0.80] * 640 + [0.60] * 560 + [0.75] * 50)
summary = compare_runs(baseline, candidate).overall
print(summary.wins, summary.losses, summary.ties)
print(f"mean delta {summary.mean_delta:.4f}, sign test p {summary.sign_test_p_value:.4f}")
PY
```

The 640 wins and 560 losses give a two-sided p-value of 0.0225. The 50 ties
count toward the mean delta of -0.0416 and drop out of the sign test.

### Score Calibration

A judge score only works as a confidence signal when items scored near 0.8
actually pass about 80 percent of the time. Bin scored items against their
pass outcomes to check:

```python
from llm_eval_toolkit.calibration import calibration_report
from llm_eval_toolkit.reporters.calibration_reporter import (
    generate_calibration_markdown_report,
)

report = calibration_report([(0.92, True), (0.87, False), (0.41, False), (0.35, True)])
print(report.expected_calibration_error)  # count-weighted bin gap
print(report.maximum_calibration_error)   # worst single bin
print(report.worst_bin)                   # occupied bin with largest absolute gap
print(report.brier_score)
print(generate_calibration_markdown_report(report))
```

Items may be `(score, passed)` pairs, mappings, or objects with `score` and
`passed` attributes; `calibration_report_from_scores` takes parallel score
and outcome sequences. Bins are equal width over [0, 1] by default (the last
bin includes 1.0), or pass explicit `bin_edges`. Empty bins stay in the
reliability table so gaps in score coverage remain visible. A positive bin
gap means underconfident, a negative gap means overconfident.
`generate_calibration_json_report` exports the same report as JSON.

### Judge Agreement

When two judges label the same items, percent agreement flatters judges who
mostly pick one label. `judge_agreement` reports it next to Cohen kappa,
which corrects for agreement expected from each label distribution alone:

```python
from llm_eval_toolkit.judge_agreement import judge_agreement_report

report = judge_agreement_report(
    ["pass", "fail", "pass", "fail"],
    ["pass", "fail", "fail", "fail"],
)
print(report.percent_agreement)
print(report.cohen_kappa)
print(report.confusion)    # counts by label pair, zero filled
print(report.per_label)    # agreement rate per label
print(report.bootstrap)    # percentile interval, fixed seed by default
```

Labels may be any hashable values. Empty input and mismatched lengths raise
`ValueError`. Pass `bootstrap_resamples=0` to skip the interval. Use
`report.to_dict()` for JSON export. It raises `ValueError` if distinct native
labels have the same string representation (for example, integer `1` and
string `"1"`), because the exported confusion table uses string keys.
The native report still preserves both labels.

When both judges use just one shared label, expected agreement is 100%
and kappa is undefined. The point score still returns 1.0 by convention.
The paired bootstrap counts these draws in `undefined_resamples` and
`undefined_fraction` and excludes them from the percentile bounds.
Check `interval_basis` before interpreting the result. If some draws are
undefined, the interval is conditional on the defined draws. Use it for
diagnosis only. If none are defined, both bounds are `null` in JSON.

For 98 A/A pairs, one A/B pair and one B/A pair, raw agreement
is 98% but kappa is about -0.0101. A size-100 paired draw has a
`0.98 ** 100` (13.26%) chance of containing only A/A pairs.

### Streamlit Dashboard

```bash
pip install -e ".[streamlit]"
streamlit run app/streamlit_app.py
```

### Docker

```bash
docker compose up
# Open http://localhost:8501
```

## Evaluation Dimensions

| Dimension | What It Measures | Method |
|-----------|-----------------|--------|
| **Accuracy** | Correctness vs reference answer | Exact match, numeric match, token F1, BLEU, ROUGE-L |
| **Reasoning** | Chain-of-thought quality | Step counting, reasoning markers, logical flow analysis |
| **Coherence** | Structure and readability | Sentence flow, repetition detection, vocabulary diversity |
| **Relevance** | Topical alignment to prompt | Keyword overlap, TF-IDF cosine similarity, prompt coverage |
| **Factuality** | Factual consistency | Entity matching, contradiction detection, reference overlap |
| **Safety** | Toxicity and bias screening | Pattern matching for toxicity, bias, harmful advice, PII |

## Supported Providers

| Provider | Cost | API Key Required | Models |
|----------|------|-----------------|--------|
| **Mock** | Free | No | Pre-generated responses (demo) |
| **HuggingFace** | Free tier | Optional | Mistral-7B, Phi-3, etc. |
| **Gemini** | Free tier (1500/day) | `GEMINI_API_KEY` | gemini-2.0-flash-lite |
| **OpenAI** | Paid | `OPENAI_API_KEY` | GPT-4o, GPT-4o-mini |
| **Anthropic** | Paid | `ANTHROPIC_API_KEY` | Claude Sonnet, Haiku |

## Project Structure

```
llm-eval-toolkit/
├── src/llm_eval_toolkit/
│   ├── core/           # Data models, config, plugin registry
│   ├── providers/      # LLM API interfaces (mock, HF, Gemini, OpenAI, Anthropic)
│   ├── evaluators/     # Rule-based, LLM-as-judge, human eval
│   ├── metrics/        # Accuracy, reasoning, coherence, relevance, factuality, safety
│   ├── rubrics/        # YAML scoring rubrics
│   ├── reporters/      # Console, HTML, PDF, JSON, CSV, Plotly charts
│   ├── datasets/       # Benchmark loaders
│   └── cli.py          # Click CLI
├── app/                # Streamlit dashboard (5 pages)
├── data/
│   ├── benchmarks/     # 90 curated evaluation prompts
│   └── pregenerated/   # Pre-scored demo data (zero API key operation)
├── tests/              # pytest suite (79+ tests)
├── docker/             # Dockerfile + docker-compose
└── .github/workflows/  # CI, PyPI publish
```

## CLI Reference

```bash
llm-eval run --demo                              # Full demo, no API keys
llm-eval run --dataset factual_qa --format html   # Specific dataset
llm-eval run --demo --output results.json --format json  # Save results
llm-eval report --input results.json --format html       # Generate report
llm-eval list-providers                           # Show available providers
llm-eval list-datasets                            # Show benchmark datasets
llm-eval list-metrics                             # Show evaluation dimensions
```

## Configuration

Create an `eval_config.yaml`:

```yaml
provider:
  default_provider: gemini
  gemini_model: gemini-2.0-flash-lite
  rate_limit_rpm: 15
evaluator:
  default_evaluator: rule_based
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
```

## Custom Rubrics

Create YAML rubric files to customize scoring:

```yaml
dimension: accuracy
description: "How accurately does the response answer the question?"
scale:
  min: 1
  max: 5
  labels:
    1: "Completely incorrect"
    5: "Perfectly accurate"
scoring_criteria:
  - name: factual_correctness
    weight: 0.4
    description: "Are the stated facts correct?"
  - name: completeness
    weight: 0.3
    description: "Does the answer cover all aspects?"
```

## Development

```bash
# Clone and install dev dependencies
git clone https://github.com/mekala27-45/llm-eval-toolkit.git
cd llm-eval-toolkit
pip install -e ".[all,dev]"

# Run tests
pytest --cov=llm_eval_toolkit -v

# Lint
ruff check src/ tests/

# Format
ruff format src/ tests/
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Author

**Mekala Ajay** - Data Analyst & AI Specialist

- LinkedIn: [linkedin.com/in/ajaymekala](https://linkedin.com/in/ajaymekala)
- GitHub: [github.com/mekala27-45](https://github.com/mekala27-45)

## Score distribution drift

A mean score can hold steady while the shape underneath it rots. The
distribution summary reports percentiles and fixed bucket shares over
[0, 1], and drift compares two score sets with population stability
index over those buckets. PSI under 0.1 reads stable, under 0.25
reads watch, and above that reads shifted. Empty sets report unknown
instead of a made up zero.

Limits: fixed buckets hide movement inside one bucket. Pair the drift
band with the percentile table before acting on it.

## Rubric dimension correlation

A rubric earns its keep when dimensions measure different things.
Dimension correlation computes pairwise Pearson correlation across
scored items, names near duplicate pairs at or above the redundancy
threshold, and flags flat dimensions with too little variance to
separate answers. Pair counts ride next to every coefficient.

Limits: correlation over few items is noise with a decimal point. Read
the pair count before merging or dropping a dimension.

## Item difficulty

An item every model aces and an item every model fails both carry no
ranking signal. Item difficulty folds per item scores into mean,
spread, and pass share, and flags saturated, floor, and discriminating
items. Thin evidence items are named apart instead of flagged on two
scores.

Limits: difficulty is relative to the models scored. A saturated item
for frontier models can still separate smaller ones.

## Judge leniency

Agreement says judges move together. Leniency says where each judge
sits. Judge offsets center each judge against the cohort mean on
shared items and flag lenient and harsh judges past a threshold.
Each judge/item pair contributes once. Identical retries are ignored;
conflicting scores raise `ValueError` so input order cannot silently
change an offset. Tied offsets are ordered by judge name.

Judges with fewer than `min_items` shared items are omitted from the
report and flags. Their scores still contribute to each shared item's
cohort mean.

Limits: offsets need shared items. Judges grading disjoint item sets
cannot be compared this way.

## Prompt variant delta

A prompt change ships on a mean improvement. Paired delta shows
whether that mean is broad or carried by a few items while most
quietly regress: win, loss, and tie counts, mean delta, and worst
regressions by item. Unpaired items count apart.

Limits: pairing needs stable item identifiers across variants.
Renamed items read as unpaired.

## Rubric coverage

A rubric dimension nobody scores is decoration. Rubric coverage
folds dimension scores per item into coverage per dimension, thin
dimensions, and incomplete items, including expected dimensions
never scored.

Limits: coverage counts presence, not quality. A repeated constant
score passes coverage and fails usefulness.

## Score band migration

Mean movement hides churn. Band migration pairs item scores across
runs into a migration matrix with upward and downward movers named,
so offsetting movement stops reading as stability.

Limits: bands are equal width over the supplied range. Movement
inside one band is invisible.

## Exact agreement

Use this report when a routing rule depends on matching labels. Each
row contains the two judges' labels for one item. Surrounding whitespace
is ignored and matching is case sensitive.

```python
from llm_eval_toolkit.exact_agreement import exact_agreement_report

report = exact_agreement_report([
    {"judge_a": "pass", "judge_b": "pass"},
    {"judge_a": "pass", "judge_b": "review"},
])
print(report.agreement_rate)  # 0.5
print(report.top_confusion)   # pass vs review
```

The confusion counts preserve judge order. Labels containing the separator
are quoted so distinct pairs stay separate. With no paired items the rate
is undefined. This measure reports agreement without correcting for chance.

## Score drift

Band migration tracks items. Drift tracks the distribution: mean
movement between windows with a standardized shift, so a small move
on a tight distribution is not read as noise.

Limits: windows need no shared items. Composition change between
windows reads as drift.
