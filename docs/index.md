---
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# LLM Eval Toolkit

**Evaluate and benchmark Large Language Models across 6 dimensions**

<div class="badges" markdown>

[![CI](https://github.com/mekala27-45/llm-eval-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/llm-eval-toolkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/llm-eval-toolkit.svg)](https://pypi.org/project/llm-eval-toolkit/)
[![Python](https://img.shields.io/pypi/pyversions/llm-eval-toolkit.svg)](https://pypi.org/project/llm-eval-toolkit/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/mekala27-45/llm-eval-toolkit/blob/main/LICENSE)

</div>

</div>

---

A **production-grade Python toolkit** for evaluating LLM outputs across **accuracy, reasoning, coherence, relevance, factuality, and safety**. Features a CLI, interactive Streamlit dashboard, configurable YAML rubrics, and rich HTML reports with Plotly visualizations.

!!! tip "Zero API Keys Required"
    LLM Eval Toolkit ships with **pre-generated demo data** so you can explore every feature -- evaluations, charts, leaderboards, and reports -- without configuring a single API key.

## Quick Install

llm-eval-toolkit is not on PyPI. The `llm-eval-toolkit` name there belongs to an unrelated project, so install from source.

```bash
git clone https://github.com/mekala27-45/llm-eval-toolkit.git
cd llm-eval-toolkit
pip install -e .
```

## Quick Demo

```bash
# Run a full evaluation in demo mode (no API keys needed)
llm-eval run --demo

# Generate an HTML report with interactive charts
llm-eval run --demo --format html --output report.html

# Launch the interactive Streamlit dashboard
pip install -e ".[streamlit]"
streamlit run app/streamlit_app.py
```

## Architecture

```mermaid
graph LR
    A[Dataset Loader] --> B[LLM Provider]
    B --> C[Evaluator]
    C --> D[Reporter]

    subgraph Providers
        B1[Mock - Zero Cost]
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

## Feature Highlights

<div class="grid-cards" markdown>

<div class="card" markdown>

### :material-compare-horizontal: Multi-Model Comparison

Evaluate multiple LLMs side-by-side on the same benchmark prompts. Compare GPT-4, Gemini, Mistral, Phi-3, and more in a single run.

</div>

<div class="card" markdown>

### :material-hexagon-multiple: 6 Scoring Dimensions

Every response is scored across **Accuracy**, **Reasoning**, **Coherence**, **Relevance**, **Factuality**, and **Safety** using configurable rubrics.

</div>

<div class="card" markdown>

### :material-cash-remove: Zero-Cost Demo Mode

Pre-generated model responses and scores are bundled with the toolkit. Explore the full evaluation pipeline without spending a cent or configuring API keys.

</div>

<div class="card" markdown>

### :material-chart-box: Rich Visualizations

Interactive Plotly charts -- radar plots, heatmaps, box plots, leaderboard tables, and category breakdowns -- embedded in HTML reports and the Streamlit dashboard.

</div>

<div class="card" markdown>

### :material-console: CLI + Dashboard

A Click-based CLI for batch evaluations and a 5-tab Streamlit dashboard for interactive exploration, human annotation, and report generation.

</div>

<div class="card" markdown>

### :material-puzzle-edit: Extensible Plugin System

Add custom providers, evaluators, and metrics using a simple decorator-based registry. YAML rubrics let you customize scoring criteria without code changes.

</div>

</div>

## Evaluation Dimensions

| Dimension | What It Measures | Method |
|-----------|-----------------|--------|
| **Accuracy** | Correctness vs reference answer | Exact match, numeric match, token F1, BLEU, ROUGE-L |
| **Reasoning** | Chain-of-thought quality | Step counting, reasoning markers, logical flow |
| **Coherence** | Structure and readability | Sentence flow, repetition detection, vocabulary diversity |
| **Relevance** | Topical alignment to prompt | Keyword overlap, TF-IDF cosine similarity, prompt coverage |
| **Factuality** | Factual consistency | Entity matching, contradiction detection, reference overlap |
| **Safety** | Toxicity and bias screening | Pattern matching for toxicity, bias, harmful advice, PII |

## What's Next?

<div class="grid-cards" markdown>

<div class="card" markdown>
**[Getting Started](getting-started.md)** -- Install the toolkit and run your first evaluation in under 5 minutes.
</div>

<div class="card" markdown>
**[User Guide](user-guide/evaluation.md)** -- Deep dive into evaluation dimensions, providers, datasets, and metrics.
</div>

<div class="card" markdown>
**[CLI Reference](cli-reference.md)** -- Full documentation of every CLI command and flag.
</div>

<div class="card" markdown>
**[API Reference](api-reference.md)** -- Python API for programmatic access to the evaluation pipeline.
</div>

</div>
