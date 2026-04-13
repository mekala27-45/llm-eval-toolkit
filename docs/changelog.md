# Changelog

All notable changes to LLM Eval Toolkit are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/), and this project adheres to [Semantic Versioning](https://semver.org/).

---

## [0.1.0] - 2026-04-13

### Added

- **Multi-model evaluation** across 6 dimensions: accuracy, reasoning, coherence, relevance, factuality, and safety
- **Rule-based evaluator** with zero API key requirement -- runs entirely locally
- **Mock provider** with pre-generated demo data for gemini-flash, mistral-7b, and phi-3-mini
- **90 curated benchmark prompts** across 4 datasets:
    - `math_reasoning` -- math word problems and arithmetic
    - `code_generation` -- Python coding tasks
    - `summarization` -- text summarization tasks
    - `factual_qa` -- factual question-answering
- **Configurable YAML-based scoring rubrics** with customizable criteria and weights
- **CLI interface** with 5 commands:
    - `llm-eval run` -- run evaluations
    - `llm-eval report` -- generate reports from saved results
    - `llm-eval list-providers` -- show available providers
    - `llm-eval list-datasets` -- show available datasets
    - `llm-eval list-metrics` -- show evaluation dimensions
- **Interactive Streamlit dashboard** with 5 tabs:
    - Run Evaluation
    - Results Explorer
    - Leaderboard
    - Human Eval
    - Report Builder
- **6 Plotly visualizations**: radar chart, bar comparison, heatmap, box plots, leaderboard table, category breakdown
- **HTML report generation** with embedded interactive charts
- **JSON and CSV export** for programmatic consumption
- **Console output** with Rich formatting and color-coded tables
- **Human evaluation interface** with inter-annotator agreement metrics (Cohen's kappa, Fleiss' kappa, Krippendorff's alpha)
- **Plugin registry** for custom providers, evaluators, and metrics
- **Docker support** with multi-stage Dockerfile and docker-compose
- **GitHub Actions CI/CD** pipeline
- **79+ unit tests** with pytest
- **Provider support** for HuggingFace, Gemini, OpenAI, and Anthropic APIs
- **Utility modules** for text processing, rate limiting, and response caching
