# Changelog

## [0.1.0] - 2026-04-13

### Added
- Initial release
- Multi-model LLM evaluation across 6 dimensions (accuracy, reasoning, coherence, relevance, factuality, safety)
- Rule-based evaluator with zero API key requirement
- Mock provider with pre-generated demo data
- 90 curated benchmark prompts (math, code, summarization, factual QA)
- Configurable YAML-based scoring rubrics
- CLI with `run`, `report`, `list-providers`, `list-datasets`, `list-metrics` commands
- Interactive Streamlit dashboard with 5 pages
- 6 Plotly visualizations (radar, bar, heatmap, box, leaderboard, category breakdown)
- HTML report generation with embedded charts
- JSON and CSV export
- Console output with Rich formatting
- Human evaluation interface with inter-annotator agreement metrics
- Docker support with docker-compose
- GitHub Actions CI/CD pipeline
- 79+ unit tests with pytest
- Support for HuggingFace, Gemini, OpenAI, and Anthropic providers
