# Contributing to LLM Eval Toolkit

Thank you for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/mekala27-45/llm-eval-toolkit.git
cd llm-eval-toolkit
pip install -e ".[all,dev]"
pre-commit install
```

## Running Tests

```bash
pytest --cov=llm_eval_toolkit -v
```

## Code Style

This project uses [Ruff](https://github.com/astral-sh/ruff) for linting and formatting:

```bash
ruff check src/ tests/
ruff format src/ tests/
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Write tests for your changes
4. Ensure all tests pass and linting is clean
5. Submit a pull request

## Adding a New Provider

1. Create a new file in `src/llm_eval_toolkit/providers/`
2. Extend `BaseLLMProvider`
3. Use `@register_provider("name")` decorator
4. Import in `providers/__init__.py`
5. Add tests in `tests/unit/`

## Adding a New Metric

1. Create a new file in `src/llm_eval_toolkit/metrics/`
2. Implement scoring functions that return `float` (0.0-1.0)
3. Add tests
4. Wire into `RuleBasedEvaluator` if applicable
