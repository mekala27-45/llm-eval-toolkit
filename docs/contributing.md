# Contributing

Thank you for your interest in contributing to LLM Eval Toolkit! This guide will help you get started.

---

## Development Setup

```bash
# Clone the repository
git clone https://github.com/mekala27-45/llm-eval-toolkit.git
cd llm-eval-toolkit

# Install all dependencies (including dev tools)
pip install -e ".[all,dev]"

# Install pre-commit hooks
pre-commit install
```

!!! info "Python Version"
    Development requires **Python 3.10+**. We recommend using a virtual environment.

---

## Running Tests

```bash
# Run full test suite with coverage
pytest --cov=llm_eval_toolkit -v

# Run specific test file
pytest tests/unit/test_accuracy.py -v

# Run only fast tests (skip slow/integration)
pytest -m "not slow and not integration" -v
```

The project has **79+ unit tests** covering all modules.

---

## Code Style

This project uses [Ruff](https://github.com/astral-sh/ruff) for both linting and formatting:

```bash
# Check for lint issues
ruff check src/ tests/

# Auto-fix lint issues
ruff check --fix src/ tests/

# Format code
ruff format src/ tests/
```

Configuration is in `pyproject.toml`:

- Line length: 99 characters
- Rules: E, F, I, N, W, UP (pycodestyle, pyflakes, isort, naming, warnings, pyupgrade)

---

## Type Checking

```bash
mypy src/llm_eval_toolkit/
```

---

## Pull Request Process

1. **Fork** the repository on GitHub
2. **Create a feature branch**: `git checkout -b feature/your-feature`
3. **Write tests** for your changes
4. **Ensure all tests pass** and linting is clean
5. **Submit a pull request** with a clear description

!!! tip "Good PR Practices"
    - Keep PRs focused on a single change
    - Include tests for new functionality
    - Update documentation if needed
    - Follow the existing code style

---

## Adding a New Provider

1. Create a new file in `src/llm_eval_toolkit/providers/`
2. Extend `BaseLLMProvider`
3. Use the `@register_provider("name")` decorator
4. Import in `providers/__init__.py`
5. Add tests in `tests/unit/`

```python
from llm_eval_toolkit.providers.base import BaseLLMProvider
from llm_eval_toolkit.core.models import ModelResponse
from llm_eval_toolkit.core.registry import register_provider

@register_provider("my_provider")
class MyProvider(BaseLLMProvider):
    @property
    def name(self) -> str:
        return "my_provider"

    def generate(self, prompt: str, **kwargs) -> ModelResponse:
        # Your implementation here
        ...

    def is_available(self) -> bool:
        return True
```

---

## Adding a New Metric

1. Create a new file in `src/llm_eval_toolkit/metrics/`
2. Implement scoring functions that return `float` (0.0-1.0)
3. Add tests
4. Wire into `RuleBasedEvaluator` if applicable

```python
def my_metric(text: str, reference: str = "") -> float:
    """Score text on my custom dimension. Returns 0.0 to 1.0."""
    # Your scoring logic
    return score
```

---

## Adding a New Dataset

1. Create a JSON file in `data/benchmarks/`
2. Follow the prompt format:

```json
[
  {
    "id": "my_001",
    "prompt": "Your question here",
    "reference_answer": "Expected answer",
    "category": "my_category"
  }
]
```

3. Register in `datasets/loader.py`:

```python
AVAILABLE_DATASETS = {
    ...
    "my_dataset": "Description of my dataset",
}
```

---

## Project Structure

```
src/llm_eval_toolkit/
    core/           # Data models, config, plugin registry, exceptions
    providers/      # LLM API interfaces
    evaluators/     # Rule-based, LLM-as-judge, human eval
    metrics/        # Scoring functions for each dimension
    rubrics/        # YAML scoring rubrics
    reporters/      # Output formatters (console, HTML, JSON, CSV, plots)
    datasets/       # Benchmark loaders
    utils/          # Text processing, rate limiting, caching
    cli.py          # Click CLI entry point
```

---

## Reporting Issues

Found a bug or have a feature request? [Open an issue](https://github.com/mekala27-45/llm-eval-toolkit/issues) on GitHub.

Please include:

- A clear description of the problem or feature
- Steps to reproduce (for bugs)
- Expected vs actual behavior
- Python version and OS

---

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](https://github.com/mekala27-45/llm-eval-toolkit/blob/main/LICENSE).
