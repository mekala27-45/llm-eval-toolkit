.PHONY: install dev test lint format clean docs docker run

install:
	pip install -e .

dev:
	pip install -e ".[all,dev,docs]"

test:
	pytest --cov=llm_eval_toolkit --cov-report=html --cov-report=term-missing

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff check --fix src/ tests/
	ruff format src/ tests/

clean:
	rm -rf dist/ build/ *.egg-info .pytest_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +

docs:
	mkdocs serve

docs-build:
	mkdocs build

docker:
	docker compose up --build

run:
	streamlit run app/streamlit_app.py

demo:
	llm-eval run --demo
