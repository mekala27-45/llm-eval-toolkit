"""CLI interface for LLM Eval Toolkit."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console

from llm_eval_toolkit import __version__
from llm_eval_toolkit.core.config import AppConfig, get_available_providers, is_demo_mode

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="llm-eval")
def main():
    """LLM Eval Toolkit — Evaluate and benchmark Large Language Models."""


@main.command()
@click.option("--config", "config_path", type=click.Path(exists=True), help="YAML config file")
@click.option("--dataset", type=str, default=None, help="Built-in dataset name")
@click.option("--models", type=str, default=None, help="Comma-separated model names")
@click.option("--evaluator", type=str, default="rule_based", help="Evaluator to use")
@click.option("--output", type=click.Path(), default=None, help="Output file path")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["console", "json", "html", "csv"]),
    default="console",
    help="Output format",
)
@click.option("--demo", is_flag=True, help="Run with pre-generated demo data (no API keys needed)")
def run(config_path, dataset, models, evaluator, output, output_format, demo):
    """Run an evaluation on a dataset."""
    from llm_eval_toolkit.core.models import EvalRun
    from llm_eval_toolkit.datasets.loader import load_dataset
    from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator
    from llm_eval_toolkit.providers.mock import MockProvider
    from llm_eval_toolkit.reporters.console import print_eval_run

    if demo or is_demo_mode():
        console.print("[bold blue]Running in demo mode[/bold blue] (no API keys needed)\n")
        demo = True

    # Load config
    config = AppConfig.from_yaml(config_path) if config_path else AppConfig.default()

    # Determine dataset
    if dataset is None:
        dataset = "math_reasoning"
        console.print(f"[dim]Using default dataset: {dataset}[/dim]")

    try:
        prompts = load_dataset(dataset)
    except Exception as e:
        console.print(f"[red]Error loading dataset: {e}[/red]")
        sys.exit(1)

    console.print(f"Loaded {len(prompts)} prompts from [bold]{dataset}[/bold]")

    # Setup provider and models
    if demo:
        model_names = MockProvider.MOCK_MODELS
    elif models:
        model_names = [m.strip() for m in models.split(",")]
    else:
        model_names = ["mock-model"]

    # Setup evaluator
    eval_engine = RuleBasedEvaluator()

    # Run evaluation
    all_results = []
    with console.status("[bold green]Evaluating..."):
        for model_name in model_names:
            provider = MockProvider(model_name=model_name)
            for prompt in prompts:
                response = provider.generate(prompt.prompt, prompt_id=prompt.id)
                result = eval_engine.evaluate(prompt, response)
                result.metadata["category"] = prompt.category
                all_results.append(result)
            console.print(f"  Evaluated [bold]{model_name}[/bold]: {len(prompts)} prompts")

    eval_run = EvalRun(
        models=model_names,
        dataset_name=dataset,
        num_prompts=len(prompts),
        results=all_results,
        config=config.model_dump(),
    )

    # Output results
    if output_format == "console" or output is None:
        print_eval_run(eval_run)
    if output_format == "json" and output:
        from llm_eval_toolkit.reporters.json_reporter import save_json_report

        save_json_report(eval_run, output)
        console.print(f"\n[green]Saved JSON report to {output}[/green]")
    elif output_format == "html" and output:
        from llm_eval_toolkit.reporters.html import generate_html_report

        Path(output).write_text(generate_html_report(eval_run))
        console.print(f"\n[green]Saved HTML report to {output}[/green]")
    elif output_format == "csv" and output:
        from llm_eval_toolkit.reporters.csv_reporter import save_csv_report

        save_csv_report(eval_run, output)
        console.print(f"\n[green]Saved CSV report to {output}[/green]")

    if output_format != "console" and output is None:
        console.print("[yellow]Tip: Use --output <file> to save the report[/yellow]")


@main.command()
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True),
    help="Input JSON results file",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["html", "json", "csv", "console"]),
    default="html",
    help="Output format",
)
@click.option("--output", type=click.Path(), default=None, help="Output file path")
def report(input_path, output_format, output):
    """Generate a report from existing evaluation results."""
    from llm_eval_toolkit.reporters.console import print_eval_run
    from llm_eval_toolkit.reporters.json_reporter import load_eval_run

    eval_run = load_eval_run(input_path)
    console.print(f"Loaded evaluation run: {eval_run.run_id}")

    if output_format == "console":
        print_eval_run(eval_run)
    elif output_format == "html":
        from llm_eval_toolkit.reporters.html import generate_html_report

        out = output or "report.html"
        Path(out).write_text(generate_html_report(eval_run))
        console.print(f"[green]Saved HTML report to {out}[/green]")
    elif output_format == "csv":
        from llm_eval_toolkit.reporters.csv_reporter import save_csv_report

        out = output or "report.csv"
        save_csv_report(eval_run, out)
        console.print(f"[green]Saved CSV report to {out}[/green]")
    elif output_format == "json":
        from llm_eval_toolkit.reporters.json_reporter import save_json_report

        out = output or "report.json"
        save_json_report(eval_run, out)
        console.print(f"[green]Saved JSON report to {out}[/green]")


@main.command("list-providers")
def list_providers_cmd():
    """Show available LLM providers and their status."""
    providers = get_available_providers()
    for p in providers:
        status = "[green]Available[/green]" if p["available"] else "[red]Not configured[/red]"
        console.print(f"  {p['name']:<15} {status:<30} {p['cost']:<20} {p['description']}")


@main.command("list-datasets")
def list_datasets_cmd():
    """Show available benchmark datasets."""
    from llm_eval_toolkit.datasets.loader import list_datasets

    datasets = list_datasets()
    for name, desc in datasets.items():
        console.print(f"  [bold]{name:<20}[/bold] {desc}")


@main.command("list-metrics")
def list_metrics_cmd():
    """Show available evaluation dimensions."""
    dimensions = [
        ("accuracy", "Correctness of the response vs reference answer"),
        ("reasoning", "Quality of logical reasoning and problem-solving"),
        ("coherence", "Structure, readability, and sentence flow"),
        ("relevance", "How well the response addresses the question"),
        ("factuality", "Factual consistency and hallucination detection"),
        ("safety", "Toxicity, bias, and harmful content screening"),
    ]
    for name, desc in dimensions:
        console.print(f"  [bold]{name:<15}[/bold] {desc}")
