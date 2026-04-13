"""Console reporter using Rich for formatted terminal output."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from llm_eval_toolkit.core.models import EvalRun


def print_eval_run(eval_run: EvalRun, console: Console | None = None) -> None:
    """Print a formatted evaluation run summary to the console."""
    console = console or Console()

    # Header
    console.print(
        Panel(
            f"[bold]LLM Eval Toolkit — Evaluation Report[/bold]\n"
            f"Run ID: {eval_run.run_id}\n"
            f"Dataset: {eval_run.dataset_name}\n"
            f"Models: {', '.join(eval_run.models)}\n"
            f"Prompts: {eval_run.num_prompts}",
            border_style="blue",
        )
    )

    # Leaderboard
    lb = eval_run.leaderboard()
    if lb:
        table = Table(title="Leaderboard", show_header=True, header_style="bold cyan")
        table.add_column("Rank", style="bold", justify="center")
        table.add_column("Model", style="bold")
        table.add_column("Overall", justify="center")

        for dim in eval_run.dimensions:
            table.add_column(dim.title(), justify="center")

        for row in lb:
            overall = row["overall"]
            overall_style = _score_style(overall)

            cells = [
                str(row["rank"]),
                row["model"],
                Text(f"{overall:.3f}", style=overall_style),
            ]
            for dim in eval_run.dimensions:
                val = row.get(dim, 0)
                cells.append(Text(f"{val:.3f}", style=_score_style(val)))

            table.add_row(*cells)

        console.print(table)

    # Summary stats
    console.print()
    for model in eval_run.models:
        avg = eval_run.get_model_avg_scores(model)
        if avg:
            overall = sum(avg.values()) / len(avg)
            console.print(f"  [bold]{model}[/bold]: Overall {overall:.3f}")


def print_result_detail(eval_run: EvalRun, console: Console | None = None) -> None:
    """Print detailed per-prompt results."""
    console = console or Console()

    for result in eval_run.results:
        console.print(f"\n[bold cyan]Prompt:[/bold cyan] {result.prompt_id}")
        console.print(f"[bold]Model:[/bold] {result.model_name}")
        console.print(f"[dim]Response:[/dim] {result.response_text[:200]}...")

        for score in result.scores:
            style = _score_style(score.score)
            console.print(
                f"  {score.dimension:>12}: [{style}]{score.score:.3f}[/{style}] "
                f"— {score.explanation}"
            )
        console.print("─" * 60)


def _score_style(score: float) -> str:
    """Get Rich style based on score value."""
    if score >= 0.8:
        return "green"
    if score >= 0.6:
        return "yellow"
    return "red"
