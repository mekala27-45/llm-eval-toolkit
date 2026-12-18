"""Comparison reporter — export a paired run comparison as JSON or Markdown."""

from __future__ import annotations

import json
from pathlib import Path

from llm_eval_toolkit.comparison import PairedComparison


def generate_comparison_json_report(comparison: PairedComparison) -> str:
    """Generate a JSON string of a paired run comparison."""
    return json.dumps(comparison.to_dict(), indent=2)


def save_comparison_json_report(comparison: PairedComparison, path: str | Path) -> Path:
    """Save a paired run comparison to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_comparison_json_report(comparison))
    return path


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _signed(value: float) -> str:
    if round(value, 4) == 0:
        value = 0.0  # avoid rendering a negative zero delta
    return f"{value:+.4f}"


def generate_comparison_markdown_report(comparison: PairedComparison) -> str:
    """Generate a Markdown report of a paired run comparison.

    Deltas are candidate minus baseline, so positive is an improvement.
    The interval is a deterministic t interval for the mean delta and the
    p-value is an exact two-sided sign test over non-tied prompts.
    """
    overall = comparison.overall
    ci_low, ci_high = overall.mean_delta_ci95
    lines = [
        f"# Paired comparison: {_cell(comparison.candidate_label)}"
        f" vs {_cell(comparison.baseline_label)}",
        "",
        f"Paired prompts: {comparison.paired_count}. "
        f"Wins {overall.wins}, losses {overall.losses}, ties {overall.ties} "
        f"for {_cell(comparison.candidate_label)}.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Mean overall delta | {_signed(overall.mean_delta)} |",
        f"| Median overall delta | {_signed(overall.median_delta)} |",
        f"| 95% interval for mean delta | [{_signed(ci_low)}, {_signed(ci_high)}] |",
        f"| Sign test p-value | {overall.sign_test_p_value:.4f} |",
        "",
        "## Dimensions",
        "",
        "| Dimension | Paired | Baseline mean | Candidate mean | Mean delta "
        "| Wins | Losses | Ties | Sign test p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dim in comparison.dimensions.values():
        lines.append(
            f"| {_cell(dim.dimension)} | {dim.count} | {dim.baseline_mean:.4f} "
            f"| {dim.candidate_mean:.4f} | {_signed(dim.mean_delta)} "
            f"| {dim.wins} | {dim.losses} | {dim.ties} "
            f"| {dim.sign_test_p_value:.4f} |"
        )

    lines += ["", "## Worst regressions", ""]
    if comparison.regressions:
        lines += [
            "| Prompt | Baseline | Candidate | Overall delta | Worst dimension delta |",
            "|---|---|---|---|---|",
        ]
        for item in comparison.regressions:
            worst_dim, worst_delta = min(
                item.dimension_deltas.items(), key=lambda pair: pair[1]
            )
            lines.append(
                f"| {_cell(item.prompt_id)} | {item.baseline_overall:.4f} "
                f"| {item.candidate_overall:.4f} | {_signed(item.overall_delta)} "
                f"| {_cell(worst_dim)} {_signed(worst_delta)} |"
            )
    else:
        lines.append("No paired prompt regressed.")

    excluded = [
        ("Only in baseline", comparison.unmatched_baseline_ids),
        ("Only in candidate", comparison.unmatched_candidate_ids),
        ("Paired but no shared dimension", comparison.incomparable_ids),
    ]
    if any(ids for _, ids in excluded):
        lines += ["", "## Excluded prompts", ""]
        for label, ids in excluded:
            if ids:
                joined = ", ".join(_cell(prompt_id) for prompt_id in ids)
                lines.append(f"- {label} ({len(ids)}): {joined}")

    return "\n".join(lines) + "\n"


def save_comparison_markdown_report(comparison: PairedComparison, path: str | Path) -> Path:
    """Save a paired run comparison to a Markdown file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_comparison_markdown_report(comparison))
    return path
