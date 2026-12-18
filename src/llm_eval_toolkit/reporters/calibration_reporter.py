"""Calibration reporter: export a calibration report as JSON or Markdown."""

from __future__ import annotations

import json
from pathlib import Path

from llm_eval_toolkit.calibration import CalibrationReport


def generate_calibration_json_report(report: CalibrationReport) -> str:
    """Generate a JSON string of a calibration report."""
    return json.dumps(report.to_dict(), indent=2)


def save_calibration_json_report(report: CalibrationReport, path: str | Path) -> Path:
    """Save a calibration report to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_calibration_json_report(report))
    return path


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _value(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _signed(value: float | None) -> str:
    if value is None:
        return "-"
    if round(value, 4) == 0:
        value = 0.0  # avoid rendering a negative zero gap
    return f"{value:+.4f}"


def generate_calibration_markdown_report(
    report: CalibrationReport, *, title: str = "Score calibration"
) -> str:
    """Generate a Markdown reliability table for a calibration report.

    A positive gap means items in the bin passed more often than their mean
    score predicted (underconfident); a negative gap means overconfident.
    Empty bins render with dashes so score coverage gaps stay visible.
    """
    lines = [
        f"# {_cell(title)}",
        "",
        f"Items: {report.count}. Mean score {report.mean_score:.4f}, "
        f"pass rate {report.pass_rate:.4f}.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Expected calibration error | {report.expected_calibration_error:.4f} |",
        f"| Maximum calibration error | {report.maximum_calibration_error:.4f} |",
        f"| Brier score | {report.brier_score:.4f} |",
        "",
        "## Reliability table",
        "",
        "| Score bin | Items | Mean score | Pass rate | Gap |",
        "|---|---|---|---|---|",
    ]
    last = len(report.bins) - 1
    for index, bin_ in enumerate(report.bins):
        closing = "]" if index == last else ")"
        lines.append(
            f"| [{bin_.lower:.2f}, {bin_.upper:.2f}{closing} | {bin_.count} "
            f"| {_value(bin_.mean_score)} | {_value(bin_.pass_rate)} "
            f"| {_signed(bin_.gap)} |"
        )
    lines += [
        "",
        "Gap is pass rate minus mean score: positive is underconfident, "
        "negative is overconfident.",
    ]
    return "\n".join(lines) + "\n"


def save_calibration_markdown_report(
    report: CalibrationReport, path: str | Path, *, title: str = "Score calibration"
) -> Path:
    """Save a calibration report to a Markdown file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_calibration_markdown_report(report, title=title))
    return path
