# Reporters and Output Formats

LLM Eval Toolkit supports multiple output formats for evaluation results. Generate polished reports for stakeholders, export data for further analysis, or visualize results with interactive charts.

---

## Output Formats at a Glance

| Format | Best For | Interactive | File Extension |
|--------|----------|-------------|----------------|
| **Console** | Quick inspection, CI/CD | No | -- (stdout) |
| **HTML** | Stakeholder reports, portfolio | Yes (Plotly) | `.html` |
| **JSON** | Programmatic consumption, storage | No | `.json` |
| **CSV** | Spreadsheet analysis, pandas | No | `.csv` |

---

## Console Reporter

Renders evaluation results directly in the terminal using [Rich](https://github.com/Textualize/rich) for color-coded tables and formatting.

```bash
llm-eval run --demo --format console
```

```python
from llm_eval_toolkit.reporters.console import print_eval_run

print_eval_run(eval_run)
```

Features:

- Color-coded score cells (green/yellow/red)
- Formatted leaderboard table
- Per-model dimension breakdowns
- Works in any terminal that supports ANSI colors

!!! tip "Default Output"
    Console is the default output format. If you don't specify `--format`, results are always printed to the console.

---

## HTML Reporter

Generates a standalone HTML file with embedded Plotly charts, styled tables, and a comprehensive evaluation summary.

```bash
llm-eval run --demo --format html --output report.html
```

```python
from llm_eval_toolkit.reporters.html import generate_html_report
from pathlib import Path

html = generate_html_report(eval_run)
Path("report.html").write_text(html)
```

The HTML report includes:

- **Run metadata** -- timestamp, dataset, models evaluated
- **Leaderboard table** -- color-coded by score tier
- **Radar chart** -- multi-model dimension comparison
- **Bar chart** -- side-by-side dimension scores
- **Heatmap** -- model-by-dimension score matrix
- **Box plots** -- score distribution per model
- **Category breakdown** -- performance by task category

!!! info "Self-Contained"
    The HTML file is fully self-contained with Plotly.js loaded from CDN. No additional files needed -- just open in any browser.

---

## JSON Reporter

Exports the complete evaluation run as structured JSON, preserving all metadata, scores, and configuration.

```bash
llm-eval run --demo --format json --output results.json
```

```python
from llm_eval_toolkit.reporters.json_reporter import save_json_report, load_eval_run

# Save
save_json_report(eval_run, "results.json")

# Load back
loaded_run = load_eval_run("results.json")
```

The JSON structure includes:

```json
{
  "run_id": "a1b2c3d4e5f6g7h8",
  "timestamp": "2026-04-13T10:30:00Z",
  "models": ["gemini-flash", "mistral-7b", "phi-3-mini"],
  "dataset_name": "math_reasoning",
  "num_prompts": 25,
  "config": {},
  "results": [
    {
      "prompt_id": "math_001",
      "model_name": "gemini-flash",
      "response_text": "...",
      "scores": [
        {
          "dimension": "accuracy",
          "score": 0.85,
          "raw_score": 4.4,
          "max_score": 5.0,
          "explanation": "Response closely matches the reference answer"
        }
      ]
    }
  ]
}
```

!!! tip "Round-Trip"
    JSON reports can be loaded back as `EvalRun` objects using `load_eval_run()`, making it easy to re-generate reports in different formats or perform post-hoc analysis.

---

## CSV Reporter

Exports results as a flat CSV table -- one row per (prompt, model) pair with columns for each dimension score.

```bash
llm-eval run --demo --format csv --output results.csv
```

```python
from llm_eval_toolkit.reporters.csv_reporter import save_csv_report

save_csv_report(eval_run, "results.csv")
```

CSV columns:

| Column | Description |
|--------|-------------|
| `prompt_id` | Prompt identifier |
| `model_name` | Model that generated the response |
| `provider` | Provider name |
| `overall_score` | Average across all dimensions |
| `accuracy` | Accuracy dimension score |
| `reasoning` | Reasoning dimension score |
| `coherence` | Coherence dimension score |
| `relevance` | Relevance dimension score |
| `factuality` | Factuality dimension score |
| `safety` | Safety dimension score |

---

## Plotly Visualizations

The `reporters.plots` module provides 6 chart types built with [Plotly](https://plotly.com/python/). These are used by the HTML reporter and Streamlit dashboard.

### Radar Chart

```python
from llm_eval_toolkit.reporters.plots import radar_chart

fig = radar_chart(eval_run)
fig.show()
```

A spider/radar chart comparing models across all 6 dimensions. Each model is a colored polygon; larger area = better overall performance.

### Bar Comparison

```python
from llm_eval_toolkit.reporters.plots import bar_comparison

fig = bar_comparison(eval_run)
fig.show()
```

Grouped bar chart showing average scores per model for each dimension. Easy to spot which model excels in specific areas.

### Leaderboard Table

```python
from llm_eval_toolkit.reporters.plots import leaderboard_table

fig = leaderboard_table(eval_run)
fig.show()
```

A styled Plotly table with:

- Ranked models by overall score
- Color-coded cells: green (>= 0.8), yellow (>= 0.6), red (< 0.6)
- Per-dimension scores

### Score Distribution (Box Plots)

```python
from llm_eval_toolkit.reporters.plots import score_distribution

fig = score_distribution(eval_run)
fig.show()
```

Box plots showing the distribution of all scores per model. Reveals variance -- a high-mean model with wide spread may be less reliable than one with tighter scores.

### Dimension Heatmap

```python
from llm_eval_toolkit.reporters.plots import dimension_heatmap

fig = dimension_heatmap(eval_run)
fig.show()
```

A Model-by-Dimension heatmap using the RdYlGn (Red-Yellow-Green) color scale. Scores are annotated directly on cells for easy reading.

### Category Breakdown

```python
from llm_eval_toolkit.reporters.plots import category_breakdown

fig = category_breakdown(eval_run)
fig.show()
```

Grouped bar chart comparing model performance across task categories (e.g., arithmetic, algorithms, summarization). Shows which models are specialists vs generalists.

---

## Generating Reports from Existing Results

You can re-generate reports from previously saved JSON results:

```bash
# Generate HTML from saved JSON
llm-eval report --input results.json --format html --output report.html

# Generate CSV from saved JSON
llm-eval report --input results.json --format csv --output report.csv

# Print to console from saved JSON
llm-eval report --input results.json --format console
```

This is useful for:

- Re-formatting results without re-running evaluations
- Sharing results in multiple formats
- Post-hoc analysis of archived evaluation runs
