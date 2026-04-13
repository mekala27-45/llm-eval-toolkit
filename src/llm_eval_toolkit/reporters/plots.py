"""Plotly chart generators for evaluation results."""

from __future__ import annotations

import plotly.graph_objects as go

from llm_eval_toolkit.core.models import EvalRun

# Color palette for models
COLORS = [
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
    "#FF97FF",
    "#FECB52",
]


def radar_chart(eval_run: EvalRun) -> go.Figure:
    """Create a radar/spider chart comparing models across all dimensions."""
    dimensions = eval_run.dimensions
    fig = go.Figure()

    for i, model in enumerate(eval_run.models):
        avg_scores = eval_run.get_model_avg_scores(model)
        values = [avg_scores.get(d, 0) for d in dimensions]
        values.append(values[0])  # Close the polygon

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=dimensions + [dimensions[0]],
                fill="toself",
                name=model,
                line_color=COLORS[i % len(COLORS)],
                opacity=0.7,
            )
        )

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Model Comparison — Radar Chart",
        showlegend=True,
        template="plotly_white",
    )
    return fig


def bar_comparison(eval_run: EvalRun) -> go.Figure:
    """Create a grouped bar chart of average scores per model per dimension."""
    dimensions = eval_run.dimensions
    fig = go.Figure()

    for i, model in enumerate(eval_run.models):
        avg_scores = eval_run.get_model_avg_scores(model)
        fig.add_trace(
            go.Bar(
                name=model,
                x=dimensions,
                y=[avg_scores.get(d, 0) for d in dimensions],
                marker_color=COLORS[i % len(COLORS)],
            )
        )

    fig.update_layout(
        barmode="group",
        title="Average Scores by Dimension",
        xaxis_title="Dimension",
        yaxis_title="Score (0-1)",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
    )
    return fig


def leaderboard_table(eval_run: EvalRun) -> go.Figure:
    """Create a styled leaderboard table."""
    lb = eval_run.leaderboard()
    if not lb:
        return go.Figure()

    dimensions = eval_run.dimensions
    headers = ["Rank", "Model", "Overall"] + [d.title() for d in dimensions]

    values = [
        [row["rank"] for row in lb],
        [row["model"] for row in lb],
        [f"{row['overall']:.3f}" for row in lb],
    ]
    for dim in dimensions:
        values.append([f"{row.get(dim, 0):.3f}" for row in lb])

    # Color cells based on score
    cell_colors = [["white"] * len(lb)] * 3  # rank, model, overall
    for dim in dimensions:
        dim_colors = []
        for row in lb:
            score = row.get(dim, 0)
            if score >= 0.8:
                dim_colors.append("#d4edda")
            elif score >= 0.6:
                dim_colors.append("#fff3cd")
            else:
                dim_colors.append("#f8d7da")
        cell_colors.append(dim_colors)

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=headers,
                    fill_color="#4a90d9",
                    font=dict(color="white", size=13),
                    align="center",
                ),
                cells=dict(
                    values=values,
                    fill_color=cell_colors,
                    align="center",
                    font=dict(size=12),
                ),
            )
        ]
    )
    fig.update_layout(title="Model Leaderboard", template="plotly_white")
    return fig


def score_distribution(eval_run: EvalRun) -> go.Figure:
    """Create box plots showing score distributions per model."""
    fig = go.Figure()

    for i, model in enumerate(eval_run.models):
        results = eval_run.get_model_results(model)
        all_scores = [s.score for r in results for s in r.scores]

        fig.add_trace(
            go.Box(
                y=all_scores,
                name=model,
                marker_color=COLORS[i % len(COLORS)],
                boxmean=True,
            )
        )

    fig.update_layout(
        title="Score Distribution by Model",
        yaxis_title="Score (0-1)",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
    )
    return fig


def dimension_heatmap(eval_run: EvalRun) -> go.Figure:
    """Create a Model x Dimension heatmap."""
    dimensions = eval_run.dimensions
    z_values = []
    model_labels = []

    for model in eval_run.models:
        avg_scores = eval_run.get_model_avg_scores(model)
        z_values.append([avg_scores.get(d, 0) for d in dimensions])
        model_labels.append(model)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=[d.title() for d in dimensions],
            y=model_labels,
            colorscale="RdYlGn",
            zmin=0,
            zmax=1,
            text=[[f"{v:.3f}" for v in row] for row in z_values],
            texttemplate="%{text}",
            textfont={"size": 14},
        )
    )

    fig.update_layout(
        title="Dimension Heatmap (Model x Dimension)",
        template="plotly_white",
    )
    return fig


def category_breakdown(eval_run: EvalRun) -> go.Figure:
    """Create a grouped bar chart of scores per task category per model."""
    # Group results by category
    categories: dict[str, dict[str, list[float]]] = {}
    for result in eval_run.results:
        cat = result.metadata.get("category", "general")
        if cat not in categories:
            categories[cat] = {}
        model = result.model_name
        if model not in categories[cat]:
            categories[cat][model] = []
        categories[cat][model].append(result.overall_score)

    if not categories:
        return go.Figure()

    cat_names = sorted(categories.keys())
    fig = go.Figure()

    for i, model in enumerate(eval_run.models):
        avg_by_cat = []
        for cat in cat_names:
            scores = categories.get(cat, {}).get(model, [])
            avg_by_cat.append(sum(scores) / len(scores) if scores else 0)

        fig.add_trace(
            go.Bar(
                name=model,
                x=cat_names,
                y=avg_by_cat,
                marker_color=COLORS[i % len(COLORS)],
            )
        )

    fig.update_layout(
        barmode="group",
        title="Performance by Task Category",
        xaxis_title="Category",
        yaxis_title="Average Score",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
    )
    return fig
