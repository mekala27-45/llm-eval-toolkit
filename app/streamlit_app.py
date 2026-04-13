"""LLM Eval Toolkit — Streamlit Dashboard."""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st

st.set_page_config(
    page_title="LLM Eval Toolkit",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from llm_eval_toolkit import __version__
from llm_eval_toolkit.core.config import is_demo_mode, get_available_providers


def main():
    # Sidebar
    with st.sidebar:
        st.title("📊 LLM Eval Toolkit")
        st.caption(f"v{__version__}")

        if is_demo_mode():
            st.info("🎯 **Demo Mode** — No API keys needed! Using pre-generated data.")
        else:
            st.success("🔑 API keys detected")

        st.divider()
        st.subheader("Providers")
        for p in get_available_providers():
            icon = "✅" if p["available"] else "❌"
            st.text(f"{icon} {p['name']} ({p['cost']})")

        st.divider()
        st.caption("Built by [Mekala Ajay](https://linkedin.com/in/ajaymekala)")
        st.caption("[GitHub](https://github.com/mekala27-45/llm-eval-toolkit)")

    # Main content
    st.title("LLM Eval Toolkit")
    st.markdown("**Evaluate and benchmark Large Language Models across 6 dimensions**")

    # Navigation tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚀 Run Evaluation",
        "🔍 Results Explorer",
        "🏆 Leaderboard",
        "👤 Human Eval",
        "📄 Report Builder",
    ])

    with tab1:
        _run_evaluation_tab()

    with tab2:
        _results_explorer_tab()

    with tab3:
        _leaderboard_tab()

    with tab4:
        _human_eval_tab()

    with tab5:
        _report_builder_tab()


def _run_evaluation_tab():
    """Tab 1: Run a new evaluation."""
    from llm_eval_toolkit.datasets.loader import list_datasets, load_dataset
    from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator
    from llm_eval_toolkit.providers.mock import MockProvider
    from llm_eval_toolkit.core.models import EvalRun

    st.header("Run Evaluation")

    col1, col2 = st.columns(2)
    with col1:
        datasets = list_datasets()
        dataset_name = st.selectbox("Dataset", list(datasets.keys()),
                                     format_func=lambda x: f"{x} — {datasets[x]}")

    with col2:
        available_models = MockProvider.MOCK_MODELS
        selected_models = st.multiselect("Models", available_models, default=available_models)

    dimensions = st.multiselect(
        "Dimensions",
        ["accuracy", "reasoning", "coherence", "relevance", "factuality", "safety"],
        default=["accuracy", "reasoning", "coherence", "relevance", "factuality", "safety"],
    )

    if st.button("🚀 Run Evaluation", type="primary", use_container_width=True):
        if not selected_models:
            st.error("Select at least one model")
            return

        try:
            prompts = load_dataset(dataset_name)
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
            return

        evaluator = RuleBasedEvaluator(dimensions=dimensions)
        all_results = []
        progress = st.progress(0, text="Evaluating...")
        total = len(selected_models) * len(prompts)
        done = 0

        for model_name in selected_models:
            provider = MockProvider(model_name=model_name)
            for prompt in prompts:
                response = provider.generate(prompt.prompt, prompt_id=prompt.id)
                result = evaluator.evaluate(prompt, response)
                result.metadata["category"] = prompt.category
                all_results.append(result)
                done += 1
                progress.progress(done / total, text=f"Evaluating {model_name}...")

        eval_run = EvalRun(
            models=selected_models,
            dataset_name=dataset_name,
            num_prompts=len(prompts),
            results=all_results,
        )

        st.session_state["eval_run"] = eval_run
        progress.progress(1.0, text="Done!")
        st.success(f"Evaluated {len(selected_models)} models on {len(prompts)} prompts!")
        st.balloons()


def _results_explorer_tab():
    """Tab 2: Explore evaluation results."""
    st.header("Results Explorer")

    eval_run = st.session_state.get("eval_run")
    if eval_run is None:
        st.info("Run an evaluation first, or it will appear here.")
        return

    # Filters
    col1, col2 = st.columns(2)
    with col1:
        selected_model = st.selectbox("Filter by Model", ["All"] + eval_run.models)
    with col2:
        categories = sorted(set(r.metadata.get("category", "general") for r in eval_run.results))
        selected_cat = st.selectbox("Filter by Category", ["All"] + categories)

    # Display results
    results = eval_run.results
    if selected_model != "All":
        results = [r for r in results if r.model_name == selected_model]
    if selected_cat != "All":
        results = [r for r in results if r.metadata.get("category") == selected_cat]

    st.write(f"Showing {len(results)} results")

    for result in results[:20]:  # Show first 20
        with st.expander(f"📝 {result.prompt_id} — {result.model_name} "
                        f"(Overall: {result.overall_score:.3f})"):
            st.markdown(f"**Response:** {result.response_text[:500]}")
            st.divider()

            score_cols = st.columns(len(result.scores))
            for col, score in zip(score_cols, result.scores):
                with col:
                    color = "green" if score.score >= 0.7 else "orange" if score.score >= 0.4 else "red"
                    st.metric(score.dimension.title(), f"{score.score:.3f}")
                    st.caption(score.explanation)


def _leaderboard_tab():
    """Tab 3: Leaderboard with charts."""
    from llm_eval_toolkit.reporters.plots import (
        radar_chart, bar_comparison, dimension_heatmap,
        score_distribution, leaderboard_table,
    )

    st.header("Leaderboard")

    eval_run = st.session_state.get("eval_run")
    if eval_run is None:
        st.info("Run an evaluation first to see the leaderboard.")
        return

    # Leaderboard table
    lb = eval_run.leaderboard()
    if lb:
        import pandas as pd
        df = pd.DataFrame(lb)
        st.dataframe(df, use_container_width=True, hide_index=True)

    # Charts
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(radar_chart(eval_run), use_container_width=True)
    with col2:
        st.plotly_chart(score_distribution(eval_run), use_container_width=True)

    st.plotly_chart(bar_comparison(eval_run), use_container_width=True)
    st.plotly_chart(dimension_heatmap(eval_run), use_container_width=True)


def _human_eval_tab():
    """Tab 4: Human evaluation interface."""
    st.header("Human Evaluation")

    eval_run = st.session_state.get("eval_run")
    if eval_run is None:
        st.info("Run an evaluation first, then manually score responses here.")
        return

    annotator_id = st.text_input("Your Name / Annotator ID", value="annotator_1")
    dimensions = ["accuracy", "reasoning", "coherence", "relevance", "factuality", "safety"]

    # Show a random result for annotation
    if eval_run.results:
        result_idx = st.number_input("Result #", 0, len(eval_run.results) - 1, 0)
        result = eval_run.results[result_idx]

        st.subheader(f"Prompt: {result.prompt_id}")
        st.markdown(f"**Model:** {result.model_name}")
        st.markdown(f"**Response:** {result.response_text[:500]}")
        st.divider()

        st.subheader("Your Scores")
        human_scores = {}
        cols = st.columns(3)
        for i, dim in enumerate(dimensions):
            with cols[i % 3]:
                human_scores[dim] = st.slider(
                    dim.title(), 1, 5, 3, key=f"human_{dim}_{result_idx}"
                )

        notes = st.text_area("Notes (optional)")

        if st.button("💾 Save Annotation", type="primary"):
            annotations = st.session_state.get("human_annotations", [])
            annotations.append({
                "prompt_id": result.prompt_id,
                "model_name": result.model_name,
                "annotator_id": annotator_id,
                "scores": human_scores,
                "notes": notes,
            })
            st.session_state["human_annotations"] = annotations
            st.success(f"Saved! Total annotations: {len(annotations)}")


def _report_builder_tab():
    """Tab 5: Generate and download reports."""
    st.header("Report Builder")

    eval_run = st.session_state.get("eval_run")
    if eval_run is None:
        st.info("Run an evaluation first to generate reports.")
        return

    st.subheader("Export Options")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📊 Download JSON", use_container_width=True):
            from llm_eval_toolkit.reporters.json_reporter import generate_json_report
            json_data = generate_json_report(eval_run)
            st.download_button(
                "💾 Save JSON", json_data, "eval_results.json",
                mime="application/json",
            )

    with col2:
        if st.button("📋 Download CSV", use_container_width=True):
            from llm_eval_toolkit.reporters.csv_reporter import generate_csv_report
            csv_data = generate_csv_report(eval_run)
            st.download_button(
                "💾 Save CSV", csv_data, "eval_results.csv",
                mime="text/csv",
            )

    with col3:
        if st.button("🌐 Download HTML Report", use_container_width=True):
            from llm_eval_toolkit.reporters.html import generate_html_report
            html_data = generate_html_report(eval_run)
            st.download_button(
                "💾 Save HTML", html_data, "eval_report.html",
                mime="text/html",
            )

    # Preview
    st.divider()
    st.subheader("Report Preview")
    from llm_eval_toolkit.reporters.plots import radar_chart, leaderboard_table
    st.plotly_chart(leaderboard_table(eval_run), use_container_width=True)
    st.plotly_chart(radar_chart(eval_run), use_container_width=True)


if __name__ == "__main__":
    main()
