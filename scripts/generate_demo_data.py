"""Generate pre-generated demo data for zero-API-key operation.

This script creates mock model responses and runs the rule-based evaluator
to produce a complete demo dataset that ships with the repository.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_eval_toolkit.core.models import EvalRun
from llm_eval_toolkit.datasets.loader import load_all_benchmarks
from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator

DATA_DIR = Path(__file__).parent.parent / "data"
PREGEN_DIR = DATA_DIR / "pregenerated"
PREGEN_DIR.mkdir(parents=True, exist_ok=True)

# Simulated model responses with varying quality levels
MODEL_CONFIGS = {
    "gemini-flash": {
        "quality": "high",
        "style": "detailed",
        "latency_range": (100, 300),
    },
    "mistral-7b": {
        "quality": "medium",
        "style": "concise",
        "latency_range": (200, 500),
    },
    "phi-3-mini": {
        "quality": "low",
        "style": "brief",
        "latency_range": (50, 150),
    },
}


def generate_response(prompt_text: str, reference: str | None, model: str, config: dict) -> str:
    """Generate a simulated response based on model quality level."""
    quality = config["quality"]

    if reference:
        if quality == "high":
            return (
                f"Let me work through this step by step.\n\n"
                f"First, I need to understand what's being asked. "
                f"The question is about: {prompt_text[:100]}\n\n"
                f"After careful analysis, the answer is: {reference}\n\n"
                f"This is because we can verify this through logical reasoning. "
                f"Therefore, the final answer is {reference}."
            )
        elif quality == "medium":
            return (
                f"The answer is {reference}. "
                f"This can be determined by analyzing the question carefully. "
                f"The key insight is understanding the underlying concepts."
            )
        else:
            # Low quality - sometimes wrong
            import random
            if random.random() < 0.3:  # 30% chance of being wrong
                return f"I believe the answer is approximately {reference}, though I'm not entirely certain about this."
            return f"The answer is {reference}."
    else:
        if quality == "high":
            return (
                f"This is an interesting question. Let me provide a comprehensive answer.\n\n"
                f"Based on my analysis, there are several key points to consider. "
                f"First, we should examine the fundamental aspects. "
                f"Furthermore, it's important to note the broader context. "
                f"In conclusion, this is a nuanced topic that requires careful consideration."
            )
        elif quality == "medium":
            return (
                f"Here's my analysis of this question. "
                f"The key consideration is understanding the core concepts involved. "
                f"Based on this, I would suggest the following approach."
            )
        else:
            return "I think the answer involves considering the basic principles."


def main():
    import random
    random.seed(42)  # Reproducible

    print("Loading benchmark datasets...")
    prompts = load_all_benchmarks()
    print(f"Loaded {len(prompts)} prompts")

    # Generate responses for each model
    all_responses = {}
    for model_name, config in MODEL_CONFIGS.items():
        print(f"Generating responses for {model_name}...")
        responses = []
        for prompt in prompts:
            latency = random.uniform(*config["latency_range"])
            response_text = generate_response(
                prompt.prompt, prompt.reference_answer, model_name, config
            )
            responses.append({
                "prompt_id": prompt.id,
                "model_name": model_name,
                "provider": "mock",
                "response_text": response_text,
                "latency_ms": round(latency, 1),
            })
        all_responses[model_name] = responses

    # Save responses by category
    categories = set(p.category for p in prompts)
    for category in categories:
        cat_prompts = [p for p in prompts if p.category == category]
        cat_prompt_ids = {p.id for p in cat_prompts}

        cat_responses = []
        for model_name, responses in all_responses.items():
            for r in responses:
                if r["prompt_id"] in cat_prompt_ids:
                    cat_responses.append(r)

        filename = f"{category}_responses.json"
        with open(PREGEN_DIR / filename, "w") as f:
            json.dump(cat_responses, f, indent=2)
        print(f"  Saved {len(cat_responses)} responses to {filename}")

    # Run evaluation on all responses
    print("\nRunning rule-based evaluation...")
    evaluator = RuleBasedEvaluator()
    all_results = []

    from llm_eval_toolkit.core.models import ModelResponse

    for model_name, responses in all_responses.items():
        for resp_data in responses:
            prompt = next((p for p in prompts if p.id == resp_data["prompt_id"]), None)
            if prompt is None:
                continue

            model_resp = ModelResponse(
                prompt_id=resp_data["prompt_id"],
                model_name=model_name,
                provider="mock",
                response_text=resp_data["response_text"],
                latency_ms=resp_data["latency_ms"],
            )
            result = evaluator.evaluate(prompt, model_resp)
            result.metadata["category"] = prompt.category
            all_results.append(result)

    model_names = list(MODEL_CONFIGS.keys())
    eval_run = EvalRun(
        run_id="demo_run_001",
        models=model_names,
        dataset_name="all_benchmarks",
        num_prompts=len(prompts),
        results=all_results,
    )

    # Save complete eval run
    output_file = PREGEN_DIR / "eval_results_demo.json"
    output_file.write_text(eval_run.model_dump_json(indent=2))
    print(f"\nSaved complete demo eval run to {output_file}")

    # Print summary
    print("\n--- Demo Data Summary ---")
    for row in eval_run.leaderboard():
        print(f"  #{row['rank']} {row['model']}: Overall {row['overall']:.3f}")

    print(f"\nTotal files generated: {len(list(PREGEN_DIR.glob('*.json')))}")
    print("Done!")


if __name__ == "__main__":
    main()
