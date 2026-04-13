# Datasets

LLM Eval Toolkit ships with **4 curated benchmark datasets** containing 90 prompts across different task categories. You can also load custom datasets from JSON or CSV files.

---

## Built-in Benchmarks

| Dataset | Prompts | Category | Description |
|---------|---------|----------|-------------|
| `math_reasoning` | ~25 | Math | Word problems, arithmetic, algebra |
| `code_generation` | ~20 | Code | Python coding tasks and algorithms |
| `summarization` | ~20 | NLP | Text summarization tasks |
| `factual_qa` | ~25 | QA | Factual question-answering |

List all available datasets:

```bash
llm-eval list-datasets
```

### Loading a Built-in Dataset

=== "CLI"

    ```bash
    llm-eval run --demo --dataset math_reasoning
    llm-eval run --demo --dataset code_generation
    llm-eval run --demo --dataset factual_qa
    llm-eval run --demo --dataset summarization
    ```

=== "Python"

    ```python
    from llm_eval_toolkit.datasets.loader import load_dataset

    prompts = load_dataset("math_reasoning")
    print(f"Loaded {len(prompts)} prompts")

    for prompt in prompts[:3]:
        print(f"  [{prompt.category}] {prompt.prompt[:80]}...")
    ```

### Loading All Benchmarks

```python
from llm_eval_toolkit.datasets.loader import load_all_benchmarks

all_prompts = load_all_benchmarks()
print(f"Total: {len(all_prompts)} prompts across all datasets")
```

---

## Dataset Details

### Math Reasoning

Tests arithmetic, algebra, word problems, and multi-step mathematical reasoning.

!!! example "Sample Prompt"
    **Prompt:** "A train travels at 60 km/h for 2.5 hours, then at 80 km/h for 1.5 hours. What is the total distance traveled?"

    **Reference Answer:** "270 km"

    **Category:** `arithmetic`

### Code Generation

Evaluates Python coding ability including algorithms, data structures, and common programming patterns.

!!! example "Sample Prompt"
    **Prompt:** "Write a Python function that checks if a string is a palindrome, ignoring spaces and case."

    **Reference Answer:** `def is_palindrome(s): cleaned = s.replace(' ', '').lower(); return cleaned == cleaned[::-1]`

    **Category:** `algorithms`

### Summarization

Tests the ability to condense text while preserving key information.

!!! example "Sample Prompt"
    **Prompt:** "Summarize the following paragraph in 2-3 sentences: [long paragraph about climate change]..."

    **Category:** `summarization`

### Factual QA

Tests factual recall and knowledge accuracy across topics like science, history, and geography.

!!! example "Sample Prompt"
    **Prompt:** "What is the speed of light in a vacuum, in meters per second?"

    **Reference Answer:** "299,792,458 meters per second"

    **Category:** `science`

---

## Custom Datasets

### JSON Format

Create a JSON file with an array of prompt objects:

```json
[
  {
    "id": "custom_001",
    "prompt": "What is the capital of France?",
    "reference_answer": "Paris",
    "category": "geography",
    "metadata": {
      "difficulty": "easy",
      "source": "trivia"
    }
  },
  {
    "id": "custom_002",
    "prompt": "Explain the difference between TCP and UDP.",
    "reference_answer": "TCP is connection-oriented and reliable; UDP is connectionless and faster.",
    "category": "networking",
    "metadata": {
      "difficulty": "medium"
    }
  }
]
```

Load it:

```python
from llm_eval_toolkit.datasets.loader import load_json_dataset

prompts = load_json_dataset("my_dataset.json")
```

### CSV Format

Create a CSV file with `prompt` and optional `reference_answer` columns:

```csv
prompt,reference_answer,category
"What is 2+2?","4","math"
"Name the largest planet.","Jupiter","science"
```

Load it:

```python
from llm_eval_toolkit.datasets.loader import load_csv_dataset

prompts = load_csv_dataset(
    "my_dataset.csv",
    prompt_col="prompt",
    answer_col="reference_answer",
)
```

---

## Data Format Reference

### EvalPrompt Schema

Each prompt is represented as an `EvalPrompt` object:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | `str` | No | Unique identifier (auto-generated if omitted) |
| `prompt` | `str` | **Yes** | The question or instruction |
| `reference_answer` | `str \| None` | No | Ground truth for scoring accuracy/factuality |
| `category` | `str` | No | Task category (default: `"general"`) |
| `metadata` | `dict` | No | Arbitrary extra fields (difficulty, source, etc.) |

!!! tip "Reference Answers"
    Including reference answers significantly improves the quality of **accuracy** and **factuality** scoring. Without a reference, these dimensions default to a neutral baseline score.

### Pre-generated Response Format

The demo data files in `data/pregenerated/` follow this JSON structure:

```json
[
  {
    "prompt_id": "math_001",
    "model_name": "gemini-flash",
    "response_text": "The answer is 42...",
    "latency_ms": 150.0
  }
]
```
