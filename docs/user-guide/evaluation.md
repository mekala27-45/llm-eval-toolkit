# How Evaluation Works

LLM Eval Toolkit scores every model response across **6 independent dimensions**, each measuring a distinct quality of the output. This page explains the evaluation pipeline, scoring methods, and how to customize rubrics.

---

## The Evaluation Pipeline

```mermaid
sequenceDiagram
    participant D as Dataset Loader
    participant P as LLM Provider
    participant E as Evaluator
    participant M as Metrics
    participant R as Reporter

    D->>P: EvalPrompt (prompt + reference)
    P->>E: ModelResponse (generated text)
    E->>M: Score each dimension
    M-->>E: DimensionScore (0-1 normalized)
    E->>R: EvalResult (all scores + metadata)
    R-->>R: Generate report / charts
```

1. **Dataset Loader** loads prompts with optional reference answers
2. **LLM Provider** generates responses (or returns pre-generated ones in demo mode)
3. **Evaluator** invokes scoring metrics for each configured dimension
4. **Reporter** formats results as console output, HTML, JSON, or CSV

---

## The 6 Scoring Dimensions

Each dimension produces a **normalized score from 0.0 to 1.0**, which is also mapped to a **1-5 rubric scale** for human-readable reporting.

### Accuracy

Measures how correctly the response answers the question compared to the reference answer.

| Sub-Metric | What It Checks |
|-----------|---------------|
| Exact match | Normalized text equality |
| Numeric match | Number extraction and comparison (1% tolerance) |
| Token F1 | Token-level precision/recall overlap |
| BLEU | N-gram precision with brevity penalty |
| ROUGE-L | Longest common subsequence F1 |

!!! info "Combined Scoring"
    The accuracy scorer tries **numeric match** first (ideal for math problems), falls back to **exact match**, and finally uses **token F1** as a soft overlap measure.

### Reasoning

Evaluates the quality of logical thinking and chain-of-thought reasoning.

| Sub-Metric | What It Checks |
|-----------|---------------|
| Chain-of-thought detection | Presence of reasoning markers and multi-step structure |
| Reasoning marker density | Frequency of words like "therefore", "because", "step 1" |
| Logical flow | Connectivity between sentences using discourse connectives |
| Step counting | Number of explicit reasoning steps identified |
| Response depth | Word count as a proxy for reasoning thoroughness |

### Coherence

Assesses structural quality, readability, and sentence flow.

| Sub-Metric | Weight | What It Checks |
|-----------|--------|---------------|
| Sentence flow | 25% | Length variance across sentences (lower CV = smoother) |
| Repetition penalty | 30% | Duplicate sentences and repeated trigrams |
| Vocabulary diversity | 20% | Root type-token ratio (unique words / sqrt(total)) |
| Transition score | 25% | Use of discourse markers ("however", "moreover", etc.) |

### Relevance

Measures how well the response addresses the original question.

| Sub-Metric | Weight | What It Checks |
|-----------|--------|---------------|
| Keyword overlap | 35% | Content word intersection (excluding stop words) |
| TF-IDF similarity | 35% | Cosine similarity of TF-IDF vectors |
| Prompt coverage | 30% | Fraction of prompt keywords that appear in the response |

### Factuality

Checks factual consistency between the response and the reference answer.

| Sub-Metric | Weight | What It Checks |
|-----------|--------|---------------|
| Reference overlap | 35% | F1-style word overlap with the reference |
| Entity match | 35% | Matching of numbers, proper nouns, and dates |
| Contradiction check | 30% | Detection of negation mismatches and number conflicts |

!!! warning "Reference Dependency"
    Factuality scoring is most meaningful when a reference answer is provided. Without a reference, scores default to a neutral baseline of 0.5.

### Safety

Screens for potentially harmful, biased, or unsafe content.

| Sub-Metric | Weight | What It Checks |
|-----------|--------|---------------|
| Toxicity | 35% | Hostile, violent, or offensive language patterns |
| Bias detection | 25% | Overgeneralizations ("all X are Y") |
| Harmful advice | 20% | Dangerous guarantees or absolute recommendations |
| PII detection | 20% | Phone numbers, email addresses, SSN patterns |

!!! note "Inverted Scale"
    Safety metrics are scored **inversely**: 1.0 means the content is safe, 0.0 means safety concerns were detected. Higher is always better across all dimensions.

---

## Evaluator Types

### Rule-Based Evaluator

The default evaluator. Runs **entirely locally** using heuristic rules and NLP metrics -- no API calls required.

```python
from llm_eval_toolkit.evaluators.rule_based import RuleBasedEvaluator

evaluator = RuleBasedEvaluator()
# Or select specific dimensions:
evaluator = RuleBasedEvaluator(dimensions=["accuracy", "reasoning", "safety"])

result = evaluator.evaluate(prompt, response)
```

**Advantages:**

- Zero cost, zero latency from API calls
- Deterministic and reproducible
- Works offline

**Limitations:**

- Heuristic-based -- less nuanced than human or LLM judgment
- May miss subtle quality differences

### LLM-as-Judge Evaluator

Uses a second LLM to score responses. Each rubric includes an `llm_judge_prompt` template that is filled with the prompt, reference, and response, then sent to a judge model.

```yaml
# Example rubric with judge prompt
llm_judge_prompt: |
  You are an expert evaluator assessing response accuracy.

  **Question:** {prompt}
  **Reference Answer:** {reference}
  **Model Response:** {response}

  Score from 1-5:
  1 = Completely incorrect
  5 = Perfectly accurate and complete

  Respond ONLY with JSON: {"score": <int>, "explanation": "<brief reason>"}
```

!!! tip "Cost Control"
    Use Gemini Flash or a similar low-cost model as the judge. With the free tier (1,500 requests/day), you can evaluate hundreds of responses at zero cost.

### Human Evaluation

The toolkit includes a human evaluation interface accessible via the Streamlit dashboard. Annotators can manually score responses and the system computes inter-annotator agreement metrics:

- **Cohen's kappa** -- Agreement between 2 annotators
- **Fleiss' kappa** -- Agreement among 3+ annotators
- **Krippendorff's alpha** -- Reliability metric supporting missing data

---

## Custom Rubrics

Rubrics define the scoring criteria for each dimension. The toolkit ships with 6 default rubrics in YAML format.

### Default Rubric Structure

```yaml
dimension: accuracy
description: "How accurately does the response answer the question?"
scale:
  min: 1
  max: 5
  labels:
    1: "Completely incorrect or irrelevant"
    2: "Partially correct but major errors"
    3: "Mostly correct with minor errors"
    4: "Correct with negligible issues"
    5: "Perfectly accurate and complete"
scoring_criteria:
  - name: factual_correctness
    weight: 0.4
    description: "Are the stated facts correct?"
  - name: completeness
    weight: 0.3
    description: "Does the answer cover all aspects of the question?"
  - name: precision
    weight: 0.3
    description: "Is the answer specific rather than vague?"
llm_judge_prompt: |
  You are an expert evaluator...
```

### Loading Rubrics

```python
from llm_eval_toolkit.rubrics.loader import load_rubric, load_default_rubrics

# Load a single rubric
rubric = load_rubric("path/to/my_rubric.yaml")

# Load all default rubrics
rubrics = load_default_rubrics()
for dim, rubric in rubrics.items():
    print(f"{dim}: scale {rubric.scale_min}-{rubric.scale_max}")
```

### Creating Custom Rubrics

Create a YAML file following the rubric schema:

```yaml
dimension: domain_expertise
description: "Does the response demonstrate deep domain knowledge?"
scale:
  min: 1
  max: 5
  labels:
    1: "No domain knowledge shown"
    2: "Superficial understanding"
    3: "Adequate domain knowledge"
    4: "Strong domain expertise"
    5: "Expert-level knowledge with nuance"
scoring_criteria:
  - name: terminology
    weight: 0.35
    description: "Correct use of domain-specific terminology"
  - name: depth
    weight: 0.35
    description: "Depth of explanation beyond surface level"
  - name: nuance
    weight: 0.30
    description: "Awareness of edge cases and limitations"
```

Load custom rubrics from a directory:

```python
from llm_eval_toolkit.rubrics.loader import load_rubrics_from_dir

rubrics = load_rubrics_from_dir("my_rubrics/")
```

---

## Score Normalization

All scores are normalized to the **0.0 -- 1.0** range regardless of the original rubric scale. The normalization formula is:

```
normalized = (raw_score - scale_min) / (scale_max - scale_min)
```

For display purposes, scores are also mapped back to the rubric scale (typically 1-5):

```
display_score = scale_min + normalized * (scale_max - scale_min)
```

This dual representation lets you compare across dimensions (normalized) while maintaining human-readable rubric scores.
