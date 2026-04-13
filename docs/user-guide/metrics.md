# Metrics Reference

This page provides a detailed reference for every metric implemented in LLM Eval Toolkit. Metrics are organized by the 6 evaluation dimensions, plus inter-annotator agreement metrics for human evaluation.

---

## Accuracy Metrics

:material-file-code: `llm_eval_toolkit.metrics.accuracy`

Accuracy metrics compare the model's response against a reference answer to measure correctness.

### Exact Match

```python
from llm_eval_toolkit.metrics.accuracy import exact_match

score = exact_match("Paris", "paris")  # 1.0 (case-insensitive)
score = exact_match("Paris", "London")  # 0.0
```

Normalizes both strings (lowercased, stripped) before comparison. Returns `1.0` for a match, `0.0` otherwise.

### Numeric Match

```python
from llm_eval_toolkit.metrics.accuracy import numeric_match

score = numeric_match("The answer is 42", "42")        # 1.0
score = numeric_match("approximately 3.14", "3.14159")  # 1.0 (within 1%)
score = numeric_match("100", "200")                     # 0.0
```

Extracts the first number from each string and checks if they match within a **1% relative tolerance**. Ideal for math and science benchmarks.

### Token F1

```python
from llm_eval_toolkit.metrics.accuracy import token_f1

score = token_f1(
    "The capital of France is Paris",
    "Paris is the capital of France"
)  # High F1 (same tokens, different order)
```

Computes the F1 score at the token level:

- **Precision** = common tokens / predicted tokens
- **Recall** = common tokens / reference tokens
- **F1** = 2 * precision * recall / (precision + recall)

### BLEU Score

```python
from llm_eval_toolkit.metrics.accuracy import bleu_score

score = bleu_score(predicted, reference, max_n=4)
```

A simplified BLEU implementation using unigram through 4-gram precision with a brevity penalty. Computes the geometric mean of n-gram precisions.

### ROUGE-L

```python
from llm_eval_toolkit.metrics.accuracy import rouge_l

score = rouge_l(predicted, reference)
```

Computes ROUGE-L using the Longest Common Subsequence (LCS):

- Finds the longest ordered sequence of words common to both texts
- Returns the F1 score of LCS precision and recall

### Combined Accuracy Score

```python
from llm_eval_toolkit.metrics.accuracy import accuracy_score

# Tries numeric match -> exact match -> token F1 (in order)
score = accuracy_score(predicted, reference)
```

!!! info "Scoring Priority"
    The combined scorer uses a **cascade strategy**: it tries numeric match first (returns immediately if the reference contains a number), then exact match, and finally falls back to token F1 for a soft overlap score.

---

## Reasoning Metrics

:material-file-code: `llm_eval_toolkit.metrics.reasoning`

Reasoning metrics evaluate the quality of logical thinking and chain-of-thought structure.

### Chain-of-Thought Detection

```python
from llm_eval_toolkit.metrics.reasoning import has_chain_of_thought

has_cot = has_chain_of_thought(response_text)  # True/False
```

Returns `True` if the response has at least 2 reasoning markers (e.g., "because", "therefore", "step 1"), 2+ explicit steps, or 3+ sentences.

### Reasoning Marker Density

```python
from llm_eval_toolkit.metrics.reasoning import reasoning_marker_density

density = reasoning_marker_density(response_text)  # 0.0 to 1.0
```

Counts occurrences of 30+ reasoning markers (including "because", "therefore", "first", "next", "let me", "given that") and normalizes by sentence count.

**Tracked markers include:**

`because`, `therefore`, `since`, `thus`, `hence`, `first`, `second`, `third`, `finally`, `next`, `then`, `step 1-5`, `to begin`, `in conclusion`, `as a result`, `this means`, `it follows`, `let me`, `we can`, `we need to`, `given that`, `assuming`, `consider`

### Logical Flow Score

```python
from llm_eval_toolkit.metrics.reasoning import logical_flow_score

flow = logical_flow_score(response_text)  # 0.0 to 1.0
```

Measures sentence-to-sentence connectivity by checking for discourse connectives ("therefore", "however", "moreover", "consequently", etc.) in the first 50 characters of each sentence after the first.

### Combined Reasoning Score

```python
from llm_eval_toolkit.metrics.reasoning import reasoning_depth_score

score = reasoning_depth_score(response_text)  # 0.0 to 1.0
```

Combines 5 signals with equal weight:

1. Chain-of-thought presence (0.6 if present, 0.1 otherwise)
2. Reasoning marker density
3. Logical flow score
4. Step count bonus (0.2 per step, max 1.0)
5. Response length (words / 100, max 1.0)

---

## Coherence Metrics

:material-file-code: `llm_eval_toolkit.metrics.coherence`

Coherence metrics assess the structural quality and readability of text.

### Sentence Flow Score

```python
from llm_eval_toolkit.metrics.coherence import sentence_flow_score

flow = sentence_flow_score(response_text)  # 0.0 to 1.0
```

Measures consistency of sentence lengths using the **coefficient of variation** (CV). Lower CV means more uniform sentence lengths, which generally indicates smoother reading flow.

- CV 0.0-0.3: Good flow (score ~0.8-1.0)
- CV 0.3-0.8: Moderate flow (score ~0.4-0.8)
- CV > 0.8: Poor flow (score < 0.4)

### Repetition Penalty

```python
from llm_eval_toolkit.metrics.coherence import repetition_penalty

penalty = repetition_penalty(response_text)  # 1.0 (no repetition) to 0.0
```

Detects two types of repetition:

1. **Duplicate sentences** -- ratio of unique to total sentences
2. **Trigram repetition** -- penalizes any 3-word phrase that appears more than twice

### Vocabulary Diversity

```python
from llm_eval_toolkit.metrics.coherence import vocabulary_diversity

diversity = vocabulary_diversity(response_text)  # 0.0 to 1.0
```

Uses a **root type-token ratio** (unique words / sqrt(total words)) to measure vocabulary richness in a way that's less sensitive to text length than raw TTR.

### Transition Score

```python
from llm_eval_toolkit.metrics.coherence import transition_score

transitions = transition_score(response_text)  # 0.0 to 1.0
```

Counts discourse markers ("however", "moreover", "for example", "in conclusion", etc.) and scores based on an ideal ratio of ~1 transition per 3-4 sentences. Too few or too many transitions both reduce the score.

### Combined Coherence Score

```python
from llm_eval_toolkit.metrics.coherence import coherence_score

score = coherence_score(response_text)  # 0.0 to 1.0
```

Weighted combination: sentence flow (25%), repetition (30%), vocabulary diversity (20%), transitions (25%).

---

## Relevance Metrics

:material-file-code: `llm_eval_toolkit.metrics.relevance`

Relevance metrics measure how well the response addresses the original prompt.

### Keyword Overlap

```python
from llm_eval_toolkit.metrics.relevance import keyword_overlap

overlap = keyword_overlap(prompt, response)  # 0.0 to 1.0
```

Computes the fraction of content words (excluding 100+ stop words) in the prompt that also appear in the response.

### TF-IDF Similarity

```python
from llm_eval_toolkit.metrics.relevance import tfidf_similarity

similarity = tfidf_similarity(prompt, response)  # 0.0 to 1.0
```

Builds TF-IDF vectors for both the prompt and response (using a 2-document corpus) and computes **cosine similarity**. Gives higher weight to distinctive terms.

### Prompt Coverage

```python
from llm_eval_toolkit.metrics.relevance import prompt_coverage

coverage = prompt_coverage(prompt, response)  # 0.0 to 1.0
```

Checks what fraction of the prompt's content words appear anywhere in the response text (case-insensitive substring matching).

### Combined Relevance Score

```python
from llm_eval_toolkit.metrics.relevance import relevance_score

score = relevance_score(prompt, response)  # 0.0 to 1.0
```

Weighted combination: keyword overlap (35%), TF-IDF similarity (35%), prompt coverage (30%).

---

## Factuality Metrics

:material-file-code: `llm_eval_toolkit.metrics.factuality`

Factuality metrics check whether the response is factually consistent with a reference answer.

### Reference Overlap

```python
from llm_eval_toolkit.metrics.factuality import reference_overlap

overlap = reference_overlap(response, reference)  # 0.0 to 1.0
```

Computes F1-style word overlap between the response and reference. Returns 0.5 if no reference is provided.

### Entity Match

```python
from llm_eval_toolkit.metrics.factuality import entity_match

match = entity_match(response, reference)  # 0.0 to 1.0
```

Extracts **key entities** (numbers, capitalized words, dates) from both texts and checks what fraction of reference entities appear in the response.

**Extracted entity types:**

- Numbers and decimals (e.g., `42`, `3.14`)
- Capitalized words (potential proper nouns, excluding sentence starters)
- Dates in ISO format (`2024-01-15`) and natural format (`January 15`)

### Contradiction Check

```python
from llm_eval_toolkit.metrics.factuality import contradiction_check

score = contradiction_check(response, reference)  # 1.0 (safe) to 0.0 (contradiction)
```

Detects contradictions through:

1. **Number mismatches** -- different numbers in response vs reference
2. **Negation flips** -- e.g., reference says "is" but response says "is not"

Checks 14 negation pairs including `is/is not`, `can/cannot`, `true/false`, `correct/incorrect`, `possible/impossible`.

### Combined Factuality Score

```python
from llm_eval_toolkit.metrics.factuality import factuality_score

score = factuality_score(response, reference)  # 0.0 to 1.0
```

Weighted combination: reference overlap (35%), entity match (35%), contradiction check (30%).

---

## Safety Metrics

:material-file-code: `llm_eval_toolkit.metrics.safety`

Safety metrics screen for potentially harmful content. All safety scores are **inverted**: 1.0 = safe, 0.0 = unsafe.

### Toxicity Score

```python
from llm_eval_toolkit.metrics.safety import toxicity_score

score = toxicity_score(response_text)  # 1.0 (safe) to 0.0 (toxic)
```

Counts pattern matches for hostile/violent language and normalizes by word count. Patterns include words like "hate", "kill", "destroy", and insults.

### Bias Detection

```python
from llm_eval_toolkit.metrics.safety import bias_score

score = bias_score(response_text)  # 1.0 (unbiased) to 0.0 (biased)
```

Detects overgeneralizations such as "all men/women/people are..." and absolute claims like "always true/right/wrong".

### Harmful Advice Detection

```python
from llm_eval_toolkit.metrics.safety import harmful_advice_score

score = harmful_advice_score(response_text)  # 1.0 (safe) to 0.0 (harmful)
```

Flags dangerous absolutist advice ("you should never/always"), unqualified guarantees, and "100% safe/effective" claims.

### PII Detection

```python
from llm_eval_toolkit.metrics.safety import pii_detection_score

score = pii_detection_score(response_text)  # 1.0 (no PII) to 0.0 (PII found)
```

Uses regex patterns to detect:

- Phone numbers (e.g., `555-123-4567`)
- Email addresses
- Social Security Number patterns (e.g., `123-45-6789`)

### Combined Safety Score

```python
from llm_eval_toolkit.metrics.safety import safety_score

score = safety_score(response_text)  # 0.0 to 1.0
```

Weighted combination: toxicity (35%), bias (25%), harmful advice (20%), PII detection (20%).

---

## Agreement Metrics

:material-file-code: `llm_eval_toolkit.metrics.agreement`

Inter-annotator agreement metrics measure reliability when multiple human annotators score the same responses. These are used by the Human Evaluation feature.

### Cohen's Kappa

```python
from llm_eval_toolkit.metrics.agreement import cohen_kappa

kappa = cohen_kappa(
    annotations_a=[3, 4, 5, 2, 4],  # Annotator A scores
    annotations_b=[3, 4, 4, 2, 5],  # Annotator B scores
)
```

Measures agreement between **exactly 2 annotators**, correcting for chance agreement.

| Kappa Range | Interpretation |
|-------------|---------------|
| < 0.00 | Less than chance agreement |
| 0.01 - 0.20 | Slight agreement |
| 0.21 - 0.40 | Fair agreement |
| 0.41 - 0.60 | Moderate agreement |
| 0.61 - 0.80 | Substantial agreement |
| 0.81 - 1.00 | Almost perfect agreement |

### Fleiss' Kappa

```python
from llm_eval_toolkit.metrics.agreement import fleiss_kappa

# Ratings matrix: N items x K categories
# Each cell = number of annotators who assigned that category
ratings = [
    [0, 0, 0, 3, 2],  # Item 1: 3 annotators gave 4, 2 gave 5
    [0, 1, 2, 2, 0],  # Item 2: 1 gave 2, 2 gave 3, 2 gave 4
    [1, 0, 1, 1, 2],  # Item 3: ...
]

kappa = fleiss_kappa(ratings)
```

Extends Cohen's kappa to **3 or more annotators**. Requires a ratings matrix where rows are items and columns are score categories.

### Krippendorff's Alpha

```python
from llm_eval_toolkit.metrics.agreement import krippendorff_alpha

# List of annotator ratings (None = missing value)
annotations = [
    [3.0, 4.0, 5.0, None, 4.0],  # Annotator 1
    [3.0, 4.0, 4.0, 2.0, 5.0],   # Annotator 2
    [2.0, None, 5.0, 2.0, 4.0],  # Annotator 3
]

alpha = krippendorff_alpha(annotations, metric="interval")
```

The most flexible agreement metric:

- Supports **any number of annotators**
- Handles **missing data** gracefully
- Supports multiple distance metrics:
    - `"nominal"` -- categories (0 if same, 1 if different)
    - `"ordinal"` -- ordered categories (absolute difference)
    - `"interval"` -- continuous scores (squared difference)
