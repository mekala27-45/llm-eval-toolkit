"""Accuracy metrics: exact match, F1, BLEU, ROUGE-L."""

from __future__ import annotations

from collections import Counter

from llm_eval_toolkit.utils.text import extract_number, normalize_text, word_tokenize


def exact_match(predicted: str, reference: str) -> float:
    """Check if normalized predicted matches reference exactly. Returns 0.0 or 1.0."""
    return 1.0 if normalize_text(predicted) == normalize_text(reference) else 0.0


def numeric_match(predicted: str, reference: str) -> float:
    """Check if the predicted number matches the reference number."""
    pred_num = extract_number(predicted)
    ref_num = extract_number(reference)
    if pred_num is None or ref_num is None:
        return 0.0
    if ref_num == 0:
        return 1.0 if pred_num == 0 else 0.0
    return 1.0 if abs(pred_num - ref_num) / abs(ref_num) < 0.01 else 0.0


def token_f1(predicted: str, reference: str) -> float:
    """Compute token-level F1 score between predicted and reference."""
    pred_tokens = word_tokenize(predicted)
    ref_tokens = word_tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)

    common = sum((pred_counts & ref_counts).values())
    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu_score(predicted: str, reference: str, max_n: int = 4) -> float:
    """Compute a simplified BLEU score (unigram to max_n-gram)."""
    pred_tokens = word_tokenize(predicted)
    ref_tokens = word_tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    scores = []
    for n in range(1, max_n + 1):
        pred_ngrams = _get_ngrams(pred_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)
        if not pred_ngrams:
            break

        pred_counts = Counter(pred_ngrams)
        ref_counts = Counter(ref_ngrams)
        clipped = sum((pred_counts & ref_counts).values())
        total = sum(pred_counts.values())
        scores.append(clipped / total if total > 0 else 0.0)

    if not scores:
        return 0.0

    # Geometric mean of n-gram precisions
    product = 1.0
    for s in scores:
        product *= max(s, 1e-10)
    geo_mean = product ** (1.0 / len(scores))

    # Brevity penalty
    bp = min(1.0, len(pred_tokens) / max(len(ref_tokens), 1))
    return bp * geo_mean


def rouge_l(predicted: str, reference: str) -> float:
    """Compute ROUGE-L F1 score based on longest common subsequence."""
    pred_tokens = word_tokenize(predicted)
    ref_tokens = word_tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs_len = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs_len / len(pred_tokens)
    recall = lcs_len / len(ref_tokens)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def accuracy_score(predicted: str, reference: str) -> float:
    """Combined accuracy score using multiple methods."""
    # Try numeric match first (for math questions)
    num_score = numeric_match(predicted, reference)
    if num_score > 0:
        return num_score

    # Try exact match
    if exact_match(predicted, reference) > 0:
        return 1.0

    # Fall back to token F1
    return token_f1(predicted, reference)


def _get_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Extract n-grams from a token list."""
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute the length of the longest common subsequence."""
    m, n = len(a), len(b)
    # Use 1D DP for memory efficiency
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]
