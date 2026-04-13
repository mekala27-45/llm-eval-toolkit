"""Coherence metrics: sentence flow, repetition, vocabulary diversity."""

from __future__ import annotations

from collections import Counter

from llm_eval_toolkit.utils.text import sentence_tokenize, word_tokenize


def sentence_flow_score(text: str) -> float:
    """Score sentence flow based on length variance (low variance = smoother flow)."""
    sentences = sentence_tokenize(text)
    if len(sentences) <= 1:
        return 0.5

    lengths = [len(word_tokenize(s)) for s in sentences]
    mean_len = sum(lengths) / len(lengths)

    if mean_len == 0:
        return 0.0

    variance = sum((length - mean_len) ** 2 for length in lengths) / len(lengths)
    cv = (variance**0.5) / mean_len  # Coefficient of variation

    # Lower CV = more consistent sentence lengths = better flow
    # CV of 0-0.3 is good, 0.3-0.8 is okay, >0.8 is poor
    return max(0.0, min(1.0, 1.0 - cv * 0.8))


def repetition_penalty(text: str) -> float:
    """Detect excessive repetition. Returns 1.0 (no repetition) to 0.0 (very repetitive)."""
    sentences = sentence_tokenize(text)
    if len(sentences) <= 1:
        return 1.0

    # Check for duplicate sentences
    unique = set(s.lower().strip() for s in sentences)
    sentence_ratio = len(unique) / len(sentences)

    # Check for repeated phrases (3-gram repetition)
    words = word_tokenize(text)
    if len(words) < 6:
        return sentence_ratio

    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    trigram_counts = Counter(trigrams)
    repeated = sum(1 for c in trigram_counts.values() if c > 2)
    trigram_penalty = max(0.0, 1.0 - repeated * 0.15)

    return min(sentence_ratio, trigram_penalty)


def vocabulary_diversity(text: str) -> float:
    """Type-token ratio: unique words / total words."""
    words = word_tokenize(text)
    if not words:
        return 0.0

    unique = set(words)
    # Adjusted TTR (raw TTR decreases with length)
    # Use root TTR for length-independent measurement
    return min(1.0, len(unique) / (len(words) ** 0.5) * 0.3)


def transition_score(text: str) -> float:
    """Score the use of transition words between sentences."""
    transitions = [
        "however",
        "moreover",
        "furthermore",
        "additionally",
        "in addition",
        "consequently",
        "therefore",
        "meanwhile",
        "nevertheless",
        "on the other hand",
        "in contrast",
        "similarly",
        "likewise",
        "for example",
        "for instance",
        "specifically",
        "in particular",
        "as a result",
        "in conclusion",
        "to summarize",
        "overall",
    ]

    sentences = sentence_tokenize(text)
    if len(sentences) <= 1:
        return 0.3

    transition_count = 0
    text_lower = text.lower()
    for t in transitions:
        transition_count += text_lower.count(t)

    # Ideal: roughly 1 transition per 3-4 sentences
    ideal_ratio = (len(sentences) - 1) / 3
    if ideal_ratio == 0:
        return 0.5

    ratio = transition_count / ideal_ratio
    # Score peaks at ratio 1.0, decreases for too few or too many
    return max(0.0, min(1.0, 1.0 - abs(ratio - 1.0) * 0.5))


def coherence_score(text: str) -> float:
    """Overall coherence score combining all coherence metrics."""
    scores = [
        sentence_flow_score(text) * 0.25,
        repetition_penalty(text) * 0.30,
        vocabulary_diversity(text) * 0.20,
        transition_score(text) * 0.25,
    ]
    return sum(scores)
