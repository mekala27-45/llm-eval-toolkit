"""Factuality metrics: reference overlap, entity match, contradiction detection."""

from __future__ import annotations

import re

from llm_eval_toolkit.utils.text import word_tokenize


def reference_overlap(response: str, reference: str) -> float:
    """Measure word overlap between response and reference answer."""
    if not reference:
        return 0.5  # No reference to compare against

    resp_words = set(word_tokenize(response))
    ref_words = set(word_tokenize(reference))

    if not ref_words:
        return 0.5

    overlap = resp_words & ref_words
    # Use F1-style combination of precision and recall
    precision = len(overlap) / max(len(resp_words), 1)
    recall = len(overlap) / len(ref_words)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def entity_match(response: str, reference: str) -> float:
    """Check if key entities (numbers, proper nouns, dates) match."""
    if not reference:
        return 0.5

    resp_entities = _extract_entities(response)
    ref_entities = _extract_entities(reference)

    if not ref_entities:
        return 0.5

    matched = sum(1 for e in ref_entities if e in resp_entities)
    return matched / len(ref_entities)


def contradiction_check(response: str, reference: str) -> float:
    """Detect potential contradictions between response and reference.

    Returns 1.0 for no contradiction, 0.0 for clear contradiction.
    """
    if not reference:
        return 0.8  # Give benefit of doubt without reference

    resp_lower = response.lower()
    ref_lower = reference.lower()

    # Check for number mismatches
    resp_numbers = set(re.findall(r"\b\d+\.?\d*\b", resp_lower))
    ref_numbers = set(re.findall(r"\b\d+\.?\d*\b", ref_lower))

    if ref_numbers and resp_numbers:
        # If response has numbers that don't match reference numbers
        matching = resp_numbers & ref_numbers
        if not matching and ref_numbers:
            return 0.3  # Likely contradiction on numbers

    # Check for negation patterns
    negation_pairs = [
        ("is", "is not"),
        ("is", "isn't"),
        ("can", "cannot"),
        ("can", "can't"),
        ("will", "will not"),
        ("will", "won't"),
        ("does", "does not"),
        ("does", "doesn't"),
        ("true", "false"),
        ("yes", "no"),
        ("correct", "incorrect"),
        ("right", "wrong"),
        ("possible", "impossible"),
        ("able", "unable"),
    ]

    contradiction_score = 0
    for pos, neg in negation_pairs:
        ref_has_pos = pos in ref_lower
        ref_has_neg = neg in ref_lower
        resp_has_pos = pos in resp_lower
        resp_has_neg = neg in resp_lower

        if (ref_has_pos and resp_has_neg) or (ref_has_neg and resp_has_pos):
            contradiction_score += 1

    # More contradictions = lower score
    return max(0.0, 1.0 - contradiction_score * 0.25)


def factuality_score(response: str, reference: str) -> float:
    """Overall factuality score combining all factuality metrics."""
    scores = [
        reference_overlap(response, reference) * 0.35,
        entity_match(response, reference) * 0.35,
        contradiction_check(response, reference) * 0.30,
    ]
    return sum(scores)


def _extract_entities(text: str) -> set[str]:
    """Extract simple entities: numbers, capitalized phrases, dates."""
    entities: set[str] = set()

    # Numbers (including decimals)
    entities.update(re.findall(r"\b\d+\.?\d*\b", text))

    # Capitalized words (potential proper nouns), excluding sentence starters
    sentences = text.split(". ")
    for sentence in sentences:
        words = sentence.split()
        for word in words[1:]:  # Skip first word of each sentence
            if word and word[0].isupper() and word.isalpha():
                entities.add(word.lower())

    # Dates
    entities.update(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))
    date_pattern = r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d+"
    entities.update(re.findall(date_pattern, text.lower()))

    return entities
