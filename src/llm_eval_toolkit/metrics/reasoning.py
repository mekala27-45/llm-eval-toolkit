"""Reasoning quality metrics."""

from __future__ import annotations

import re

from llm_eval_toolkit.utils.text import sentence_tokenize, word_tokenize

# Markers that indicate structured reasoning
REASONING_MARKERS = [
    "because",
    "therefore",
    "since",
    "thus",
    "hence",
    "first",
    "second",
    "third",
    "finally",
    "next",
    "then",
    "step 1",
    "step 2",
    "step 3",
    "step 4",
    "step 5",
    "to begin",
    "in conclusion",
    "as a result",
    "this means",
    "which means",
    "it follows",
    "let me",
    "we can",
    "we need to",
    "we know",
    "given that",
    "assuming",
    "if we",
    "consider",
]

STEP_PATTERNS = [
    r"step\s*\d+",
    r"\d+\.\s+\w",
    r"first(?:ly)?[\s,]",
    r"second(?:ly)?[\s,]",
    r"third(?:ly)?[\s,]",
    r"finally[\s,]",
    r"then[\s,]",
    r"next[\s,]",
]


def step_count(text: str) -> int:
    """Count the number of reasoning steps detected in text."""
    text_lower = text.lower()
    count = 0
    for pattern in STEP_PATTERNS:
        count += len(re.findall(pattern, text_lower))
    return count


def has_chain_of_thought(text: str) -> bool:
    """Check if the response demonstrates chain-of-thought reasoning."""
    text_lower = text.lower()
    marker_count = sum(1 for m in REASONING_MARKERS if m in text_lower)
    steps = step_count(text)
    sentences = sentence_tokenize(text)
    return marker_count >= 2 or steps >= 2 or len(sentences) >= 3


def reasoning_marker_density(text: str) -> float:
    """Calculate the density of reasoning markers per sentence."""
    sentences = sentence_tokenize(text)
    if not sentences:
        return 0.0

    text_lower = text.lower()
    marker_count = sum(1 for m in REASONING_MARKERS if m in text_lower)
    return min(1.0, marker_count / max(len(sentences), 1) * 0.5)


def logical_flow_score(text: str) -> float:
    """Score the logical flow of the response based on sentence connectivity."""
    sentences = sentence_tokenize(text)
    if len(sentences) <= 1:
        return 0.3  # Single sentence = minimal reasoning

    connectives = [
        "therefore",
        "thus",
        "hence",
        "so",
        "because",
        "however",
        "but",
        "although",
        "moreover",
        "furthermore",
        "additionally",
        "consequently",
        "as a result",
        "in addition",
        "on the other hand",
        "nevertheless",
    ]

    connected = 0
    for sentence in sentences[1:]:
        lower = sentence.lower()
        if any(lower.startswith(c) or f" {c}" in lower[:50] for c in connectives):
            connected += 1

    return min(1.0, 0.3 + 0.7 * connected / max(len(sentences) - 1, 1))


def reasoning_depth_score(text: str) -> float:
    """Overall reasoning quality score combining multiple signals."""
    scores = []

    # Chain of thought presence
    cot = 0.6 if has_chain_of_thought(text) else 0.1
    scores.append(cot)

    # Marker density
    scores.append(reasoning_marker_density(text))

    # Logical flow
    scores.append(logical_flow_score(text))

    # Step count bonus
    steps = step_count(text)
    step_score = min(1.0, steps * 0.2)
    scores.append(step_score)

    # Response length (longer = more reasoning, up to a point)
    words = word_tokenize(text)
    length_score = min(1.0, len(words) / 100)
    scores.append(length_score)

    return sum(scores) / len(scores)
