"""Text processing helpers."""

from __future__ import annotations

import re
import string


def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip punctuation and extra whitespace."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def extract_number(text: str) -> float | None:
    """Extract the first number from text (handles negatives and decimals)."""
    match = re.search(r"-?\d+\.?\d*", text)
    if match:
        return float(match.group())
    return None


def word_tokenize(text: str) -> list[str]:
    """Simple word tokenizer that splits on whitespace and punctuation boundaries."""
    return re.findall(r"\b\w+\b", text.lower())


def sentence_tokenize(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sentences if s.strip()]


def count_words(text: str) -> int:
    """Count words in text."""
    return len(word_tokenize(text))
