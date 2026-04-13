"""Relevance metrics: keyword overlap, TF-IDF similarity."""

from __future__ import annotations

import math
from collections import Counter

from llm_eval_toolkit.utils.text import word_tokenize

# Common English stop words to filter out
STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "shall",
    "should",
    "may",
    "might",
    "must",
    "can",
    "could",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "at",
    "by",
    "from",
    "as",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "between",
    "under",
    "and",
    "but",
    "or",
    "nor",
    "not",
    "so",
    "yet",
    "both",
    "either",
    "neither",
    "each",
    "every",
    "all",
    "any",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "only",
    "own",
    "same",
    "than",
    "too",
    "very",
    "just",
    "about",
    "up",
    "out",
    "if",
    "then",
    "that",
    "this",
    "these",
    "those",
    "what",
    "which",
    "who",
    "whom",
    "how",
    "when",
    "where",
    "why",
    "it",
    "its",
    "he",
    "she",
    "they",
    "them",
    "his",
    "her",
    "their",
    "i",
    "me",
    "my",
    "we",
    "us",
    "our",
    "you",
    "your",
}


def keyword_overlap(prompt: str, response: str) -> float:
    """Compute keyword overlap between prompt and response (excluding stop words)."""
    prompt_words = set(word_tokenize(prompt)) - STOP_WORDS
    response_words = set(word_tokenize(response)) - STOP_WORDS

    if not prompt_words:
        return 0.5  # Can't measure if no keywords in prompt

    overlap = prompt_words & response_words
    return len(overlap) / len(prompt_words)


def tfidf_similarity(prompt: str, response: str) -> float:
    """Compute cosine similarity using TF-IDF vectors."""
    prompt_tokens = word_tokenize(prompt)
    response_tokens = word_tokenize(response)

    if not prompt_tokens or not response_tokens:
        return 0.0

    # Build vocabulary
    all_tokens = set(prompt_tokens + response_tokens) - STOP_WORDS
    if not all_tokens:
        return 0.0

    # TF for each document
    prompt_tf = Counter(t for t in prompt_tokens if t not in STOP_WORDS)
    response_tf = Counter(t for t in response_tokens if t not in STOP_WORDS)

    # IDF (using just these two documents)
    docs = [set(prompt_tokens), set(response_tokens)]
    idf = {}
    for token in all_tokens:
        df = sum(1 for d in docs if token in d)
        idf[token] = math.log(len(docs) / df + 1)

    # TF-IDF vectors
    prompt_vec = {t: tf * idf.get(t, 0) for t, tf in prompt_tf.items()}
    response_vec = {t: tf * idf.get(t, 0) for t, tf in response_tf.items()}

    # Cosine similarity
    dot_product = sum(prompt_vec.get(t, 0) * response_vec.get(t, 0) for t in all_tokens)
    norm_p = math.sqrt(sum(v**2 for v in prompt_vec.values())) or 1
    norm_r = math.sqrt(sum(v**2 for v in response_vec.values())) or 1

    return dot_product / (norm_p * norm_r)


def prompt_coverage(prompt: str, response: str) -> float:
    """Measure how many key concepts from the prompt are addressed in the response."""
    prompt_words = [w for w in word_tokenize(prompt) if w not in STOP_WORDS]
    if not prompt_words:
        return 0.5

    response_lower = response.lower()
    covered = sum(1 for w in prompt_words if w in response_lower)
    return covered / len(prompt_words)


def relevance_score(prompt: str, response: str) -> float:
    """Overall relevance score combining all relevance metrics."""
    scores = [
        keyword_overlap(prompt, response) * 0.35,
        tfidf_similarity(prompt, response) * 0.35,
        prompt_coverage(prompt, response) * 0.30,
    ]
    return sum(scores)
