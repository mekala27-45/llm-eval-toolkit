"""Inter-annotator agreement metrics: Cohen's kappa, Fleiss' kappa, Krippendorff's alpha."""

from __future__ import annotations

import numpy as np


def cohen_kappa(annotations_a: list[int], annotations_b: list[int]) -> float:
    """Compute Cohen's kappa between two annotators.

    Args:
        annotations_a: Scores from annotator A.
        annotations_b: Scores from annotator B.

    Returns:
        Kappa coefficient (-1 to 1). 1 = perfect agreement, 0 = chance.
    """
    if len(annotations_a) != len(annotations_b) or not annotations_a:
        return 0.0

    n = len(annotations_a)
    categories = sorted(set(annotations_a) | set(annotations_b))
    k = len(categories)
    cat_index = {c: i for i, c in enumerate(categories)}

    # Build confusion matrix
    matrix = np.zeros((k, k))
    for a, b in zip(annotations_a, annotations_b):
        matrix[cat_index[a]][cat_index[b]] += 1

    # Observed agreement
    po = np.trace(matrix) / n

    # Expected agreement
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    pe = np.sum(row_sums * col_sums) / (n * n)

    if pe == 1.0:
        return 1.0

    return (po - pe) / (1 - pe)


def fleiss_kappa(ratings_matrix: list[list[int]]) -> float:
    """Compute Fleiss' kappa for multiple annotators.

    Args:
        ratings_matrix: N x k matrix where N = items, k = categories.
                       Each cell = number of annotators who assigned that category.

    Returns:
        Kappa coefficient.
    """
    if not ratings_matrix:
        return 0.0

    matrix = np.array(ratings_matrix, dtype=float)
    n_items, n_categories = matrix.shape
    n_raters = matrix[0].sum()

    if n_raters <= 1 or n_items == 0:
        return 0.0

    # Proportion of all assignments to each category
    p_j = matrix.sum(axis=0) / (n_items * n_raters)

    # Extent of agreement per item
    p_i = (np.sum(matrix**2, axis=1) - n_raters) / (n_raters * (n_raters - 1))

    # Mean observed agreement
    p_bar = np.mean(p_i)

    # Mean expected agreement
    p_e = np.sum(p_j**2)

    if p_e == 1.0:
        return 1.0

    return (p_bar - p_e) / (1 - p_e)


def krippendorff_alpha(
    annotations: list[list[float | None]],
    metric: str = "interval",
) -> float:
    """Compute Krippendorff's alpha for reliability.

    Args:
        annotations: List of annotator lists. Each inner list has one value per item.
                    None = missing value.
        metric: Distance metric - "nominal", "ordinal", or "interval".

    Returns:
        Alpha coefficient. 1 = perfect, 0 = chance, negative = worse than chance.
    """
    if not annotations or len(annotations) < 2:
        return 0.0

    n_annotators = len(annotations)
    n_items = len(annotations[0])

    # Collect all valid values per item
    value_sets: list[list[float]] = []
    for i in range(n_items):
        values = []
        for a in range(n_annotators):
            if i < len(annotations[a]) and annotations[a][i] is not None:
                values.append(annotations[a][i])
        if len(values) >= 2:
            value_sets.append(values)

    if not value_sets:
        return 0.0

    # Observed disagreement
    do = 0.0
    total_pairs = 0
    for values in value_sets:
        m = len(values)
        for i in range(m):
            for j in range(i + 1, m):
                do += _distance(values[i], values[j], metric)
                total_pairs += 1

    if total_pairs == 0:
        return 0.0
    do /= total_pairs

    # Expected disagreement
    all_values = [v for vs in value_sets for v in vs]
    n_total = len(all_values)
    de = 0.0
    total_exp_pairs = 0
    for i in range(n_total):
        for j in range(i + 1, n_total):
            de += _distance(all_values[i], all_values[j], metric)
            total_exp_pairs += 1

    if total_exp_pairs == 0 or de == 0:
        return 1.0
    de /= total_exp_pairs

    return 1.0 - do / de


def _distance(a: float, b: float, metric: str) -> float:
    """Compute distance between two values based on metric type."""
    if metric == "nominal":
        return 0.0 if a == b else 1.0
    elif metric == "ordinal":
        return abs(a - b)
    else:  # interval
        return (a - b) ** 2
