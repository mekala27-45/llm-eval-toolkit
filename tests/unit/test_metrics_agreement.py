"""Tests for inter-annotator agreement metrics."""

from llm_eval_toolkit.metrics.agreement import cohen_kappa, fleiss_kappa, krippendorff_alpha


class TestCohenKappa:
    def test_perfect_agreement(self):
        a = [1, 2, 3, 4, 5]
        b = [1, 2, 3, 4, 5]
        assert cohen_kappa(a, b) == 1.0

    def test_no_agreement(self):
        a = [1, 1, 1, 1]
        b = [2, 2, 2, 2]
        kappa = cohen_kappa(a, b)
        assert kappa < 0.1

    def test_empty(self):
        assert cohen_kappa([], []) == 0.0

    def test_mismatched_lengths(self):
        assert cohen_kappa([1, 2], [1]) == 0.0


class TestFleissKappa:
    def test_perfect_agreement(self):
        # 3 items, 3 categories, 3 raters all agree
        matrix = [
            [3, 0, 0],  # All 3 raters chose category 0
            [0, 3, 0],  # All 3 raters chose category 1
            [0, 0, 3],  # All 3 raters chose category 2
        ]
        kappa = fleiss_kappa(matrix)
        assert kappa == 1.0

    def test_empty(self):
        assert fleiss_kappa([]) == 0.0


class TestKrippendorffAlpha:
    def test_perfect_agreement(self):
        annotations = [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
        ]
        alpha = krippendorff_alpha(annotations)
        assert alpha == 1.0

    def test_with_missing(self):
        annotations = [
            [1.0, None, 3.0, 4.0],
            [1.0, 2.0, 3.0, None],
        ]
        alpha = krippendorff_alpha(annotations)
        assert alpha > 0.0  # Should still compute with available data

    def test_empty(self):
        assert krippendorff_alpha([]) == 0.0

    def test_single_annotator(self):
        assert krippendorff_alpha([[1, 2, 3]]) == 0.0
