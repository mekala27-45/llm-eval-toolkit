"""Tests for paired comparison of two evaluation runs.

Written with unittest and plain dictionaries so the suite runs offline with
only the standard library: PYTHONPATH=src python3 -m unittest
tests.unit.test_comparison
"""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import llm_eval_toolkit
from llm_eval_toolkit.comparison import compare_runs, sign_test_p_value
from llm_eval_toolkit.reporters.comparison_reporter import (
    generate_comparison_json_report,
    generate_comparison_markdown_report,
    save_comparison_json_report,
    save_comparison_markdown_report,
)


def result(prompt_id, model, scores):
    return {
        "prompt_id": prompt_id,
        "model_name": model,
        "provider": "mock",
        "response_text": "answer",
        "scores": [
            {"dimension": dim, "score": score, "raw_score": score * 5, "max_score": 5.0}
            for dim, score in scores.items()
        ],
    }


def grounded_vs_schema_only():
    baseline = {
        "models": ["schema-only"],
        "results": [
            result("q1", "schema-only", {"accuracy": 0.6, "factuality": 0.5}),
            result("q2", "schema-only", {"accuracy": 0.8, "factuality": 0.8}),
            result("q3", "schema-only", {"accuracy": 0.9, "factuality": 0.9}),
            result("q4", "schema-only", {"accuracy": 0.4, "factuality": 0.4}),
        ],
    }
    candidate = {
        "models": ["grounded"],
        "results": [
            result("q1", "grounded", {"accuracy": 0.9, "factuality": 0.8}),
            result("q2", "grounded", {"accuracy": 0.7, "factuality": 0.9}),
            result("q3", "grounded", {"accuracy": 0.5, "factuality": 0.7}),
            result("q4", "grounded", {"accuracy": 0.6, "factuality": 0.6}),
        ],
    }
    return baseline, candidate


class TestPairedComparison(unittest.TestCase):
    def test_per_item_deltas_and_outcomes(self):
        baseline, candidate = grounded_vs_schema_only()
        comparison = compare_runs(baseline, candidate)

        self.assertEqual(comparison.baseline_label, "schema-only")
        self.assertEqual(comparison.candidate_label, "grounded")
        self.assertEqual(comparison.paired_count, 4)
        by_id = {item.prompt_id: item for item in comparison.items}
        self.assertAlmostEqual(by_id["q1"].overall_delta, 0.30)
        self.assertAlmostEqual(by_id["q1"].dimension_deltas["accuracy"], 0.30)
        self.assertAlmostEqual(by_id["q2"].overall_delta, 0.0)
        self.assertEqual(
            [by_id[q].outcome for q in ("q1", "q2", "q3", "q4")],
            ["win", "tie", "loss", "win"],
        )

    def test_overall_and_dimension_summaries(self):
        baseline, candidate = grounded_vs_schema_only()
        comparison = compare_runs(baseline, candidate)

        overall = comparison.overall
        self.assertEqual((overall.wins, overall.losses, overall.ties), (2, 1, 1))
        self.assertAlmostEqual(overall.mean_delta, 0.05)
        self.assertAlmostEqual(overall.median_delta, 0.10)
        self.assertAlmostEqual(overall.sign_test_p_value, 1.0)
        low, high = overall.mean_delta_ci95
        self.assertLess(low, overall.mean_delta)
        self.assertGreater(high, overall.mean_delta)

        accuracy = comparison.dimensions["accuracy"]
        self.assertAlmostEqual(accuracy.baseline_mean, 0.675)
        self.assertAlmostEqual(accuracy.candidate_mean, 0.675)
        self.assertAlmostEqual(accuracy.mean_delta, 0.0)

        factuality = comparison.dimensions["factuality"]
        self.assertAlmostEqual(factuality.baseline_mean, 0.65)
        self.assertAlmostEqual(factuality.candidate_mean, 0.75)
        self.assertAlmostEqual(factuality.mean_delta, 0.10)
        self.assertEqual((factuality.wins, factuality.losses, factuality.ties), (3, 1, 0))
        self.assertAlmostEqual(factuality.sign_test_p_value, 0.625)

    def test_large_run_excludes_ties_from_overall_and_dimension_sign_tests(self):
        scores = [0.80] * 640 + [0.60] * 560 + [0.75] * 50
        baseline = [result(str(i), "base", {"accuracy": 0.75}) for i in range(len(scores))]
        candidate = [result(str(i), "cand", {"accuracy": s}) for i, s in enumerate(scores)]
        comparison = compare_runs({"results": baseline}, {"results": candidate})

        for summary in (comparison.overall, comparison.dimensions["accuracy"]):
            self.assertEqual((summary.wins, summary.losses, summary.ties), (640, 560, 50))
            # Two-sided binomial test for 640 wins in 1,200 non-tied prompts.
            self.assertAlmostEqual(summary.sign_test_p_value, 0.02253662756751, places=13)
            self.assertAlmostEqual(summary.mean_delta, -0.0416)

    def test_regressions_worst_first_and_limited(self):
        baseline = {
            "results": [
                result("a", "base", {"accuracy": 0.9}),
                result("b", "base", {"accuracy": 0.9}),
                result("c", "base", {"accuracy": 0.5}),
            ]
        }
        candidate = {
            "results": [
                result("a", "cand", {"accuracy": 0.8}),
                result("b", "cand", {"accuracy": 0.4}),
                result("c", "cand", {"accuracy": 0.6}),
            ]
        }
        comparison = compare_runs(baseline, candidate, regression_limit=1)
        self.assertEqual([item.prompt_id for item in comparison.regressions], ["b"])
        full = compare_runs(baseline, candidate)
        self.assertEqual([item.prompt_id for item in full.regressions], ["b", "a"])

    def test_only_shared_dimensions_enter_overall(self):
        baseline = {"results": [result("q1", "base", {"accuracy": 0.5, "reasoning": 1.0})]}
        candidate = {"results": [result("q1", "cand", {"accuracy": 0.7, "safety": 0.0})]}
        comparison = compare_runs(baseline, candidate)
        item = comparison.items[0]
        self.assertEqual(item.dimension_deltas.keys(), {"accuracy"})
        self.assertAlmostEqual(item.baseline_overall, 0.5)
        self.assertAlmostEqual(item.overall_delta, 0.2)

    def test_unmatched_and_incomparable_reported_not_counted(self):
        baseline = {
            "results": [
                result("shared", "base", {"accuracy": 0.5}),
                result("base-only", "base", {"accuracy": 0.5}),
                result("no-common", "base", {"accuracy": 0.5}),
            ]
        }
        candidate = {
            "results": [
                result("shared", "cand", {"accuracy": 0.6}),
                result("cand-only", "cand", {"accuracy": 0.5}),
                result("no-common", "cand", {"safety": 0.5}),
            ]
        }
        comparison = compare_runs(baseline, candidate)
        self.assertEqual(comparison.paired_count, 1)
        self.assertEqual(comparison.unmatched_baseline_ids, ("base-only",))
        self.assertEqual(comparison.unmatched_candidate_ids, ("cand-only",))
        self.assertEqual(comparison.incomparable_ids, ("no-common",))

    def test_tie_epsilon(self):
        baseline = {"results": [result("q1", "base", {"accuracy": 0.500})]}
        candidate = {"results": [result("q1", "cand", {"accuracy": 0.505})]}
        comparison = compare_runs(baseline, candidate, tie_epsilon=0.01)
        self.assertEqual(comparison.items[0].outcome, "tie")
        self.assertEqual(comparison.regressions, ())

    def test_mean_delta_interval_hand_checked(self):
        # Deltas 0.0 and 0.2: mean 0.1, sample std sqrt(0.02), standard
        # error 0.1, t critical with 1 degree of freedom is 12.706.
        baseline = {
            "results": [
                result("q1", "base", {"accuracy": 0.5}),
                result("q2", "base", {"accuracy": 0.5}),
            ]
        }
        candidate = {
            "results": [
                result("q1", "cand", {"accuracy": 0.5}),
                result("q2", "cand", {"accuracy": 0.7}),
            ]
        }
        low, high = compare_runs(baseline, candidate).overall.mean_delta_ci95
        self.assertAlmostEqual(low, 0.1 - 1.2706)
        self.assertAlmostEqual(high, 0.1 + 1.2706)

    def test_single_pair_interval_is_degenerate(self):
        baseline = {"results": [result("q1", "base", {"accuracy": 0.5})]}
        candidate = {"results": [result("q1", "cand", {"accuracy": 0.8})]}
        overall = compare_runs(baseline, candidate).overall
        self.assertAlmostEqual(overall.mean_delta_ci95[0], 0.3)
        self.assertAlmostEqual(overall.mean_delta_ci95[1], 0.3)
        self.assertEqual(overall.std_delta, 0.0)

    def test_object_inputs_matching_eval_run_shape(self):
        def obj_result(prompt_id, model, score):
            return SimpleNamespace(
                prompt_id=prompt_id,
                model_name=model,
                scores=[SimpleNamespace(dimension="accuracy", score=score)],
            )

        baseline = SimpleNamespace(results=[obj_result("q1", "base", 0.4)])
        candidate = SimpleNamespace(results=[obj_result("q1", "cand", 0.9)])
        comparison = compare_runs(baseline, candidate, baseline_label="before")
        self.assertEqual(comparison.baseline_label, "before")
        self.assertAlmostEqual(comparison.overall.mean_delta, 0.5)

    def test_multi_model_run_requires_selection(self):
        baseline = {
            "results": [
                result("q1", "base-a", {"accuracy": 0.5}),
                result("q1", "base-b", {"accuracy": 0.9}),
            ]
        }
        candidate = {"results": [result("q1", "cand", {"accuracy": 0.7})]}
        with self.assertRaisesRegex(ValueError, "baseline_model"):
            compare_runs(baseline, candidate)
        comparison = compare_runs(baseline, candidate, baseline_model="base-b")
        self.assertAlmostEqual(comparison.overall.mean_delta, -0.2)

    def test_invalid_inputs_raise(self):
        candidate = {"results": [result("q1", "cand", {"accuracy": 0.7})]}
        duplicate = {
            "results": [
                result("q1", "base", {"accuracy": 0.5}),
                result("q1", "base", {"accuracy": 0.6}),
            ]
        }
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare_runs(duplicate, candidate)

        out_of_range = {"results": [result("q1", "base", {"accuracy": 1.5})]}
        with self.assertRaisesRegex(ValueError, "outside"):
            compare_runs(out_of_range, candidate)

        no_overlap = {"results": [result("other", "base", {"accuracy": 0.5})]}
        with self.assertRaisesRegex(ValueError, "no prompt could be paired"):
            compare_runs(no_overlap, candidate)

        baseline, _ = grounded_vs_schema_only()
        with self.assertRaisesRegex(ValueError, "tie_epsilon"):
            compare_runs(baseline, candidate, tie_epsilon=-0.1)


class TestSignTest(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(sign_test_p_value(0, 0), 1.0)
        self.assertAlmostEqual(sign_test_p_value(9, 1), 22 / 1024)
        self.assertAlmostEqual(sign_test_p_value(1, 9), 22 / 1024)
        self.assertAlmostEqual(sign_test_p_value(5, 5), 1.0)
        self.assertAlmostEqual(sign_test_p_value(10, 0), 2 / 1024)

    def test_sign_counts_at_float_overflow_boundary(self):
        self.assertEqual(sign_test_p_value(512, 511), 1.0)
        self.assertEqual(sign_test_p_value(512, 512), 1.0)
        # Only the central outcome lies outside these two symmetric tails.
        expected = 1 - math.comb(2048, 1024) / 2**2048
        self.assertAlmostEqual(sign_test_p_value(1025, 1023), expected, places=15)
        self.assertAlmostEqual(sign_test_p_value(1023, 1025), expected, places=15)

    def test_extreme_tail_stays_nonzero_when_representable(self):
        self.assertEqual(sign_test_p_value(1075, 0), 2.0**-1074)

    def test_negative_counts_raise(self):
        with self.assertRaises(ValueError):
            sign_test_p_value(-1, 2)


class TestComparisonReports(unittest.TestCase):
    def test_json_report_round_trip(self):
        baseline, candidate = grounded_vs_schema_only()
        comparison = compare_runs(baseline, candidate)
        data = json.loads(generate_comparison_json_report(comparison))
        self.assertEqual(data["paired_count"], 4)
        self.assertEqual(data["overall"]["wins"], 2)
        self.assertEqual(data["regressions"][0]["prompt_id"], "q3")
        self.assertEqual(set(data["dimensions"]), {"accuracy", "factuality"})

    def test_markdown_report_sections_and_escaping(self):
        baseline = {"results": [result("q|1", "base", {"accuracy": 0.9})]}
        candidate = {"results": [result("q|1", "cand", {"accuracy": 0.4})]}
        report = generate_comparison_markdown_report(compare_runs(baseline, candidate))
        self.assertIn("# Paired comparison: cand vs base", report)
        self.assertIn("## Dimensions", report)
        self.assertIn("## Worst regressions", report)
        self.assertIn("q\\|1", report)
        self.assertIn("-0.5000", report)

    def test_save_reports_creates_parent_dirs(self):
        baseline, candidate = grounded_vs_schema_only()
        comparison = compare_runs(baseline, candidate)
        with tempfile.TemporaryDirectory() as tmp:
            json_path = save_comparison_json_report(comparison, Path(tmp) / "a" / "cmp.json")
            md_path = save_comparison_markdown_report(comparison, Path(tmp) / "b" / "cmp.md")
            self.assertEqual(json.loads(json_path.read_text())["paired_count"], 4)
            self.assertIn("Paired prompts: 4", md_path.read_text())


class TestPackageInit(unittest.TestCase):
    def test_lazy_exports_listed_without_eager_model_import(self):
        self.assertEqual(llm_eval_toolkit.__version__, "0.1.0")
        self.assertIn("EvalRun", dir(llm_eval_toolkit))
        with self.assertRaises(AttributeError):
            llm_eval_toolkit.no_such_export


if __name__ == "__main__":
    unittest.main()
