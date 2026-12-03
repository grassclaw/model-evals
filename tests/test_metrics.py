"""Unit tests for four-axis evaluation metrics."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from evals.metrics import (
    abstention_metrics,
    aggregate_receipts,
    calibration_metrics,
    classification_metrics,
    latency_and_cost_metrics,
    percentile,
    pr_auc,
    primitive_agreement,
    repeatability_metrics,
    roc_auc,
)


class TestMetrics(unittest.TestCase):
    def test_percentile_linear_interpolation(self) -> None:
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 0.0), 10.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 100.0), 40.0)
        self.assertEqual(percentile([42.0], 95.0), 42.0)

    def test_classification_and_ranking(self) -> None:
        y_true = [1, 1, 0, 0]
        y_prob = [0.9, 0.7, 0.3, 0.1]
        res = classification_metrics(y_true, y_prob)
        self.assertEqual(res["accuracy"], 1.0)
        self.assertEqual(res["f1"], 1.0)
        self.assertEqual(res["pr_auc"], 1.0)
        self.assertEqual(res["roc_auc"], 1.0)
        self.assertEqual(res["confusion"], {"tp": 2, "fp": 0, "tn": 2, "fn": 0})

    def test_roc_auc_with_ties(self) -> None:
        self.assertAlmostEqual(roc_auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertAlmostEqual(pr_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), (1.0 + 2.0 / 3.0) / 2.0)

    def test_repeatability_flip_and_drift(self) -> None:
        probs = {
            "stable_pos": [0.91, 0.89, 0.90],
            "flipper": [0.52, 0.48, 0.51],
            "stable_neg": [0.10, 0.10, 0.10],
        }
        rep = repeatability_metrics(probs, threshold=0.5, abstention_band=(0.3, 0.7))
        self.assertEqual(rep["flipped_items"], 1)
        self.assertAlmostEqual(rep["item_flip_rate"], 1 / 3, places=5)
        self.assertAlmostEqual(rep["max_delta_p"], 0.04, places=5)
        self.assertEqual(rep["boundary_band_items"], 1)
        self.assertEqual(rep["boundary_band_flip_rate"], 1.0)

    def test_latency_and_cost(self) -> None:
        res = latency_and_cost_metrics(
            latencies_ms=[100.0, 200.0, 300.0, 400.0],
            input_tokens=[500, 500, 500, 500],
            output_tokens=[12, 12, 12, 12],
            price_usd_per_1m_input=0.042,
            price_usd_per_1m_output=0.0,
        )
        self.assertEqual(res["calls"], 4)
        self.assertEqual(res["p50_ms"], 250.0)
        self.assertAlmostEqual(res["usd_per_1k_items"], 0.021, places=6)

    def test_calibration_perfect_80_percent_bin(self) -> None:
        # 10 items where stated confidence is 0.80 and exactly 8/10 are right -> 0 calibration gap
        y_true = [1] * 8 + [0] * 2
        y_prob = [0.80] * 10
        cal = calibration_metrics(y_true, y_prob, n_bins=10)
        self.assertAlmostEqual(cal["positive_class"]["ece"], 0.0, places=6)
        self.assertAlmostEqual(cal["top_class"]["ece"], 0.0, places=6)
        self.assertAlmostEqual(cal["brier_score"], 0.16, places=6)

    def test_abstention_band(self) -> None:
        y_true = [1, 1, 0, 0]
        y_prob = [0.95, 0.55, 0.45, 0.05]
        ab = abstention_metrics(y_true, y_prob, low=0.3, high=0.7)
        cfg = ab["configured_band"]
        self.assertEqual(cfg["coverage"], 0.5)
        self.assertEqual(cfg["abstain_count"], 2)
        self.assertEqual(cfg["auto_accuracy"], 1.0)

    def test_fixture_receipts_end_to_end(self) -> None:
        fixture = Path("studies/jev-system1/fixtures/sample_jev_receipts.jsonl")
        rows = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary = aggregate_receipts(
            rows,
            model_id="jev-1.14.0-fixture",
            price_usd_per_1m_input=0.042,
            status="fixture",
        )
        self.assertEqual(summary["axis_1_accuracy"]["n_items"], 4)
        self.assertEqual(summary["axis_2_repeatability"]["flipped_items"], 1)
        self.assertEqual(summary["axis_3_cost_latency"]["calls"], 8)
        self.assertIn("primitive_agreement", summary)
        self.assertGreater(summary["axis_3_cost_latency"]["usd_per_1k_items"], 0.0)
        pa = primitive_agreement([0.9, 0.4], [0.88, 0.55])
        self.assertEqual(pa["decision_disagreement_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
