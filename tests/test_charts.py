"""Unit tests for obsidian-grid SVG chart rendering and XML validity."""

from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from evals.charts import render_abstention_scorecard_svg, render_calibration_svg


class TestCharts(unittest.TestCase):
    def test_renders_valid_svg_with_four_verified_models_and_pending_fallback(self) -> None:
        res_dir = Path("studies/jev-system1/results")
        base = json.loads((res_dir / "baseline_summary.json").read_text(encoding="utf-8"))
        jev = json.loads((res_dir / "jev_summary.json").read_text(encoding="utf-8"))
        kev4b = json.loads((res_dir / "kev4b_summary.json").read_text(encoding="utf-8"))
        laya = json.loads((res_dir / "laya_summary.json").read_text(encoding="utf-8"))

        svg_cal_4 = render_calibration_svg(base, jev, kev4b=kev4b, laya=laya)
        svg_abs_4 = render_abstention_scorecard_svg(base, jev, kev4b=kev4b, laya=laya)
        ET.fromstring(svg_cal_4.encode("utf-8"))
        ET.fromstring(svg_abs_4.encode("utf-8"))
        self.assertIn("kev-4b@v1.0 (MLX)", svg_cal_4)
        self.assertIn("laya-onnx (CPU)", svg_cal_4)
        self.assertIn("4 MODELS VERIFIED", svg_abs_4)

        # Also exercise the 2-model pending / not_run rendering path
        pending = {"status": "not_run", "model": "jev-1.14.0"}
        svg_cal_pending = render_calibration_svg(base, pending)
        svg_abs_pending = render_abstention_scorecard_svg(base, pending)
        ET.fromstring(svg_cal_pending.encode("utf-8"))
        ET.fromstring(svg_abs_pending.encode("utf-8"))
        self.assertIn("NOT RUN", svg_cal_pending)
        self.assertIn("not run", svg_abs_pending)


if __name__ == "__main__":
    unittest.main()
