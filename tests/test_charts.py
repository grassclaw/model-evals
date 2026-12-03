"""Unit tests for obsidian-grid SVG chart rendering and XML validity."""

from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from evals.charts import render_abstention_scorecard_svg, render_calibration_svg


class TestCharts(unittest.TestCase):
    def test_renders_valid_svg_with_live_and_pending_jev(self) -> None:
        base = json.loads(
            Path("studies/jev-system1/results/baseline_summary.json").read_text(encoding="utf-8")
        )
        live = json.loads(
            Path("studies/jev-system1/results/jev_summary.json").read_text(encoding="utf-8")
        )

        svg_cal_live = render_calibration_svg(base, live)
        svg_abs_live = render_abstention_scorecard_svg(base, live)
        ET.fromstring(svg_cal_live.encode("utf-8"))
        ET.fromstring(svg_abs_live.encode("utf-8"))
        self.assertIn("jev-1.14.0 (verified)", svg_cal_live)
        self.assertIn("BOTH MODELS VERIFIED", svg_abs_live)

        # Also exercise the pending / not_run rendering path
        pending = {"status": "not_run", "model": "jev-1.14.0"}
        svg_cal_pending = render_calibration_svg(base, pending)
        svg_abs_pending = render_abstention_scorecard_svg(base, pending)
        ET.fromstring(svg_cal_pending.encode("utf-8"))
        ET.fromstring(svg_abs_pending.encode("utf-8"))
        self.assertIn("NOT RUN", svg_cal_pending)
        self.assertIn("not run", svg_abs_pending)


if __name__ == "__main__":
    unittest.main()
