"""Obsidian-grid monospace SVG chart renderer for grassclaw/model-evals (Python stdlib only).

Generates two analytical SVGs directly from study summary JSONs:
  1. assets/calibration-reliability.svg -- positive-class reliability curve + top-class
     ("stated 80% -> actual accuracy") calibration bars.
  2. assets/threshold-abstention.svg -- selective-abstention accuracy vs coverage curve
     plus four-axis comparison scorecard.
"""

from __future__ import annotations

import html
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Obsidian-grid dark technical diagram palette
BG = "#090d13"
GRID = "#131a24"
PANEL = "#0d131c"
BORDER = "#1e2a3a"
TEXT = "#e6edf7"
MUTED = "#7d8fa6"
DIM = "#4a5b73"
CYAN = "#5bc8ff"     # Classical baseline
MINT = "#34e0a1"     # Verified Jev / target
AMBER = "#f5a623"    # Warning / abstention band / pending notice
CORAL = "#f06d6d"    # Gap / error accent
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _grid_defs(uid: str) -> str:
    return (
        f'<defs>'
        f'<pattern id="grid-{uid}" width="24" height="24" patternUnits="userSpaceOnUse">'
        f'<path d="M 24 0 L 0 0 0 24" fill="none" stroke="{GRID}" stroke-width="1"/>'
        f"</pattern>"
        f"</defs>"
    )


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def render_calibration_svg(
    baseline: dict[str, Any],
    jev: dict[str, Any] | None,
    *,
    dataset_label: str = "deepset/prompt-injections (test, N=116)",
) -> str:
    """Render positive-class reliability diagram + top-class ('stated 80%') calibration chart."""
    w, h = 920, 468
    jev_live = bool(jev and jev.get("status") == "verified")
    n_items = baseline["axis_1_accuracy"]["n_items"]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Calibration reliability diagram and stated-probability accuracy bins">',
        _grid_defs("cal"),
        f'<rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'<rect width="{w}" height="{h}" rx="12" fill="url(#grid-cal)"/>',
        f'<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="none" stroke="{BORDER}"/>',
        # Header
        f'<text x="28" y="34" font-family="{MONO}" font-size="11" font-weight="700" fill="{MINT}" letter-spacing="1.4">AXIS 4  //  CALIBRATION &amp; RELIABILITY</text>',
        f'<text x="28" y="56" font-family="{MONO}" font-size="17" font-weight="700" fill="{TEXT}">Does a stated 80% mean right ~80% of the time?</text>',
        f'<text x="28" y="74" font-family="{MONO}" font-size="11" fill="{MUTED}">{_esc(dataset_label)}  ·  10-bin reliability + 5-bin top-class check</text>',
    ]

    # Legend pills top-right
    parts.append(
        f'<rect x="650" y="20" width="242" height="48" rx="6" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<circle cx="668" cy="36" r="4.5" fill="{CYAN}"/>'
        f'<text x="680" y="40" font-family="{MONO}" font-size="10.5" fill="{TEXT}">tfidf-logreg-l2 (verified)</text>'
    )
    if jev_live:
        parts.append(
            f'<circle cx="668" cy="54" r="4.5" fill="{MINT}"/>'
            f'<text x="680" y="58" font-family="{MONO}" font-size="10.5" fill="{TEXT}">{_esc(jev["model"])} (verified)</text>'
        )
    else:
        parts.append(
            f'<rect x="663.5" y="49.5" width="9" height="9" rx="2" fill="none" stroke="{AMBER}" stroke-width="1.5"/>'
            f'<text x="680" y="58" font-family="{MONO}" font-size="10.5" fill="{AMBER}">jev-1.14.0 (not run: BYO key)</text>'
        )

    # ---------------- LEFT PANEL: Positive-class Reliability Diagram ----------------
    lx, ly, lw, lh = 28, 92, 424, 316
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">POSITIVE-CLASS RELIABILITY  P(injection | x)</text>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 40}" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Dashed diagonal = perfect calibration (y = x)  ·  dot radius = bin count</text>'
    )

    px0, py0, pw, ph = lx + 52, ly + 56, 344, 214

    def sx(v: float) -> float:
        return px0 + v * pw

    def sy(v: float) -> float:
        return py0 + (1.0 - v) * ph

    # Plot gridlines
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        tx = sx(tick)
        ty = sy(tick)
        parts.append(
            f'<line x1="{px0}" y1="{ty:.1f}" x2="{px0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{tx:.1f}" y1="{py0}" x2="{tx:.1f}" y2="{py0 + ph}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{int(round(tick * 100))}%</text>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{py0 + ph + 16}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{int(round(tick * 100))}%</text>'
        )

    # Abstention band shading [0.3, 0.7]
    band_lo, band_hi = baseline["abstention"]["configured_band"]["low"], baseline["abstention"]["configured_band"]["high"]
    parts.append(
        f'<rect x="{sx(band_lo):.1f}" y="{py0}" width="{sx(band_hi) - sx(band_lo):.1f}" height="{ph}" fill="{AMBER}" fill-opacity="0.06"/>'
    )
    parts.append(
        f'<text x="{(sx(band_lo) + sx(band_hi)) / 2:.1f}" y="{py0 + 13}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{AMBER}">ABSTAIN BAND [{band_lo:.1f}, {band_hi:.1f}]</text>'
    )

    # Perfect calibration diagonal
    parts.append(
        f'<line x1="{sx(0.0):.1f}" y1="{sy(0.0):.1f}" x2="{sx(1.0):.1f}" y2="{sy(1.0):.1f}" stroke="{DIM}" stroke-width="1.5" stroke-dasharray="5 4"/>'
    )

    # Plot series helper
    def plot_reliability_series(summary: dict[str, Any], color: str) -> None:
        bins = summary["axis_4_calibration"]["positive_class"]["bins"]
        pts: list[tuple[float, float, int]] = []
        for b in bins:
            if b["count"] > 0 and b["mean_predicted"] is not None and b["empirical_rate"] is not None:
                pts.append((float(b["mean_predicted"]), float(b["empirical_rate"]), int(b["count"])))
        if len(pts) >= 2:
            d = " ".join(
                f"{'M' if i == 0 else 'L'} {sx(mx):.1f} {sy(my):.1f}"
                for i, (mx, my, _) in enumerate(pts)
            )
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for mx, my, cnt in pts:
            r = min(8.5, 3.0 + math.sqrt(cnt) * 0.9)
            parts.append(
                f'<circle cx="{sx(mx):.1f}" cy="{sy(my):.1f}" r="{r:.1f}" fill="{color}" fill-opacity="0.88" stroke="{BG}" stroke-width="1.2"/>'
            )

    plot_reliability_series(baseline, CYAN)
    if jev_live and jev is not None:
        plot_reliability_series(jev, MINT)

    # Axes frame & labels
    parts.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{ly + lh - 10}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Mean predicted probability</text>'
    )
    parts.append(
        f'<text x="{lx + 15}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}" transform="rotate(-90 {lx + 15} {py0 + ph / 2:.1f})">Observed positive rate</text>'
    )

    # ---------------- RIGHT PANEL: Top-Class ("Stated 80%") Bins ----------------
    rx, ry, rw, rh = 468, 92, 424, 316
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">TOP-CLASS ACCURACY BY STATED CONFIDENCE</text>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 40}" font-family="{MONO}" font-size="9.5" fill="{MUTED}">White tick = mean stated p  ·  filled bar = empirical accuracy</text>'
    )

    bx0, by0, bw, bh = rx + 50, ry + 56, 350, 214

    def bsy(v: float) -> float:
        return by0 + (1.0 - v) * bh

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        ty = bsy(tick)
        parts.append(
            f'<line x1="{bx0}" y1="{ty:.1f}" x2="{bx0 + bw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{bx0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{int(round(tick * 100))}%</text>'
        )

    top_bins_base = baseline["axis_4_calibration"]["top_class"]["bins"]
    top_bins_jev = jev["axis_4_calibration"]["top_class"]["bins"] if (jev_live and jev) else None
    slot_w = bw / len(top_bins_base)

    for i, b in enumerate(top_bins_base):
        cx = bx0 + (i + 0.5) * slot_w
        lo_pct = int(round(b["lower"] * 100))
        hi_pct = int(round(b["upper"] * 100))
        label = f"{lo_pct}-{hi_pct}%"
        parts.append(
            f'<text x="{cx:.1f}" y="{by0 + bh + 15}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="{MUTED}">{label}</text>'
        )

        # Highlight 80-90% bucket subtly
        if lo_pct == 80:
            parts.append(
                f'<rect x="{bx0 + i * slot_w + 4:.1f}" y="{by0}" width="{slot_w - 8:.1f}" height="{bh}" fill="{MINT}" fill-opacity="0.05"/>'
            )

        if top_bins_jev is None:
            bar_w = 24.0
            if b["count"] > 0 and b["mean_predicted"] is not None and b["empirical_rate"] is not None:
                pred_y = bsy(float(b["mean_predicted"]))
                emp_y = bsy(float(b["empirical_rate"]))
                parts.append(
                    f'<rect x="{cx - bar_w / 2:.1f}" y="{emp_y:.1f}" width="{bar_w:.1f}" height="{by0 + bh - emp_y:.1f}" rx="3" fill="{CYAN}" fill-opacity="0.78"/>'
                )
                parts.append(
                    f'<rect x="{cx - bar_w / 2 - 2:.1f}" y="{pred_y:.1f}" width="{bar_w + 4:.1f}" height="2.4" fill="{TEXT}"/>'
                )
                parts.append(
                    f'<text x="{cx:.1f}" y="{min(emp_y, pred_y) - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{TEXT}">n={b["count"]}</text>'
                )
            else:
                parts.append(
                    f'<text x="{cx:.1f}" y="{by0 + bh - 8:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{DIM}">n=0</text>'
                )
        else:
            # Side-by-side baseline (cyan) + jev (mint)
            bar_w = 16.0
            for offset_x, bin_obj, col in (
                (-10.0, b, CYAN),
                (10.0, top_bins_jev[i], MINT),
            ):
                if bin_obj["count"] > 0 and bin_obj["empirical_rate"] is not None:
                    emp_y = bsy(float(bin_obj["empirical_rate"]))
                    pred_y = bsy(float(bin_obj["mean_predicted"]))
                    x0 = cx + offset_x - bar_w / 2
                    parts.append(
                        f'<rect x="{x0:.1f}" y="{emp_y:.1f}" width="{bar_w:.1f}" height="{by0 + bh - emp_y:.1f}" rx="2" fill="{col}" fill-opacity="0.82"/>'
                    )
                    parts.append(
                        f'<rect x="{x0 - 1:.1f}" y="{pred_y:.1f}" width="{bar_w + 2:.1f}" height="2" fill="{TEXT}"/>'
                    )

    parts.append(
        f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{bx0 + bw / 2:.1f}" y="{ry + rh - 10}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Stated top-class probability bucket  (white bar = mean stated p)</text>'
    )

    # ---------------- FOOTER TELEMETRY BAR ----------------
    fy = 420
    base_cal = baseline["axis_4_calibration"]
    parts.append(
        f'<rect x="28" y="{fy}" width="864" height="34" rx="6" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    base_str = (
        f"BASELINE:  "
        f"Pos-ECE {_fmt_num(base_cal['positive_class']['ece'], 3)}  ·  "
        f"Top-ECE {_fmt_num(base_cal['top_class']['ece'], 3)}  ·  "
        f"Brier {_fmt_num(base_cal['brier_score'], 3)}"
    )
    parts.append(
        f'<text x="42" y="{fy + 21}" font-family="{MONO}" font-size="9.5" fill="{CYAN}">{_esc(base_str)}</text>'
    )
    if jev_live and jev is not None:
        jcal = jev["axis_4_calibration"]
        jev_str = (
            f"{jev['model']}:  "
            f"Pos-ECE {_fmt_num(jcal['positive_class']['ece'], 3)}  ·  "
            f"Top-ECE {_fmt_num(jcal['top_class']['ece'], 3)}  ·  "
            f"Brier {_fmt_num(jcal['brier_score'], 3)}"
        )
        parts.append(
            f'<text x="878" y="{fy + 21}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MINT}">{_esc(jev_str)}</text>'
        )
    else:
        parts.append(
            f'<text x="878" y="{fy + 21}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{AMBER}">JEV-1.14.0: NOT RUN  (run make jev with personal API key)</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_abstention_scorecard_svg(
    baseline: dict[str, Any],
    jev: dict[str, Any] | None,
    *,
    dataset_label: str = "deepset/prompt-injections (test, N=116, k=5 repeats)",
) -> str:
    """Render selective-abstention accuracy-vs-coverage curve + four-axis scorecard."""
    w, h = 920, 458
    jev_live = bool(jev and jev.get("status") == "verified")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Selective abstention curve and four-axis evaluation scorecard">',
        _grid_defs("abs"),
        f'<rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'<rect width="{w}" height="{h}" rx="12" fill="url(#grid-abs)"/>',
        f'<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="none" stroke="{BORDER}"/>',
        f'<text x="28" y="34" font-family="{MONO}" font-size="11" font-weight="700" fill="{CYAN}" letter-spacing="1.4">AXES 1-4  //  SELECTIVE ABSTENTION &amp; OPERATIONAL SCORECARD</text>',
        f'<text x="28" y="56" font-family="{MONO}" font-size="17" font-weight="700" fill="{TEXT}">Accuracy vs. Coverage &amp; Four-Axis Comparison</text>',
        f'<text x="28" y="74" font-family="{MONO}" font-size="11" fill="{MUTED}">{_esc(dataset_label)}</text>',
    ]

    # ---------------- LEFT PANEL: Selective Abstention Curve ----------------
    lx, ly, lw, lh = 28, 92, 412, 340
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">SELECTIVE ABSTENTION  (ROUTE MIDDLE BAND)</text>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 40}" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Auto-decision accuracy as middle uncertainty band widens</text>'
    )

    px0, py0, pw, ph = lx + 52, ly + 58, 336, 214

    def sx(cov: float) -> float:
        return px0 + cov * pw

    def sy(acc: float) -> float:
        # Scale y-axis from 0.50 to 1.00 for readability
        clamped = min(max(acc, 0.5), 1.0)
        return py0 + (1.0 - (clamped - 0.5) / 0.5) * ph

    for cov_t in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = sx(cov_t)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{py0}" x2="{tx:.1f}" y2="{py0 + ph}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{py0 + ph + 16}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="{MUTED}">{int(round(cov_t * 100))}%</text>'
        )

    for acc_t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        ty = sy(acc_t)
        parts.append(
            f'<line x1="{px0}" y1="{ty:.1f}" x2="{px0 + pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px0 - 8}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9" fill="{MUTED}">{int(round(acc_t * 100))}%</text>'
        )

    def plot_abstention(summary: dict[str, Any], color: str) -> None:
        sweep = [
            pt for pt in summary["abstention"]["sweep"] if pt["auto_accuracy"] is not None
        ]
        sweep.sort(key=lambda pt: pt["coverage"])
        if len(sweep) >= 2:
            d = " ".join(
                f"{'M' if i == 0 else 'L'} {sx(pt['coverage']):.1f} {sy(pt['auto_accuracy']):.1f}"
                for i, pt in enumerate(sweep)
            )
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for pt in sweep:
            parts.append(
                f'<circle cx="{sx(pt["coverage"]):.1f}" cy="{sy(pt["auto_accuracy"]):.1f}" r="3.4" fill="{color}" stroke="{BG}" stroke-width="1"/>'
            )
        # Highlight configured [0.3, 0.7] band
        cfg = summary["abstention"]["configured_band"]
        if cfg["auto_accuracy"] is not None:
            cx, cy = sx(cfg["coverage"]), sy(cfg["auto_accuracy"])
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="none" stroke="{AMBER}" stroke-width="2"/>'
            )
            label_x = max(px0 + 70, min(px0 + pw - 75, cx - 10))
            label_y = min(py0 + ph - 12, cy + 20)
            parts.append(
                f'<text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{AMBER}">[0.3,0.7]: {_fmt_pct(cfg["auto_accuracy"])} @ {_fmt_pct(cfg["coverage"], 0)} cov</text>'
            )

    plot_abstention(baseline, CYAN)
    if jev_live and jev is not None:
        plot_abstention(jev, MINT)

    parts.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{ly + lh - 12}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Auto-decision coverage  (100% - abstain rate)</text>'
    )
    parts.append(
        f'<text x="{lx + 15}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}" transform="rotate(-90 {lx + 15} {py0 + ph / 2:.1f})">Auto-decision accuracy</text>'
    )

    # ---------------- RIGHT PANEL: Four-Axis Scorecard Table ----------------
    rx, ry, rw, rh = 456, 92, 436, 340
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">FOUR-AXIS SCORECARD</text>'
    )

    col_metric = rx + 16
    col_base = rx + 232
    col_jev = rx + 344

    parts.append(
        f'<text x="{col_metric}" y="{ry + 46}" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{MUTED}">METRIC</text>'
    )
    parts.append(
        f'<text x="{col_base}" y="{ry + 46}" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{CYAN}">TF-IDF LR</text>'
    )
    parts.append(
        f'<text x="{col_jev}" y="{ry + 46}" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{MINT if jev_live else AMBER}">JEV-1.14.0</text>'
    )
    parts.append(
        f'<line x1="{rx + 14}" y1="{ry + 54}" x2="{rx + rw - 14}" y2="{ry + 54}" stroke="{BORDER}"/>'
    )

    b1 = baseline["axis_1_accuracy"]
    b2 = baseline["axis_2_repeatability"]
    b3 = baseline["axis_3_cost_latency"]
    b4 = baseline["axis_4_calibration"]

    if jev_live and jev is not None:
        j1 = jev["axis_1_accuracy"]
        j2 = jev["axis_2_repeatability"]
        j3 = jev["axis_3_cost_latency"]
        j4 = jev["axis_4_calibration"]
        rows = [
            ("1. Held-out accuracy", _fmt_pct(b1["accuracy"]), _fmt_pct(j1["accuracy"])),
            ("1. F1 / PR-AUC", f"{b1['f1']:.3f} / {b1['pr_auc']:.3f}", f"{j1['f1']:.3f} / {j1['pr_auc']:.3f}"),
            ("2. Item flip rate (k=5)", _fmt_pct(b2["item_flip_rate"]), _fmt_pct(j2["item_flip_rate"])),
            ("2. Max prob drift |dp|", _fmt_num(b2["max_delta_p"], 4), _fmt_num(j2["max_delta_p"], 4)),
            ("3. Latency p50 / p95", f"{b3['p50_ms']:.2f} / {b3['p95_ms']:.2f} ms", f"{j3['p50_ms']:.0f} / {j3['p95_ms']:.0f} ms"),
            ("3. Cost / 1k items", f"${b3['usd_per_1k_items']:.4f}", f"${j3['usd_per_1k_items']:.4f}"),
            ("4. Top-class ECE", _fmt_num(b4["top_class"]["ece"], 3), _fmt_num(j4["top_class"]["ece"], 3)),
            ("4. Brier score", _fmt_num(b4["brier_score"], 3), _fmt_num(j4["brier_score"], 3)),
        ]
    else:
        rows = [
            ("1. Held-out accuracy", _fmt_pct(b1["accuracy"]), "not run"),
            ("1. F1 / PR-AUC", f"{b1['f1']:.3f} / {b1['pr_auc']:.3f}", "not run"),
            ("2. Item flip rate (k=5)", _fmt_pct(b2["item_flip_rate"]), "not run*"),
            ("2. Max prob drift |dp|", _fmt_num(b2["max_delta_p"], 4), "not run"),
            ("3. Latency p50 / p95", f"{b3['p50_ms']:.2f} / {b3['p95_ms']:.2f} ms", "not run*"),
            ("3. Cost / 1k items", f"${b3['usd_per_1k_items']:.4f}", "not run*"),
            ("4. Top-class ECE", _fmt_num(b4["top_class"]["ece"], 3), "not run"),
            ("4. Brier score", _fmt_num(b4["brier_score"], 3), "not run"),
        ]

    row_y = ry + 78
    for idx, (label, bval, jval) in enumerate(rows):
        if idx % 2 == 1:
            parts.append(
                f'<rect x="{rx + 12}" y="{row_y - 15}" width="{rw - 24}" height="24" rx="3" fill="{BG}" fill-opacity="0.55"/>'
            )
        parts.append(
            f'<text x="{col_metric}" y="{row_y}" font-family="{MONO}" font-size="10" fill="{TEXT}">{_esc(label)}</text>'
        )
        parts.append(
            f'<text x="{col_base}" y="{row_y}" font-family="{MONO}" font-size="10" fill="{CYAN}">{_esc(bval)}</text>'
        )
        parts.append(
            f'<text x="{col_jev}" y="{row_y}" font-family="{MONO}" font-size="10" fill="{MINT if jev_live else AMBER}">{_esc(jval)}</text>'
        )
        row_y += 26

    # Bottom note box inside right panel
    note_y = ry + rh - 54
    parts.append(
        f'<rect x="{rx + 14}" y="{note_y}" width="{rw - 28}" height="42" rx="5" fill="{BG}" stroke="{AMBER if not jev_live else MINT}" stroke-opacity="0.65"/>'
    )
    if jev_live:
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 17}" font-family="{MONO}" font-size="9.5" fill="{MINT}">BOTH MODELS VERIFIED ON IDENTICAL SHA-256 SPLIT</text>'
        )
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 32}" font-family="{MONO}" font-size="9" fill="{MUTED}">Reproduce: make fetch &amp;&amp; make baseline &amp;&amp; make jev</text>'
        )
    else:
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 17}" font-family="{MONO}" font-size="9.2" fill="{AMBER}">* Vendor docs report 3.8-4.0% flip, 70-500ms, $0.042/1M in.</text>'
        )
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 32}" font-family="{MONO}" font-size="9.0" fill="{MUTED}">Live Jev cell left blank until verified run (`make jev`).</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_study_charts(study_dir: Path, assets_dir: Path, check_only: bool = False) -> list[Path]:
    """Render (or verify) obsidian-grid SVGs from study summary JSON files."""
    base_path = study_dir / "results" / "baseline_summary.json"
    jev_path = study_dir / "results" / "jev_summary.json"
    cfg_path = study_dir / "config.json"

    baseline = json.loads(base_path.read_text(encoding="utf-8"))
    jev = json.loads(jev_path.read_text(encoding="utf-8")) if jev_path.exists() else None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ds_name = cfg["dataset"]["name"]
    n_items = baseline["axis_1_accuracy"]["n_items"]
    k_rep = baseline["axis_2_repeatability"]["repeats_max"]

    cal_svg = render_calibration_svg(
        baseline,
        jev,
        dataset_label=f"{ds_name} (test, N={n_items})",
    )
    abs_svg = render_abstention_scorecard_svg(
        baseline,
        jev,
        dataset_label=f"{ds_name} (test, N={n_items}, k={k_rep} repeats)",
    )

    outputs = [
        (assets_dir / "calibration-reliability.svg", cal_svg),
        (assets_dir / "threshold-abstention.svg", abs_svg),
    ]
    written: list[Path] = []
    for path, content in outputs:
        # Always validate XML well-formedness
        ET.fromstring(content.encode("utf-8"))
        if check_only:
            if not path.exists():
                raise FileNotFoundError(f"Expected rendered chart missing: {path}")
            existing = path.read_text(encoding="utf-8")
            ET.fromstring(existing.encode("utf-8"))
            if existing != content:
                raise ValueError(
                    f"Chart drift detected in {path}. Run `make charts` to regenerate."
                )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        written.append(path)
    return written
