"""Obsidian-grid monospace SVG chart renderer for grassclaw/model-evals (Python stdlib only).

Generates two analytical SVGs directly from verified study summary JSONs (supports 1-4 models):
  1. assets/calibration-reliability.svg -- positive-class reliability curves + top-class
     ("stated 80% -> empirical accuracy") calibration bars.
  2. assets/threshold-abstention.svg -- selective-abstention accuracy vs coverage curves
     plus multi-model four-axis operational scorecard.
"""

from __future__ import annotations

import html
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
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
CYAN = "#5bc8ff"     # Classical supervised baseline (tfidf-logreg-l2)
MINT = "#34e0a1"     # Closed hosted System 1 (jev-1.14.0)
VIOLET = "#b388ff"   # Open-weight Qwen3.5 MLX (kev-4b)
AMBER = "#f5a623"    # Open-weight ModernBERT ONNX CPU (laya-onnx) / pending notice
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


@dataclass(frozen=True)
class ModelSeries:
    key: str
    short_label: str
    legend_label: str
    color: str
    summary: dict[str, Any]
    verified: bool


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _grid_defs(uid: str) -> str:
    return (
        f"<defs>"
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


def _fmt_ms(val: float) -> str:
    if val < 1.0:
        return f"{val:.2f}ms"
    if val < 10.0:
        return f"{val:.1f}ms"
    return f"{val:.0f}ms"


def build_series_list(
    baseline: dict[str, Any],
    jev: dict[str, Any] | None = None,
    kev4b: dict[str, Any] | None = None,
    laya: dict[str, Any] | None = None,
) -> list[ModelSeries]:
    """Assemble ordered model series from available study summary dicts."""
    series: list[ModelSeries] = [
        ModelSeries(
            key="baseline",
            short_label="TF-IDF",
            legend_label="tfidf-logreg-l2 (linear)",
            color=CYAN,
            summary=baseline,
            verified=baseline.get("status") == "verified",
        )
    ]
    if jev is not None:
        ok = jev.get("status") == "verified"
        series.append(
            ModelSeries(
                key="jev",
                short_label="JEV-1.14",
                legend_label="jev-1.14.0 (hosted)" if ok else "jev-1.14.0 (not run)",
                color=MINT if ok else AMBER,
                summary=jev,
                verified=ok,
            )
        )
    if kev4b is not None and kev4b.get("status") == "verified":
        series.append(
            ModelSeries(
                key="kev4b",
                short_label="KEV-4B",
                legend_label="kev-4b@v1.0 (MLX)",
                color=VIOLET,
                summary=kev4b,
                verified=True,
            )
        )
    if laya is not None and laya.get("status") == "verified":
        series.append(
            ModelSeries(
                key="laya",
                short_label="LAYA",
                legend_label="laya-onnx (CPU)",
                color=AMBER,
                summary=laya,
                verified=True,
            )
        )
    return series


def render_calibration_svg(
    baseline: dict[str, Any],
    jev: dict[str, Any] | None = None,
    *,
    kev4b: dict[str, Any] | None = None,
    laya: dict[str, Any] | None = None,
    dataset_label: str = "deepset/prompt-injections (test, N=116)",
) -> str:
    """Render positive-class reliability diagram + top-class ('stated 80%') calibration chart."""
    series = build_series_list(baseline, jev, kev4b, laya)
    verified_series = [s for s in series if s.verified]
    multi_footer = len(verified_series) > 2

    w = 960
    h = 504 if multi_footer else 468

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Calibration reliability diagram and stated-probability accuracy bins">',
        _grid_defs("cal"),
        f'<rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'<rect width="{w}" height="{h}" rx="12" fill="url(#grid-cal)"/>',
        f'<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="none" stroke="{BORDER}"/>',
        f'<text x="28" y="34" font-family="{MONO}" font-size="11" font-weight="700" fill="{MINT}" letter-spacing="1.4">AXIS 4  //  CALIBRATION &amp; RELIABILITY</text>',
        f'<text x="28" y="56" font-family="{MONO}" font-size="17" font-weight="700" fill="{TEXT}">Does a stated 80% mean right ~80% of the time?</text>',
        f'<text x="28" y="74" font-family="{MONO}" font-size="10.5" fill="{MUTED}">{_esc(dataset_label)}  ·  reliability + top-class ECE</text>',
    ]

    # Top-right legend box (1-column for <=2 series, 2x2 grid for 3-4 series)
    if len(series) <= 2:
        parts.append(
            f'<rect x="690" y="20" width="242" height="48" rx="6" fill="{PANEL}" stroke="{BORDER}"/>'
        )
        for idx, s in enumerate(series):
            cy = 36 + idx * 18
            if s.verified:
                parts.append(f'<circle cx="708" cy="{cy}" r="4.5" fill="{s.color}"/>')
            else:
                parts.append(
                    f'<rect x="703.5" y="{cy - 4.5}" width="9" height="9" rx="2" fill="none" stroke="{AMBER}" stroke-width="1.5"/>'
                )
            parts.append(
                f'<text x="720" y="{cy + 4}" font-family="{MONO}" font-size="10" fill="{TEXT if s.verified else AMBER}">{_esc(s.legend_label)}</text>'
            )
    else:
        parts.append(
            f'<rect x="546" y="18" width="386" height="52" rx="6" fill="{PANEL}" stroke="{BORDER}"/>'
        )
        for idx, s in enumerate(series[:4]):
            col = idx % 2
            row = idx // 2
            cx = 562 + col * 194
            cy = 35 + row * 20
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="4.2" fill="{s.color}"/>')
            parts.append(
                f'<text x="{cx + 12}" y="{cy + 3.5}" font-family="{MONO}" font-size="9.8" fill="{TEXT}">{_esc(s.legend_label)}</text>'
            )

    # ---------------- LEFT PANEL: Positive-class Reliability Diagram ----------------
    lx, ly, lw, lh = 28, 92, 444, 316
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">POSITIVE-CLASS RELIABILITY  P(injection | x)</text>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 40}" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Dashed diagonal = perfect calibration (y = x)  ·  dot radius = bin count</text>'
    )

    px0, py0, pw, ph = lx + 52, ly + 56, 364, 214

    def sx(v: float) -> float:
        return px0 + v * pw

    def sy(v: float) -> float:
        return py0 + (1.0 - v) * ph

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

    band_lo = baseline["abstention"]["configured_band"]["low"]
    band_hi = baseline["abstention"]["configured_band"]["high"]
    parts.append(
        f'<rect x="{sx(band_lo):.1f}" y="{py0}" width="{sx(band_hi) - sx(band_lo):.1f}" height="{ph}" fill="{AMBER}" fill-opacity="0.06"/>'
    )
    parts.append(
        f'<text x="{(sx(band_lo) + sx(band_hi)) / 2:.1f}" y="{py0 + 13}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{AMBER}">ABSTAIN BAND [{band_lo:.1f}, {band_hi:.1f}]</text>'
    )
    parts.append(
        f'<line x1="{sx(0.0):.1f}" y1="{sy(0.0):.1f}" x2="{sx(1.0):.1f}" y2="{sy(1.0):.1f}" stroke="{DIM}" stroke-width="1.5" stroke-dasharray="5 4"/>'
    )

    for s in verified_series:
        bins = s.summary["axis_4_calibration"]["positive_class"]["bins"]
        pts: list[tuple[float, float, int]] = []
        for b in bins:
            if b["count"] > 0 and b["mean_predicted"] is not None and b["empirical_rate"] is not None:
                pts.append((float(b["mean_predicted"]), float(b["empirical_rate"]), int(b["count"])))
        if len(pts) >= 2:
            d = " ".join(
                f"{'M' if i == 0 else 'L'} {sx(mx):.1f} {sy(my):.1f}"
                for i, (mx, my, _) in enumerate(pts)
            )
            parts.append(f'<path d="{d}" fill="none" stroke="{s.color}" stroke-width="2.1" stroke-opacity="0.92"/>')
        for mx, my, cnt in pts:
            r = min(7.8, 2.8 + math.sqrt(cnt) * 0.8)
            parts.append(
                f'<circle cx="{sx(mx):.1f}" cy="{sy(my):.1f}" r="{r:.1f}" fill="{s.color}" fill-opacity="0.88" stroke="{BG}" stroke-width="1.1"/>'
            )

    parts.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{ly + lh - 10}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Mean predicted probability</text>'
    )
    parts.append(
        f'<text x="{lx + 15}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}" transform="rotate(-90 {lx + 15} {py0 + ph / 2:.1f})">Observed positive rate</text>'
    )

    # ---------------- RIGHT PANEL: Top-Class ("Stated 80%") Bars ----------------
    rx, ry, rw, rh = 488, 92, 444, 316
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">TOP-CLASS ACCURACY BY STATED CONFIDENCE</text>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 40}" font-family="{MONO}" font-size="9.5" fill="{MUTED}">White tick = mean stated p  ·  filled bar = empirical accuracy</text>'
    )

    bx0, by0, bw, bh = rx + 50, ry + 56, 370, 214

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

    n_buckets = 5
    slot_w = bw / n_buckets
    k_models = len(verified_series)
    gap = 2.0
    bar_w = min(22.0, (slot_w - 14.0 - gap * (k_models - 1)) / max(1, k_models))
    group_w = k_models * bar_w + (k_models - 1) * gap

    for b_idx in range(n_buckets):
        b_meta = baseline["axis_4_calibration"]["top_class"]["bins"][b_idx]
        cx = bx0 + (b_idx + 0.5) * slot_w
        lo_pct = int(round(b_meta["lower"] * 100))
        hi_pct = int(round(b_meta["upper"] * 100))
        parts.append(
            f'<text x="{cx:.1f}" y="{by0 + bh + 15}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="{MUTED}">{lo_pct}-{hi_pct}%</text>'
        )
        if lo_pct == 80:
            parts.append(
                f'<rect x="{bx0 + b_idx * slot_w + 3:.1f}" y="{by0}" width="{slot_w - 6:.1f}" height="{bh}" fill="{MINT}" fill-opacity="0.06"/>'
            )

        start_x = cx - group_w / 2.0
        for m_idx, s in enumerate(verified_series):
            bin_obj = s.summary["axis_4_calibration"]["top_class"]["bins"][b_idx]
            x0 = start_x + m_idx * (bar_w + gap)
            if bin_obj["count"] > 0 and bin_obj["empirical_rate"] is not None:
                emp_y = bsy(float(bin_obj["empirical_rate"]))
                pred_y = bsy(float(bin_obj["mean_predicted"]))
                parts.append(
                    f'<rect x="{x0:.1f}" y="{emp_y:.1f}" width="{bar_w:.1f}" height="{max(1.0, by0 + bh - emp_y):.1f}" rx="2" fill="{s.color}" fill-opacity="0.85"/>'
                )
                parts.append(
                    f'<rect x="{x0 - 0.8:.1f}" y="{pred_y:.1f}" width="{bar_w + 1.6:.1f}" height="2.2" fill="{TEXT}"/>'
                )

    parts.append(
        f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{bx0 + bw / 2:.1f}" y="{ry + rh - 10}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Stated top-class probability bucket  (80-90% highlighted)</text>'
    )

    # ---------------- FOOTER TELEMETRY BAR ----------------
    fy = 420
    fh = 68 if multi_footer else 34
    parts.append(
        f'<rect x="28" y="{fy}" width="904" height="{fh}" rx="6" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    if not multi_footer:
        bcal = baseline["axis_4_calibration"]
        base_str = (
            f"BASELINE:  Pos-ECE {_fmt_num(bcal['positive_class']['ece'], 3)}  ·  "
            f"Top-ECE {_fmt_num(bcal['top_class']['ece'], 3)}  ·  Brier {_fmt_num(bcal['brier_score'], 3)}"
        )
        parts.append(
            f'<text x="42" y="{fy + 21}" font-family="{MONO}" font-size="9.5" fill="{CYAN}">{_esc(base_str)}</text>'
        )
        if len(verified_series) == 2:
            s2 = verified_series[1]
            c2 = s2.summary["axis_4_calibration"]
            s2_str = (
                f"{s2.short_label}:  Pos-ECE {_fmt_num(c2['positive_class']['ece'], 3)}  ·  "
                f"Top-ECE {_fmt_num(c2['top_class']['ece'], 3)}  ·  Brier {_fmt_num(c2['brier_score'], 3)}"
            )
            parts.append(
                f'<text x="918" y="{fy + 21}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{s2.color}">{_esc(s2_str)}</text>'
            )
        else:
            parts.append(
                f'<text x="918" y="{fy + 21}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{AMBER}">JEV-1.14.0: NOT RUN  (run make jev with personal API key)</text>'
            )
    else:
        for idx, s in enumerate(verified_series[:4]):
            col = idx % 2
            row = idx // 2
            c = s.summary["axis_4_calibration"]
            line = (
                f"{s.short_label:<8}  Pos-ECE {_fmt_num(c['positive_class']['ece'], 3)}  ·  "
                f"Top-ECE {_fmt_num(c['top_class']['ece'], 3)}  ·  Brier {_fmt_num(c['brier_score'], 3)}"
            )
            tx = 44 if col == 0 else 494
            ty = fy + 24 + row * 28
            parts.append(
                f'<text x="{tx}" y="{ty}" font-family="{MONO}" font-size="9.6" fill="{s.color}">{_esc(line)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_abstention_scorecard_svg(
    baseline: dict[str, Any],
    jev: dict[str, Any] | None = None,
    *,
    kev4b: dict[str, Any] | None = None,
    laya: dict[str, Any] | None = None,
    dataset_label: str = "deepset/prompt-injections (test, N=116, k=5 repeats)",
) -> str:
    """Render selective-abstention accuracy-vs-coverage curves + multi-model four-axis scorecard."""
    series = build_series_list(baseline, jev, kev4b, laya)
    verified_series = [s for s in series if s.verified]
    w, h = 960, 480

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Selective abstention curves and four-axis evaluation scorecard">',
        _grid_defs("abs"),
        f'<rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'<rect width="{w}" height="{h}" rx="12" fill="url(#grid-abs)"/>',
        f'<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="none" stroke="{BORDER}"/>',
        f'<text x="28" y="34" font-family="{MONO}" font-size="11" font-weight="700" fill="{CYAN}" letter-spacing="1.4">AXES 1-4  //  SELECTIVE ABSTENTION &amp; OPERATIONAL SCORECARD</text>',
        f'<text x="28" y="56" font-family="{MONO}" font-size="17" font-weight="700" fill="{TEXT}">Accuracy vs. Coverage &amp; Four-Axis Comparison</text>',
        f'<text x="28" y="74" font-family="{MONO}" font-size="10.5" fill="{MUTED}">{_esc(dataset_label)}</text>',
    ]

    # ---------------- LEFT PANEL: Selective Abstention Curves ----------------
    lx, ly, lw, lh = 28, 92, 396, 362
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">SELECTIVE ABSTENTION  (ROUTE MIDDLE BAND)</text>'
    )
    parts.append(
        f'<text x="{lx + 16}" y="{ly + 40}" font-family="{MONO}" font-size="9.3" fill="{MUTED}">Auto-decision accuracy as abstention band widens · ring = [0.3, 0.7]</text>'
    )

    px0, py0, pw, ph = lx + 50, ly + 58, 322, 236

    def sx(cov: float) -> float:
        return px0 + cov * pw

    def sy(acc: float) -> float:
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

    for s in verified_series:
        sweep = [pt for pt in s.summary["abstention"]["sweep"] if pt["auto_accuracy"] is not None]
        sweep.sort(key=lambda pt: pt["coverage"])
        if len(sweep) >= 2:
            d = " ".join(
                f"{'M' if i == 0 else 'L'} {sx(pt['coverage']):.1f} {sy(pt['auto_accuracy']):.1f}"
                for i, pt in enumerate(sweep)
            )
            parts.append(f'<path d="{d}" fill="none" stroke="{s.color}" stroke-width="2.1"/>')
        for pt in sweep:
            parts.append(
                f'<circle cx="{sx(pt["coverage"]):.1f}" cy="{sy(pt["auto_accuracy"]):.1f}" r="3.0" fill="{s.color}" stroke="{BG}" stroke-width="1"/>'
            )
        cfg = s.summary["abstention"]["configured_band"]
        if cfg["auto_accuracy"] is not None:
            parts.append(
                f'<circle cx="{sx(cfg["coverage"]):.1f}" cy="{sy(cfg["auto_accuracy"]):.1f}" r="6.2" fill="none" stroke="{TEXT}" stroke-width="1.6"/>'
            )

    # Compact [0.3, 0.7] callout box in lower-left empty quadrant of plot
    leg_h = 16 + len(verified_series) * 16
    leg_y = py0 + ph - leg_h - 8
    parts.append(
        f'<rect x="{px0 + 8}" y="{leg_y}" width="194" height="{leg_h}" rx="5" fill="{BG}" fill-opacity="0.92" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{px0 + 16}" y="{leg_y + 13}" font-family="{MONO}" font-size="8.2" font-weight="700" fill="{MUTED}">[0.3, 0.7] AUTO-ACC @ COV</text>'
    )
    for idx, s in enumerate(verified_series):
        cfg = s.summary["abstention"]["configured_band"]
        ty = leg_y + 27 + idx * 15
        parts.append(f'<circle cx="{px0 + 20}" cy="{ty - 3}" r="3.2" fill="{s.color}"/>')
        txt = f"{s.short_label:<8} {_fmt_pct(cfg['auto_accuracy'])} @ {_fmt_pct(cfg['coverage'], 0)}"
        parts.append(
            f'<text x="{px0 + 28}" y="{ty}" font-family="{MONO}" font-size="8.4" fill="{TEXT}">{_esc(txt)}</text>'
        )

    parts.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{ly + lh - 14}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Auto-decision coverage  (100% - abstain rate)</text>'
    )
    parts.append(
        f'<text x="{lx + 14}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}" transform="rotate(-90 {lx + 14} {py0 + ph / 2:.1f})">Auto-decision accuracy</text>'
    )

    # ---------------- RIGHT PANEL: Multi-Model Four-Axis Scorecard ----------------
    rx, ry, rw, rh = 440, 92, 492, 362
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>'
    )
    parts.append(
        f'<text x="{rx + 16}" y="{ry + 24}" font-family="{MONO}" font-size="11" font-weight="700" fill="{TEXT}">FOUR-AXIS SCORECARD  (VERIFIED)</text>'
    )

    cols_to_show = series[:4]
    n_cols = len(cols_to_show)
    col_metric = rx + 16
    first_val_x = rx + 216 if n_cols >= 3 else rx + 256
    val_span = (rx + rw - 16) - first_val_x
    col_step = val_span / max(1, n_cols)
    val_xs = [first_val_x + i * col_step for i in range(n_cols)]

    parts.append(
        f'<text x="{col_metric}" y="{ry + 46}" font-family="{MONO}" font-size="9" font-weight="700" fill="{MUTED}">METRIC</text>'
    )
    for x, s in zip(val_xs, cols_to_show):
        parts.append(
            f'<text x="{x:.1f}" y="{ry + 46}" font-family="{MONO}" font-size="9" font-weight="700" fill="{s.color}">{_esc(s.short_label)}</text>'
        )
    parts.append(
        f'<line x1="{rx + 14}" y1="{ry + 54}" x2="{rx + rw - 14}" y2="{ry + 54}" stroke="{BORDER}"/>'
    )

    def _cell(s: ModelSeries, fn) -> str:
        if not s.verified:
            return "not run"
        return fn(s.summary)

    metric_specs = [
        ("1. Accuracy (@ 0.50)", lambda d: _fmt_pct(d["axis_1_accuracy"]["accuracy"])),
        ("1. F1 score", lambda d: _fmt_num(d["axis_1_accuracy"]["f1"], 3)),
        ("1. PR-AUC (ranking)", lambda d: _fmt_num(d["axis_1_accuracy"]["pr_auc"], 3)),
        ("2. Flip rate (k=5)", lambda d: _fmt_pct(d["axis_2_repeatability"]["item_flip_rate"])),
        ("2. Max drift |dp|", lambda d: _fmt_num(d["axis_2_repeatability"]["max_delta_p"], 4)),
        ("3. Latency p50", lambda d: _fmt_ms(d["axis_3_cost_latency"]["p50_ms"])),
        ("3. Cost / 1k items", lambda d: f"${d['axis_3_cost_latency']['usd_per_1k_items']:.4f}"),
        ("4. Top-class ECE", lambda d: _fmt_num(d["axis_4_calibration"]["top_class"]["ece"], 3)),
        ("4. Brier score", lambda d: _fmt_num(d["axis_4_calibration"]["brier_score"], 3)),
    ]

    row_y = ry + 76
    for idx, (label, getter) in enumerate(metric_specs):
        if idx % 2 == 1:
            parts.append(
                f'<rect x="{rx + 12}" y="{row_y - 14}" width="{rw - 24}" height="22" rx="3" fill="{BG}" fill-opacity="0.55"/>'
            )
        parts.append(
            f'<text x="{col_metric}" y="{row_y}" font-family="{MONO}" font-size="9.5" fill="{TEXT}">{_esc(label)}</text>'
        )
        for x, s in zip(val_xs, cols_to_show):
            parts.append(
                f'<text x="{x:.1f}" y="{row_y}" font-family="{MONO}" font-size="9.5" fill="{s.color}">{_esc(_cell(s, getter))}</text>'
            )
        row_y += 24

    note_y = ry + rh - 54
    all_verified = all(s.verified for s in cols_to_show)
    parts.append(
        f'<rect x="{rx + 14}" y="{note_y}" width="{rw - 28}" height="42" rx="5" fill="{BG}" stroke="{MINT if all_verified else AMBER}" stroke-opacity="0.65"/>'
    )
    if all_verified:
        banner = f"{len(verified_series)} MODELS VERIFIED ON IDENTICAL SHA-256 SPLIT"
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 17}" font-family="{MONO}" font-size="9.3" fill="{MINT}">{_esc(banner)}</text>'
        )
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 32}" font-family="{MONO}" font-size="8.8" fill="{MUTED}">Same prompts, same 116-item held-out split, k=5 repeats each.</text>'
        )
    else:
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 17}" font-family="{MONO}" font-size="9.2" fill="{AMBER}">Pending models left blank until verified run (`make jev`).</text>'
        )
        parts.append(
            f'<text x="{rx + 24}" y="{note_y + 32}" font-family="{MONO}" font-size="8.8" fill="{MUTED}">Reproduce: make fetch &amp;&amp; make baseline &amp;&amp; make jev</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _load_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_study_charts(study_dir: Path, assets_dir: Path, check_only: bool = False) -> list[Path]:
    """Render (or verify) obsidian-grid SVGs from all available study summary JSON files."""
    res_dir = study_dir / "results"
    baseline = json.loads((res_dir / "baseline_summary.json").read_text(encoding="utf-8"))
    jev = _load_optional(res_dir / "jev_summary.json")
    kev4b = _load_optional(res_dir / "kev4b_summary.json")
    laya = _load_optional(res_dir / "laya_summary.json")
    cfg = json.loads((study_dir / "config.json").read_text(encoding="utf-8"))

    ds_name = cfg["dataset"]["name"]
    n_items = baseline["axis_1_accuracy"]["n_items"]
    k_rep = baseline["axis_2_repeatability"]["repeats_max"]

    cal_svg = render_calibration_svg(
        baseline,
        jev,
        kev4b=kev4b,
        laya=laya,
        dataset_label=f"{ds_name} (test, N={n_items})",
    )
    abs_svg = render_abstention_scorecard_svg(
        baseline,
        jev,
        kev4b=kev4b,
        laya=laya,
        dataset_label=f"{ds_name} (test, N={n_items}, k={k_rep} repeats)",
    )

    outputs = [
        (assets_dir / "calibration-reliability.svg", cal_svg),
        (assets_dir / "threshold-abstention.svg", abs_svg),
    ]
    written: list[Path] = []
    for path, content in outputs:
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
