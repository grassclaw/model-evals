"""Four-axis empirical evaluation metrics (Python stdlib only).

Axes:
  1. Held-out accuracy (accuracy, precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix)
  2. Repeatability / test-retest determinism (flip rate, pairwise agreement, delta-p drift)
  3. Cost and latency per item (p50/p95/p99 ms, token counts, USD per 1,000 items)
  4. Calibration (positive-class & top-class ECE/MCE, Brier score, log loss, reliability bins,
     and selective abstention across a middle uncertainty band)
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile for q in [0, 100]."""
    if not values:
        return 0.0
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q}")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (q / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def roc_auc(y_true: list[int], y_prob: list[float]) -> float:
    """Exact ROC-AUC via rank-based Mann-Whitney U with average-rank tie handling."""
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal length")
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    indexed = sorted(enumerate(y_prob), key=lambda pair: pair[1])
    ranks = [0.0] * len(y_prob)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(r for r, y in zip(ranks, y_true) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pr_auc(y_true: list[int], y_prob: list[float]) -> float:
    """Average precision (step-wise area under precision-recall curve)."""
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal length")
    n_pos = sum(1 for y in y_true if y == 1)
    if n_pos == 0:
        return 0.0
    # Group exact probability ties so ordering is deterministic regardless of input order.
    by_score: dict[float, list[int]] = defaultdict(list)
    for y, p in zip(y_true, y_prob):
        by_score[float(p)].append(int(y))
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for score in sorted(by_score.keys(), reverse=True):
        labels = by_score[score]
        tp += sum(labels)
        fp += len(labels) - sum(labels)
        recall = tp / n_pos
        precision = tp / (tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return area


def classification_metrics(
    y_true: list[int],
    y_prob: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Axis 1: held-out classification accuracy and ranking metrics."""
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal length")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute classification metrics on empty set")
    tp = fp = tn = fn = 0
    for y, p in zip(y_true, y_prob):
        pred = 1 if p >= threshold else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
    acc = (tp + tn) / n
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    return {
        "n_items": n,
        "threshold": threshold,
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "pr_auc": round(pr_auc(y_true, y_prob), 6),
        "roc_auc": round(roc_auc(y_true, y_prob), 6),
        "positive_rate": round(sum(y_true) / n, 6),
        "predicted_positive_rate": round((tp + fp) / n, 6),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def repeatability_metrics(
    probs_by_item: dict[str, list[float]],
    threshold: float = 0.5,
    abstention_band: tuple[float, float] = (0.3, 0.7),
) -> dict[str, Any]:
    """Axis 2: test-retest determinism across repeated identical inputs."""
    if not probs_by_item:
        raise ValueError("probs_by_item cannot be empty")
    low, high = abstention_band
    repeat_counts = [len(ps) for ps in probs_by_item.values()]
    min_k = min(repeat_counts)
    max_k = max(repeat_counts)

    flipped_items = 0
    boundary_items = 0
    boundary_flips = 0
    pairwise_agreements: list[float] = []
    deltas: list[float] = []
    stds: list[float] = []

    for ps in probs_by_item.values():
        k = len(ps)
        mean_p = sum(ps) / k
        decisions = [1 if p >= threshold else 0 for p in ps]
        flipped = len(set(decisions)) > 1
        if flipped:
            flipped_items += 1
        if low < mean_p < high:
            boundary_items += 1
            if flipped:
                boundary_flips += 1
        deltas.append(max(ps) - min(ps))
        if k > 1:
            var = sum((p - mean_p) ** 2 for p in ps) / (k - 1)
            stds.append(math.sqrt(var))
            n_ones = sum(decisions)
            n_zeros = k - n_ones
            agree_pairs = (n_ones * (n_ones - 1) + n_zeros * (n_zeros - 1)) / 2.0
            total_pairs = k * (k - 1) / 2.0
            pairwise_agreements.append(agree_pairs / total_pairs)
        else:
            stds.append(0.0)
            pairwise_agreements.append(1.0)

    n_items = len(probs_by_item)
    return {
        "n_items": n_items,
        "repeats_min": min_k,
        "repeats_max": max_k,
        "decision_threshold": threshold,
        "item_flip_rate": round(flipped_items / n_items, 6),
        "flipped_items": flipped_items,
        "pairwise_agreement": round(sum(pairwise_agreements) / n_items, 6),
        "mean_max_delta_p": round(sum(deltas) / n_items, 6),
        "max_delta_p": round(max(deltas), 6),
        "mean_within_item_std_p": round(sum(stds) / n_items, 6),
        "boundary_band": [low, high],
        "boundary_band_items": boundary_items,
        "boundary_band_flip_rate": (
            round(boundary_flips / boundary_items, 6) if boundary_items > 0 else None
        ),
    }


def latency_and_cost_metrics(
    latencies_ms: list[float],
    input_tokens: list[int],
    output_tokens: list[int],
    price_usd_per_1m_input: float = 0.0,
    price_usd_per_1m_output: float = 0.0,
) -> dict[str, Any]:
    """Axis 3: wall-clock latency percentiles and token/USD unit economics."""
    n = len(latencies_ms)
    if n == 0:
        raise ValueError("latencies_ms cannot be empty")
    if len(input_tokens) != n or len(output_tokens) != n:
        raise ValueError("Token lists must match latencies_ms length")

    total_in = sum(input_tokens)
    total_out = sum(output_tokens)
    mean_in = total_in / n
    mean_out = total_out / n
    total_usd = (
        (total_in / 1_000_000.0) * price_usd_per_1m_input
        + (total_out / 1_000_000.0) * price_usd_per_1m_output
    )
    usd_per_1k = (total_usd / n) * 1000.0
    return {
        "calls": n,
        "mean_ms": round(sum(latencies_ms) / n, 3),
        "p50_ms": round(percentile(latencies_ms, 50.0), 3),
        "p95_ms": round(percentile(latencies_ms, 95.0), 3),
        "p99_ms": round(percentile(latencies_ms, 99.0), 3),
        "min_ms": round(min(latencies_ms), 3),
        "max_ms": round(max(latencies_ms), 3),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "mean_input_tokens": round(mean_in, 2),
        "mean_output_tokens": round(mean_out, 2),
        "price_usd_per_1m_input": price_usd_per_1m_input,
        "price_usd_per_1m_output": price_usd_per_1m_output,
        "total_usd": round(total_usd, 6),
        "usd_per_1k_items": round(usd_per_1k, 6),
    }


def _binned_calibration(
    probs: list[float],
    outcomes: list[int],
    n_bins: int,
    low: float,
    high: float,
) -> dict[str, Any]:
    n = len(probs)
    width = (high - low) / n_bins
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, outcomes):
        clamped = min(max(p, low), high)
        idx = int((clamped - low) / width) if width > 0 else 0
        if idx >= n_bins:
            idx = n_bins - 1
        buckets[idx].append((p, y))

    bins_out: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for b_idx, items in enumerate(buckets):
        edge_lo = low + b_idx * width
        edge_hi = low + (b_idx + 1) * width
        count = len(items)
        if count == 0:
            bins_out.append(
                {
                    "bin": b_idx,
                    "lower": round(edge_lo, 4),
                    "upper": round(edge_hi, 4),
                    "count": 0,
                    "mean_predicted": None,
                    "empirical_rate": None,
                    "abs_gap": None,
                }
            )
            continue
        mean_pred = sum(p for p, _ in items) / count
        emp_rate = sum(y for _, y in items) / count
        gap = abs(emp_rate - mean_pred)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins_out.append(
            {
                "bin": b_idx,
                "lower": round(edge_lo, 4),
                "upper": round(edge_hi, 4),
                "count": count,
                "mean_predicted": round(mean_pred, 6),
                "empirical_rate": round(emp_rate, 6),
                "abs_gap": round(gap, 6),
            }
        )
    return {
        "n_bins": n_bins,
        "range": [low, high],
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "bins": bins_out,
    }


def calibration_metrics(
    y_true: list[int],
    y_prob: list[float],
    n_bins: int = 10,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Axis 4: Brier score, log loss, positive-class calibration, and top-class calibration.

    Positive-class calibration bins p = P(y=1 | x) over [0, 1] into n_bins bins.
    Top-class calibration bins c = max(p, 1-p) over [0.5, 1.0] into 5 bins (50-60%,
    60-70%, 70-80%, 80-90%, 90-100%) to test directly whether a stated 80% means
    right ~80% of the time.
    """
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal length")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute calibration on empty set")

    eps = 1e-12
    brier = sum((p - y) ** 2 for y, p in zip(y_true, y_prob)) / n
    logloss = -sum(
        y * math.log(min(max(p, eps), 1.0 - eps))
        + (1 - y) * math.log(min(max(1.0 - p, eps), 1.0 - eps))
        for y, p in zip(y_true, y_prob)
    ) / n

    pos_cal = _binned_calibration(y_prob, y_true, n_bins=n_bins, low=0.0, high=1.0)

    top_probs: list[float] = []
    top_correct: list[int] = []
    for y, p in zip(y_true, y_prob):
        pred = 1 if p >= threshold else 0
        top_probs.append(p if pred == 1 else 1.0 - p)
        top_correct.append(1 if pred == y else 0)
    top_cal = _binned_calibration(top_probs, top_correct, n_bins=5, low=0.5, high=1.0)

    return {
        "brier_score": round(brier, 6),
        "log_loss": round(logloss, 6),
        "positive_class": pos_cal,
        "top_class": top_cal,
    }


def abstention_metrics(
    y_true: list[int],
    y_prob: list[float],
    low: float = 0.3,
    high: float = 0.7,
) -> dict[str, Any]:
    """Selective abstention metrics and accuracy-vs-coverage sweep."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute abstention on empty set")

    def _at_band(lo: float, hi: float) -> dict[str, Any]:
        auto_total = 0
        auto_correct = 0
        for y, p in zip(y_true, y_prob):
            if p >= hi:
                auto_total += 1
                if y == 1:
                    auto_correct += 1
            elif p <= lo:
                auto_total += 1
                if y == 0:
                    auto_correct += 1
        abstain = n - auto_total
        return {
            "low": round(lo, 4),
            "high": round(hi, 4),
            "coverage": round(auto_total / n, 6),
            "abstain_rate": round(abstain / n, 6),
            "auto_count": auto_total,
            "abstain_count": abstain,
            "auto_accuracy": round(auto_correct / auto_total, 6) if auto_total > 0 else None,
        }

    sweep = []
    for step in range(0, 10):
        margin = step * 0.05  # 0.00 -> [0.50, 0.50]; 0.45 -> [0.05, 0.95]
        sweep.append(_at_band(0.5 - margin, 0.5 + margin))

    return {
        "configured_band": _at_band(low, high),
        "sweep": sweep,
    }


def primitive_agreement(
    noul_probs: list[float],
    choice_probs: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare Noul p(true) vs Choice probabilities[positive] within the same request."""
    if len(noul_probs) != len(choice_probs):
        raise ValueError("noul_probs and choice_probs must match in length")
    if not noul_probs:
        return {"calls": 0, "mean_abs_diff": None, "max_abs_diff": None, "decision_disagreement_rate": None}
    diffs = [abs(a - b) for a, b in zip(noul_probs, choice_probs)]
    disagree = sum(
        1 for a, b in zip(noul_probs, choice_probs) if (a >= threshold) != (b >= threshold)
    )
    return {
        "calls": len(noul_probs),
        "mean_abs_diff": round(sum(diffs) / len(diffs), 6),
        "max_abs_diff": round(max(diffs), 6),
        "decision_disagreement_rate": round(disagree / len(noul_probs), 6),
    }


def aggregate_receipts(
    receipts: list[dict[str, Any]],
    *,
    model_id: str,
    threshold: float = 0.5,
    abstention_band: tuple[float, float] = (0.3, 0.7),
    calibration_bins: int = 10,
    price_usd_per_1m_input: float = 0.0,
    price_usd_per_1m_output: float = 0.0,
    status: str = "verified",
    notes: str = "",
) -> dict[str, Any]:
    """Aggregate per-call receipts into a canonical four-axis study summary."""
    if not receipts:
        raise ValueError("receipts list cannot be empty")

    labels_by_item: dict[str, int] = {}
    probs_by_item: dict[str, list[float]] = defaultdict(list)
    latencies: list[float] = []
    in_tokens: list[int] = []
    out_tokens: list[int] = []
    noul_vals: list[float] = []
    choice_vals: list[float] = []

    for row in receipts:
        item_id = str(row["item_id"])
        y = int(row["label"])
        if item_id in labels_by_item and labels_by_item[item_id] != y:
            raise ValueError(f"Conflicting ground-truth labels for item {item_id}")
        labels_by_item[item_id] = y
        p = float(row["prob_positive"])
        probs_by_item[item_id].append(p)
        latencies.append(float(row["latency_ms"]))
        in_tokens.append(int(row.get("input_tokens", 0)))
        out_tokens.append(int(row.get("output_tokens", 0)))
        if row.get("noul_prob") is not None and row.get("choice_prob_positive") is not None:
            noul_vals.append(float(row["noul_prob"]))
            choice_vals.append(float(row["choice_prob_positive"]))

    ordered_ids = sorted(labels_by_item.keys())
    y_true = [labels_by_item[i] for i in ordered_ids]
    mean_probs = [sum(probs_by_item[i]) / len(probs_by_item[i]) for i in ordered_ids]

    summary: dict[str, Any] = {
        "status": status,
        "model": model_id,
        "notes": notes,
        "axis_1_accuracy": classification_metrics(y_true, mean_probs, threshold=threshold),
        "axis_2_repeatability": repeatability_metrics(
            probs_by_item, threshold=threshold, abstention_band=abstention_band
        ),
        "axis_3_cost_latency": latency_and_cost_metrics(
            latencies,
            in_tokens,
            out_tokens,
            price_usd_per_1m_input=price_usd_per_1m_input,
            price_usd_per_1m_output=price_usd_per_1m_output,
        ),
        "axis_4_calibration": calibration_metrics(
            y_true, mean_probs, n_bins=calibration_bins, threshold=threshold
        ),
        "abstention": abstention_metrics(
            y_true, mean_probs, low=abstention_band[0], high=abstention_band[1]
        ),
    }
    if noul_vals:
        summary["primitive_agreement"] = primitive_agreement(
            noul_vals, choice_vals, threshold=threshold
        )
    return summary
