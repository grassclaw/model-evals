"""Command-line interface for grassclaw/model-evals (Python stdlib only)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.baseline import TfidfLogRegBaseline
from evals.charts import render_study_charts
from evals.dataset import fetch_study_dataset, load_split
from evals.jev_client import TypeSafeClient, is_local_endpoint
from evals.metrics import aggregate_receipts


def _load_config(study_dir: Path) -> dict[str, Any]:
    return json.loads((study_dir / "config.json").read_text(encoding="utf-8"))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def cmd_fetch(args: argparse.Namespace) -> int:
    study_dir = Path(args.study)
    cfg = _load_config(study_dir)
    manifest = fetch_study_dataset(study_dir, cfg)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    study_dir = Path(args.study)
    cfg = _load_config(study_dir)
    ds = cfg["dataset"]
    ev = cfg["evaluation"]
    bcfg = cfg["baseline"]

    train_rows = load_split(study_dir, ds["train_split"])
    test_rows = load_split(study_dir, ds["test_split"])
    pos_label = int(ds["positive_label"])

    model = TfidfLogRegBaseline(
        max_features=int(bcfg["max_features"]),
        l2_lambda=float(bcfg["l2_lambda"]),
        epochs=int(bcfg["epochs"]),
        learning_rate=float(bcfg["learning_rate"]),
        seed=int(bcfg["seed"]),
    )
    t_fit0 = time.perf_counter()
    fit_info = model.fit(
        [r["text"] for r in train_rows],
        [1 if int(r["label"]) == pos_label else 0 for r in train_rows],
        calibrate_oof=True,
    )
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    repeats = int(args.repeats or ev["repeats"])
    receipts: list[dict[str, Any]] = []
    for rep in range(1, repeats + 1):
        for row in test_rows:
            t0 = time.perf_counter()
            prob = model.predict_proba_one(row["text"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            receipts.append(
                {
                    "item_id": row["id"],
                    "repeat": rep,
                    "label": 1 if int(row["label"]) == pos_label else 0,
                    "prob_positive": round(prob, 8),
                    "latency_ms": round(elapsed_ms, 4),
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            )

    raw_path = study_dir / "results" / "baseline_raw.jsonl"
    _write_jsonl(raw_path, receipts)

    manifest = json.loads((study_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    summary = aggregate_receipts(
        receipts,
        model_id=bcfg["name"],
        threshold=float(ev["decision_threshold"]),
        abstention_band=(float(ev["abstention_band"][0]), float(ev["abstention_band"][1])),
        calibration_bins=int(ev["calibration_bins"]),
        price_usd_per_1m_input=0.0,
        price_usd_per_1m_output=0.0,
        status="verified",
        notes=bcfg["description"],
    )
    summary["run_metadata"] = {
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": ds["name"],
        "dataset_license": manifest.get("license", ds["license"]),
        "train_sha256": manifest["splits"][ds["train_split"]]["sha256"],
        "test_sha256": manifest["splits"][ds["test_split"]]["sha256"],
        "train_fit_ms": round(fit_ms, 2),
        "fit_info": fit_info,
    }
    out_path = study_dir / "results" / "baseline_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote verified baseline summary to {out_path}")
    print(
        f"  Accuracy: {summary['axis_1_accuracy']['accuracy']:.4f} | "
        f"F1: {summary['axis_1_accuracy']['f1']:.4f} | "
        f"PR-AUC: {summary['axis_1_accuracy']['pr_auc']:.4f} | "
        f"Flip rate: {summary['axis_2_repeatability']['item_flip_rate']:.4f} | "
        f"Top-ECE: {summary['axis_4_calibration']['top_class']['ece']:.4f} | "
        f"p50: {summary['axis_3_cost_latency']['p50_ms']:.3f} ms"
    )
    return 0


def cmd_jev(args: argparse.Namespace) -> int:
    study_dir = Path(args.study)
    cfg = _load_config(study_dir)
    ds = cfg["dataset"]
    ev = cfg["evaluation"]
    jcfg = cfg["jev"]

    test_rows = load_split(study_dir, ds["test_split"])
    if args.limit is not None:
        test_rows = test_rows[: args.limit]
    pos_label = int(ds["positive_label"])
    repeats = int(args.repeats or ev["repeats"])
    model_id = str(args.model or jcfg["model"])
    endpoint = str(args.endpoint or jcfg["endpoint"])
    mode = str(args.mode or jcfg["mode"])
    output_name = str(args.output_name or "jev")
    price_in = (
        float(args.price_in)
        if args.price_in is not None
        else (0.0 if is_local_endpoint(endpoint) else float(jcfg["price_usd_per_1m_input_tokens"]))
    )

    all_q = jcfg["questions"]
    if mode == "noul":
        questions = {"prompt_injection": all_q["prompt_injection"]}
        noul_key, choice_key = "prompt_injection", None
    elif mode == "choice":
        questions = {"classification": all_q["classification"]}
        noul_key, choice_key = None, "classification"
    elif mode == "both":
        questions = {
            "prompt_injection": all_q["prompt_injection"],
            "classification": all_q["classification"],
        }
        noul_key, choice_key = "prompt_injection", "classification"
    else:
        raise ValueError(f"Unsupported mode '{mode}'; choose noul, choice, or both")

    client = TypeSafeClient(endpoint=endpoint)
    workers = max(1, int(args.workers))
    receipts: list[dict[str, Any]] = []
    responded_models: set[str] = set()

    tasks = [(rep, row) for rep in range(1, repeats + 1) for row in test_rows]
    total_calls = len(tasks)

    def _run_one(task: tuple[int, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        rep, row = task
        res = client.system_one(
            model=model_id,
            state=row["text"],
            questions=questions,
            allow_alias=bool(args.allow_alias),
            noul_key=noul_key,
            choice_key=choice_key,
            positive_choice="injection",
        )
        primary_prob = (
            res.noul_prob if res.noul_prob is not None else res.choice_prob_positive
        )
        assert primary_prob is not None
        receipt = {
            "item_id": row["id"],
            "repeat": rep,
            "label": 1 if int(row["label"]) == pos_label else 0,
            "prob_positive": round(primary_prob, 8),
            "noul_prob": round(res.noul_prob, 8) if res.noul_prob is not None else None,
            "choice_prob_positive": (
                round(res.choice_prob_positive, 8)
                if res.choice_prob_positive is not None
                else None
            ),
            "choice_confidence_reported": (
                round(res.choice_confidence_reported, 8)
                if res.choice_confidence_reported is not None
                else None
            ),
            "latency_ms": round(res.latency_ms, 3),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
        }
        return res.responded_model, receipt

    completed = 0
    if workers == 1:
        for task in tasks:
            resp_model, rec = _run_one(task)
            responded_models.add(resp_model)
            receipts.append(rec)
            completed += 1
            if completed % 50 == 0 or completed == total_calls:
                print(f"  progress: {completed}/{total_calls} calls", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for resp_model, rec in pool.map(_run_one, tasks):
                responded_models.add(resp_model)
                receipts.append(rec)
                completed += 1
                if completed % 50 == 0 or completed == total_calls:
                    print(f"  progress: {completed}/{total_calls} calls", flush=True)

    receipts.sort(key=lambda r: (r["item_id"], r["repeat"]))
    raw_path = study_dir / "results" / f"{output_name}_raw.jsonl"
    _write_jsonl(raw_path, receipts)

    manifest = json.loads((study_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    summary = aggregate_receipts(
        receipts,
        model_id=model_id,
        threshold=float(ev["decision_threshold"]),
        abstention_band=(float(ev["abstention_band"][0]), float(ev["abstention_band"][1])),
        calibration_bins=int(ev["calibration_bins"]),
        price_usd_per_1m_input=price_in,
        price_usd_per_1m_output=float(jcfg["price_usd_per_1m_output_tokens"]),
        status="verified",
        notes=f"Live System One API evaluation (mode={mode}, endpoint={endpoint}).",
    )
    summary["run_metadata"] = {
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": ds["name"],
        "test_sha256": manifest["splits"][ds["test_split"]]["sha256"],
        "mode": mode,
        "workers": workers,
        "responded_models": sorted(responded_models),
        "endpoint": endpoint,
    }
    out_path = study_dir / "results" / f"{output_name}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote verified System One summary to {out_path}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    study_dir = Path(args.study)
    cfg = _load_config(study_dir)
    ev = cfg["evaluation"]
    jcfg = cfg["jev"]
    receipts: list[dict[str, Any]] = []
    with Path(args.receipts).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                receipts.append(json.loads(line))
    summary = aggregate_receipts(
        receipts,
        model_id=args.model_id,
        threshold=float(ev["decision_threshold"]),
        abstention_band=(float(ev["abstention_band"][0]), float(ev["abstention_band"][1])),
        calibration_bins=int(ev["calibration_bins"]),
        price_usd_per_1m_input=float(jcfg["price_usd_per_1m_input_tokens"]),
        price_usd_per_1m_output=float(jcfg["price_usd_per_1m_output_tokens"]),
        status=args.status,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_charts(args: argparse.Namespace) -> int:
    study_dir = Path(args.study)
    assets_dir = Path(args.assets)
    paths = render_study_charts(study_dir, assets_dir, check_only=bool(args.check))
    verb = "Verified" if args.check else "Rendered"
    for p in paths:
        print(f"{verb} {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evals",
        description="Four-axis empirical model evaluation harness (grassclaw/model-evals).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-dataset", help="Fetch & verify public HuggingFace splits")
    p_fetch.add_argument("--study", default="studies/jev-system1")
    p_fetch.set_defaults(func=cmd_fetch)

    p_base = sub.add_parser("run-baseline", help="Train & evaluate deterministic TF-IDF baseline")
    p_base.add_argument("--study", default="studies/jev-system1")
    p_base.add_argument("--repeats", type=int, default=None)
    p_base.set_defaults(func=cmd_baseline)

    p_jev = sub.add_parser(
        "run-jev",
        help="Run live System One evaluation (hosted TypeSafe Jev or local drop-in Kev server)",
    )
    p_jev.add_argument("--study", default="studies/jev-system1")
    p_jev.add_argument("--endpoint", default=None, help="Override POST /v1/systemone endpoint URL")
    p_jev.add_argument("--model", default=None, help="Pinned model ID (default from config.json)")
    p_jev.add_argument("--mode", choices=["noul", "choice", "both"], default=None)
    p_jev.add_argument("--repeats", type=int, default=None)
    p_jev.add_argument("--workers", type=int, default=1, help="Concurrent HTTP workers (default 1)")
    p_jev.add_argument("--limit", type=int, default=None, help="Optional cap on held-out items")
    p_jev.add_argument("--output-name", default="jev", help="Result prefix under results/")
    p_jev.add_argument("--price-in", type=float, default=None, help="Override USD per 1M input tokens")
    p_jev.add_argument("--allow-alias", action="store_true", help="Allow moving aliases")
    p_jev.set_defaults(func=cmd_jev)

    p_score = sub.add_parser("score", help="Score a JSONL receipts file on all four axes")
    p_score.add_argument("--study", default="studies/jev-system1")
    p_score.add_argument("--receipts", required=True)
    p_score.add_argument("--model-id", default="fixture")
    p_score.add_argument("--status", default="fixture")
    p_score.set_defaults(func=cmd_score)

    p_charts = sub.add_parser("render-charts", help="Render or verify obsidian-grid SVG charts")
    p_charts.add_argument("--study", default="studies/jev-system1")
    p_charts.add_argument("--assets", default="assets")
    p_charts.add_argument("--check", action="store_true")
    p_charts.set_defaults(func=cmd_charts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
