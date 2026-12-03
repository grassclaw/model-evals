"""Public HuggingFace dataset-viewer fetcher and SHA-256 verifier (Python stdlib only)."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "grassclaw-model-evals/0.1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_hf_split(
    *,
    api_base: str,
    dataset: str,
    config: str,
    split: str,
    page_size: int = 100,
) -> list[dict[str, Any]]:
    """Fetch all rows of a HuggingFace dataset split via datasets-server /rows."""
    rows_out: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None
    while total is None or offset < total:
        params = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": page_size,
            }
        )
        url = f"{api_base.rstrip('/')}/rows?{params}"
        payload = _http_get_json(url)
        if total is None:
            total = int(payload["num_rows_total"])
        batch = payload.get("rows", [])
        if not batch:
            break
        for entry in batch:
            idx = int(entry["row_idx"])
            row = entry["row"]
            rows_out.append(
                {
                    "id": f"{split}-{idx:04d}",
                    "text": str(row["text"]),
                    "label": int(row["label"]),
                }
            )
        offset += len(batch)
    rows_out.sort(key=lambda r: r["id"])
    return rows_out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return sha256_file(path)


def fetch_study_dataset(study_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Download train and test splits, verify metadata, and write/check dataset_manifest.json."""
    ds = config["dataset"]
    api_base = ds["hf_api_base"]
    ds_name = ds["name"]
    ds_cfg = ds["config"]
    data_dir = study_dir / "data"
    manifest_path = study_dir / "dataset_manifest.json"

    info_url = f"{api_base.rstrip('/')}/info?{urllib.parse.urlencode({'dataset': ds_name})}"
    info = _http_get_json(info_url)
    ds_info = info["dataset_info"][ds_cfg]
    observed_license = ds_info.get("license", ds.get("license", "unknown"))

    splits_meta: dict[str, Any] = {}
    for split_key in (ds["train_split"], ds["test_split"]):
        rows = fetch_hf_split(
            api_base=api_base,
            dataset=ds_name,
            config=ds_cfg,
            split=split_key,
        )
        out_path = data_dir / f"{split_key}.jsonl"
        digest = write_jsonl(out_path, rows)
        pos = sum(1 for r in rows if r["label"] == int(ds["positive_label"]))
        splits_meta[split_key] = {
            "rows": len(rows),
            "positive": pos,
            "negative": len(rows) - pos,
            "positive_rate": round(pos / len(rows), 6) if rows else 0.0,
            "sha256": digest,
        }

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for split_key, meta in splits_meta.items():
            pinned = existing.get("splits", {}).get(split_key, {}).get("sha256")
            if pinned and pinned != meta["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch on split '{split_key}': "
                    f"expected {pinned}, fetched {meta['sha256']}"
                )

    manifest = {
        "dataset": ds_name,
        "config": ds_cfg,
        "source": ds["source"],
        "license": observed_license,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "splits": splits_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_split(study_dir: Path, split_name: str, verify_manifest: bool = True) -> list[dict[str, Any]]:
    """Load a fetched JSONL split and verify its SHA-256 against dataset_manifest.json."""
    path = study_dir / "data" / f"{split_name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing split file {path}. Run: python3 -m evals.cli fetch-dataset --study {study_dir}"
        )
    if verify_manifest:
        manifest_path = study_dir / "dataset_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = manifest.get("splits", {}).get(split_name, {}).get("sha256")
            actual = sha256_file(path)
            if expected and expected != actual:
                raise ValueError(
                    f"SHA-256 verification failed for {path}: expected {expected}, got {actual}"
                )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
