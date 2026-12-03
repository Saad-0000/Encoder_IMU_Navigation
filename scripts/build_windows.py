#!/usr/bin/env python3
"""Build causal sliding-window numpy datasets from synchronized 20 Hz CSVs.

Guarantees:
  - Strict run-level split isolation (`train`, `val`, `test`) with zero window
    leakage across runs.
  - Causal windows `[t - W + 1, ..., t]` using onboard proprioceptive features
    only (`v_enc, w_enc, cmd_vx, cmd_wz, imu_ax, imu_ay, imu_wz`).
  - Near-zero-speed masking (`is_moving == 1` at prediction step `t`).
  - Feature standardization fitted exclusively on training-set windows, saved to
    `scaler_stats.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_COLS = [
    "v_enc",
    "w_enc",
    "cmd_vx",
    "cmd_wz",
    "imu_ax",
    "imu_ay",
    "imu_wz",
]
TARGET_COLS = ["e_v", "gt_vy"]
MASK_COL = "is_moving"


def load_run_csv(csv_path: Path) -> tuple[str, str, np.ndarray, np.ndarray, np.ndarray]:
    """Load feature matrix (T, F), target matrix (T, D), and is_moving mask (T,) from a run CSV."""
    feats: list[list[float]] = []
    targets: list[list[float]] = []
    moving: list[int] = []
    run_id = csv_path.stem
    split = ""

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not split:
                run_id = row.get("run_id", run_id)
                split = row["split"].strip().lower()
            feats.append([float(row[col]) for col in FEATURE_COLS])
            targets.append([float(row[col]) for col in TARGET_COLS])
            moving.append(int(float(row[MASK_COL])))

    if not feats:
        raise ValueError(f"CSV file is empty: {csv_path}")

    return (
        run_id,
        split,
        np.asarray(feats, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(moving, dtype=np.int64),
    )


def extract_causal_windows(
    features: np.ndarray,
    targets: np.ndarray,
    is_moving: np.ndarray,
    window_size: int = 20,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal sliding windows of shape (N, W, F) and targets (N, D) where is_moving[end_idx] == 1."""
    n_steps, n_feat = features.shape
    n_targ = targets.shape[1] if targets.ndim == 2 else 1
    if n_steps < window_size:
        return (
            np.empty((0, window_size, n_feat), dtype=np.float32),
            np.empty((0, n_targ), dtype=np.float32),
        )

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for end_idx in range(window_size - 1, n_steps, stride):
        if is_moving[end_idx] != 1:
            continue
        start_idx = end_idx - window_size + 1
        X_list.append(features[start_idx : end_idx + 1])
        y_list.append(targets[end_idx])

    if not X_list:
        return (
            np.empty((0, window_size, n_feat), dtype=np.float32),
            np.empty((0, n_targ), dtype=np.float32),
        )

    return np.stack(X_list, axis=0).astype(np.float32), np.stack(y_list, axis=0).astype(np.float32)


def build_dataset(
    csv_dir: Path,
    out_dir: Path,
    window_size: int = 20,
    stride: int = 1,
) -> dict[str, Any]:
    """Process all synchronized CSVs into normalized train/val/test `.npy` arrays."""
    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{csv_dir}'.")

    split_X: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_y: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_runs: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for csv_path in csv_files:
        run_id, split, feats, targets, moving = load_run_csv(csv_path)
        if split not in split_X:
            print(f"[Skip] Unknown split '{split}' in {csv_path.name}")
            continue

        X_run, y_run = extract_causal_windows(
            feats, targets, moving, window_size=window_size, stride=stride
        )
        split_X[split].append(X_run)
        split_y[split].append(y_run)
        split_runs[split].append(run_id)
        print(f"  [{split:5s}] {run_id:30s} -> {len(y_run):5d} moving windows")

    n_feat = len(FEATURE_COLS)
    n_targ = len(TARGET_COLS)
    arrays_X: dict[str, np.ndarray] = {}
    arrays_y: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        if split_X[split]:
            arrays_X[split] = np.concatenate(split_X[split], axis=0)
            arrays_y[split] = np.concatenate(split_y[split], axis=0)
        else:
            arrays_X[split] = np.empty((0, window_size, n_feat), dtype=np.float32)
            arrays_y[split] = np.empty((0, n_targ), dtype=np.float32)

    if len(arrays_X["train"]) == 0:
        raise RuntimeError("No training windows were generated. Check your train CSVs.")

    # Fit z-score scaler on training set ONLY
    flat_train = arrays_X["train"].reshape(-1, n_feat)
    mean = flat_train.mean(axis=0).astype(np.float64)
    std = np.maximum(flat_train.std(axis=0).astype(np.float64), 1e-6)

    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        if len(arrays_X[split]) > 0:
            norm_X = ((arrays_X[split] - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
        else:
            norm_X = arrays_X[split]
        np.save(out_dir / f"X_{split}.npy", norm_X)
        np.save(out_dir / f"y_{split}.npy", arrays_y[split].astype(np.float32))

    scaler_stats = {
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "window_size": window_size,
        "stride": stride,
        "mean": [round(float(m), 8) for m in mean],
        "std": [round(float(s), 8) for s in std],
        "split_counts": {s: int(len(arrays_y[s])) for s in ("train", "val", "test")},
        "split_runs": split_runs,
    }
    scaler_path = out_dir / "scaler_stats.json"
    with open(scaler_path, "w", encoding="utf-8") as f:
        json.dump(scaler_stats, f, indent=2)

    print(
        f"\n[OK] Saved windowed datasets to {out_dir}\n"
        f"     train={len(arrays_y['train'])}, val={len(arrays_y['val'])}, test={len(arrays_y['test'])}\n"
        f"     scaler stats -> {scaler_path}"
    )
    return scaler_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build run-isolated, normalized sliding-window datasets for slip estimation."
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("~/orchard_data/processed_csv").expanduser(),
        help="Directory containing synchronized 20 Hz run CSVs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/orchard_data/windows").expanduser(),
        help="Output directory for X_*.npy, y_*.npy, and scaler_stats.json.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=20,
        help="Sliding window length W in samples (default: 20 = 1.0 s at 20 Hz).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Step size between consecutive windows (default: 1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(
        csv_dir=args.csv_dir.expanduser(),
        out_dir=args.out_dir.expanduser(),
        window_size=args.window_size,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
