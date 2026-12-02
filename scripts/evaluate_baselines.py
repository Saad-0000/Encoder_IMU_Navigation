#!/usr/bin/env python3
"""Evaluate Raw Wheel Odometry, Standard EKF, and Slip-Corrected EKF across test runs.

Metrics computed per run and per estimator:
  1. Position RMSE (m)
  2. Final Drift (m)
  3. Heading RMSE (deg)
  4. Lateral Row Deviation RMSE (m) relative to reference corridor polyline
  5. Speed RMSE (m/s) over moving timesteps
  6. Route Completion (%) of reference corridor waypoints reached sequentially

Outputs:
  - `baseline_summary.csv`
  - Per-run trajectory & velocity comparison plots (`traj_<run_id>.png`)
  - Aggregate metric comparison bar chart (`metrics_comparison.png`)
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ekf_slip_node import (
    NeuralSlipPredictor,
    load_synchronized_csv,
    run_ekf_on_series,
)


def load_waypoint_xy(csv_path: Path) -> np.ndarray:
    """Load (M, 2) array of reference corridor waypoints."""
    pts: list[tuple[float, float]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pts.append((float(row["x"]), float(row["y"])))
    if not pts:
        raise ValueError(f"No waypoints found in {csv_path}")
    return np.asarray(pts, dtype=np.float64)


def integrate_raw_odom(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Dead-reckon raw wheel odometry (v_enc, w_enc) from exact initial GT pose."""
    n = len(data["t_sec"])
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    yaw = np.zeros(n, dtype=np.float64)

    x[0] = float(data["gt_x"][0])
    y[0] = float(data["gt_y"][0])
    yaw[0] = float(data["gt_yaw"][0])

    for k in range(1, n):
        dt = float(data["t_sec"][k] - data["t_sec"][k - 1])
        if dt <= 0.0:
            dt = 0.05
        v_prev = float(data["v_enc"][k - 1])
        w_prev = float(data["w_enc"][k - 1])
        x[k] = x[k - 1] + v_prev * math.cos(yaw[k - 1]) * dt
        y[k] = y[k - 1] + v_prev * math.sin(yaw[k - 1]) * dt
        yaw[k] = math.atan2(
            math.sin(yaw[k - 1] + w_prev * dt),
            math.cos(yaw[k - 1] + w_prev * dt),
        )

    return {
        "x": x,
        "y": y,
        "yaw": yaw,
        "v": data["v_enc"].copy(),
    }


def point_to_polyline_distances(xy: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Compute minimum Euclidean distance from each point in xy (N,2) to polyline (M,2)."""
    seg_a = polyline[:-1]  # (M-1, 2)
    seg_b = polyline[1:]   # (M-1, 2)
    ab = seg_b - seg_a
    ab_len_sq = np.maximum(np.sum(ab ** 2, axis=1), 1e-12)  # (M-1,)

    # Broadcast over (N, M-1, 2)
    ap = xy[:, None, :] - seg_a[None, :, :]
    t = np.sum(ap * ab[None, :, :], axis=2) / ab_len_sq[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(xy[:, None, :] - proj, axis=2)
    return np.min(dists, axis=1)


def compute_route_completion_pct(
    xy: np.ndarray,
    waypoints: np.ndarray,
    goal_tol: float = 0.75,
) -> float:
    """Fraction (%) of waypoints reached sequentially within goal_tol along the trajectory."""
    wp_idx = 0
    n_wps = len(waypoints)
    for px, py in xy:
        while wp_idx < n_wps:
            if math.hypot(px - waypoints[wp_idx, 0], py - waypoints[wp_idx, 1]) <= goal_tol:
                wp_idx += 1
            else:
                break
        if wp_idx >= n_wps:
            break
    return 100.0 * (wp_idx / max(1, n_wps))


def compute_metrics(
    est_x: np.ndarray,
    est_y: np.ndarray,
    est_yaw: np.ndarray,
    est_v: np.ndarray,
    data: dict[str, np.ndarray],
    waypoints: np.ndarray,
    goal_tol: float = 0.75,
) -> dict[str, float]:
    """Compute all 6 evaluation metrics against ground truth and reference corridor."""
    pos_err = np.hypot(est_x - data["gt_x"], est_y - data["gt_y"])
    pos_rmse = float(np.sqrt(np.mean(pos_err ** 2)))
    final_drift = float(pos_err[-1])

    yaw_diff = np.arctan2(
        np.sin(est_yaw - data["gt_yaw"]),
        np.cos(est_yaw - data["gt_yaw"]),
    )
    heading_rmse_deg = float(np.degrees(np.sqrt(np.mean(yaw_diff ** 2))))

    xy = np.column_stack([est_x, est_y])
    lat_dev = point_to_polyline_distances(xy, waypoints)
    lat_dev_rmse = float(np.sqrt(np.mean(lat_dev ** 2)))

    moving_mask = data["is_moving"] > 0.5
    if np.any(moving_mask):
        speed_rmse = float(np.sqrt(np.mean((est_v[moving_mask] - data["gt_vx"][moving_mask]) ** 2)))
    else:
        speed_rmse = float(np.sqrt(np.mean((est_v - data["gt_vx"]) ** 2)))

    route_pct = compute_route_completion_pct(xy, waypoints, goal_tol=goal_tol)

    return {
        "pos_rmse_m": pos_rmse,
        "final_drift_m": final_drift,
        "heading_rmse_deg": heading_rmse_deg,
        "lat_dev_rmse_m": lat_dev_rmse,
        "speed_rmse_mps": speed_rmse,
        "route_completion_pct": route_pct,
    }


def plot_run_comparison(
    run_id: str,
    data: dict[str, np.ndarray],
    waypoints: np.ndarray,
    trajectories: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Save a 2-panel comparison plot (XY corridor trajectory + forward speed & position error)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left panel: XY trajectories
    ax = axes[0]
    ax.plot(waypoints[:, 0], waypoints[:, 1], "--", color="gray", lw=1.2, label="Waypoints")
    ax.plot(data["gt_x"], data["gt_y"], "-", color="black", lw=2.2, label="Ground Truth")

    styles = {
        "raw_odom": ("tab:red", "--", "Raw Wheel Odom"),
        "standard_ekf": ("tab:blue", "-.", "Standard EKF"),
        "slip_ekf": ("tab:green", "-", "Slip-Corrected EKF"),
    }
    for key, traj in trajectories.items():
        color, ls, label = styles[key]
        ax.plot(traj["x"], traj["y"], linestyle=ls, color=color, lw=1.8, label=label)

    ax.set_title(f"{run_id}: Orchard Trajectory Comparison")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8.5)

    # Right panel: Position error over time
    ax2 = axes[1]
    t = data["t_sec"]
    for key, traj in trajectories.items():
        color, ls, label = styles[key]
        err = np.hypot(traj["x"] - data["gt_x"], traj["y"] - data["gt_y"])
        ax2.plot(t, err, linestyle=ls, color=color, lw=1.8, label=label)

    ax2.set_title(f"{run_id}: Position Drift Over Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Euclidean Position Error (m)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_aggregate_bars(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Save aggregate bar chart comparing the 3 methods on key metrics."""
    methods = ["raw_odom", "standard_ekf", "slip_ekf"]
    present = [m for m in methods if any(r["method"] == m for r in rows)]
    if not present:
        return

    labels_map = {
        "raw_odom": "Raw Odom",
        "standard_ekf": "Standard EKF",
        "slip_ekf": "Slip-Corrected EKF",
    }
    colors_map = {
        "raw_odom": "tab:red",
        "standard_ekf": "tab:blue",
        "slip_ekf": "tab:green",
    }
    metric_specs = [
        ("pos_rmse_m", "Position RMSE (m)"),
        ("final_drift_m", "Final Drift (m)"),
        ("heading_rmse_deg", "Heading RMSE (deg)"),
        ("speed_rmse_mps", "Speed RMSE (m/s)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (m_key, title) in zip(axes, metric_specs):
        means = [
            float(np.mean([r[m_key] for r in rows if r["method"] == m]))
            for m in present
        ]
        bars = ax.bar(
            [labels_map[m] for m in present],
            means,
            color=[colors_map[m] for m in present],
            alpha=0.85,
        )
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.tick_params(axis="x", rotation=18, labelsize=8.5)
        for b, val in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                val,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Mean Performance Across Evaluated Runs", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def get_csv_split(csv_path: Path) -> str:
    """Read the `split` column from the first data row of a synchronized CSV."""
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        first = next(reader, None)
        return first["split"].strip().lower() if first else ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Raw Odom, Standard EKF, and Slip-Corrected EKF on test runs."
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("~/orchard_data/processed_csv").expanduser(),
        help="Directory containing synchronized 20 Hz run CSVs.",
    )
    parser.add_argument(
        "--waypoints",
        type=Path,
        default=Path("orchard_loop_waypoints.csv"),
        help="Path to reference corridor waypoints CSV.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("~/orchard_data/models/slip_model.pt").expanduser(),
        help="Path to trained slip_model.pt checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/orchard_data/eval").expanduser(),
        help="Directory to write baseline_summary.csv and plots.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate: 'test', 'val', 'train', or 'all' (default: test).",
    )
    parser.add_argument(
        "--goal-tol",
        type=float,
        default=0.75,
        help="Waypoint reach radius (m) for Route Completion %% (default: 0.75).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_dir = args.csv_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    model_path = args.model_path.expanduser()

    waypoints = load_waypoint_xy(args.waypoints)
    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No synchronized CSV files found in {csv_dir}")

    selected_files = [
        p for p in csv_files
        if args.split == "all" or get_csv_split(p) == args.split.lower()
    ]
    if not selected_files:
        raise RuntimeError(f"No CSV files matched split='{args.split}' in {csv_dir}")

    predictor: NeuralSlipPredictor | None = None
    if model_path.exists():
        predictor = NeuralSlipPredictor(model_path)
        print(f"[Model] Loaded slip estimator from {model_path}")
    else:
        print(
            f"[Warn] Model checkpoint not found at {model_path}. "
            "Evaluating Raw Odom and Standard EKF only."
        )

    summary_rows: list[dict[str, Any]] = []

    for csv_path in selected_files:
        run_id = csv_path.stem
        data = load_synchronized_csv(csv_path)

        trajectories: dict[str, dict[str, np.ndarray]] = {}

        # 1. Raw Wheel Odometry
        trajectories["raw_odom"] = integrate_raw_odom(data)

        # 2. Standard EKF (uncorrected)
        std_res = run_ekf_on_series(data, use_slip_correction=False)
        trajectories["standard_ekf"] = {
            "x": std_res["ekf_x"],
            "y": std_res["ekf_y"],
            "yaw": std_res["ekf_yaw"],
            "v": std_res["ekf_v"],
        }

        # 3. Slip-Corrected EKF
        if predictor is not None:
            slip_res = run_ekf_on_series(data, use_slip_correction=True, predictor=predictor)
            trajectories["slip_ekf"] = {
                "x": slip_res["ekf_x"],
                "y": slip_res["ekf_y"],
                "yaw": slip_res["ekf_yaw"],
                "v": slip_res["ekf_v"],
            }

        for method, traj in trajectories.items():
            metrics = compute_metrics(
                est_x=traj["x"],
                est_y=traj["y"],
                est_yaw=traj["yaw"],
                est_v=traj["v"],
                data=data,
                waypoints=waypoints,
                goal_tol=args.goal_tol,
            )
            summary_rows.append({"run_id": run_id, "method": method, **metrics})

        plot_run_comparison(
            run_id=run_id,
            data=data,
            waypoints=waypoints,
            trajectories=trajectories,
            out_path=out_dir / f"traj_{run_id}.png",
        )

    # Save summary CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "baseline_summary.csv"
    fieldnames = [
        "run_id",
        "method",
        "pos_rmse_m",
        "final_drift_m",
        "heading_rmse_deg",
        "lat_dev_rmse_m",
        "speed_rmse_mps",
        "route_completion_pct",
    ]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(
                {
                    k: (f"{v:.4f}" if isinstance(v, float) else v)
                    for k, v in row.items()
                }
            )

    plot_aggregate_bars(summary_rows, out_dir / "metrics_comparison.png")

    # Print formatted summary table
    print("\n=== Baseline Evaluation Summary ===")
    header = (
        f"{'Run ID':30s} | {'Method':13s} | {'PosRMSE':>7s} | {'Drift':>6s} | "
        f"{'YawRMSE':>7s} | {'LatDev':>6s} | {'SpdRMSE':>7s} | {'Route%':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['run_id']:30s} | {r['method']:13s} | "
            f"{r['pos_rmse_m']:7.3f} | {r['final_drift_m']:6.3f} | "
            f"{r['heading_rmse_deg']:7.2f} | {r['lat_dev_rmse_m']:6.3f} | "
            f"{r['speed_rmse_mps']:7.4f} | {r['route_completion_pct']:6.1f}"
        )

    print(f"\n[OK] Saved summary CSV -> {summary_csv}")
    print(f"[OK] Saved plots -> {out_dir}")


if __name__ == "__main__":
    main()
