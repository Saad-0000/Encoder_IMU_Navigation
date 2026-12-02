#!/usr/bin/env python3
"""Convert recorded ROS 2 MCAP bags into synchronized 20 Hz CSV datasets.

Supports two MCAP backends automatically:
  1. Native ROS 2 Jazzy (`rosbag2_py` + `rclpy.serialization`)
  2. Pure-Python `rosbags` (`rosbags.highlevel.AnyReader`) for non-ROS environments

For each run:
  - Verifies required topics exist with non-zero message counts.
  - Resamples all signals onto a uniform 20 Hz (dt = 0.05 s) grid.
  - Computes body-frame ground-truth velocities (gt_vx, gt_vy, gt_wz) by
    differentiating GT world pose and rotating by -gt_yaw.
  - Computes slip discrepancy label: e_v = v_enc - gt_vx.
  - Computes near-zero-speed mask: is_moving = 0 if (|v_enc| <= 0.05 and |cmd_vx| <= 0.05) else 1.
  - Exports CSV with exact schema required by `build_windows.py` and `ekf_slip_node.py`.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from check_bag import validate_bag


DEFAULT_MANIFEST = Path("configs/runs_manifest.yaml")

CSV_COLUMNS = [
    "run_id",
    "split",
    "traction_regime",
    "mu",
    "t_sec",
    "dt_sec",
    "cmd_vx",
    "cmd_wz",
    "v_enc",
    "w_enc",
    "imu_ax",
    "imu_ay",
    "imu_az",
    "imu_wx",
    "imu_wy",
    "imu_wz",
    "gt_x",
    "gt_y",
    "gt_yaw",
    "gt_vx",
    "gt_vy",
    "gt_wz",
    "e_v",
    "is_moving",
]

TOPIC_GT = "/model/a200_0000/robot/pose"
TOPIC_IMU = "/a200_0000/sensors/imu_0/data"
TOPIC_ODOM = "/a200_0000/platform/odom"
TOPIC_CMD = "/a200_0000/cmd_vel"
REQUIRED_TOPICS = (TOPIC_GT, TOPIC_IMU, TOPIC_ODOM, TOPIC_CMD)


def yaw_from_quaternion(w: float, x: float, y: float, z: float) -> float:
    """Extract planar yaw (rad) from quaternion (w, x, y, z)."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle array in radians to [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def stamp_to_sec(msg: Any, fallback_ns: int) -> float:
    """Return header timestamp in seconds when valid, otherwise bag receive time."""
    header = getattr(msg, "header", None)
    if header is not None and hasattr(header, "stamp"):
        sec = int(getattr(header.stamp, "sec", 0))
        nsec = int(getattr(header.stamp, "nanosec", 0))
        if sec > 0 or nsec > 0:
            return sec + nsec * 1e-9
    return fallback_ns * 1e-9


def _read_bag_rosbag2(bag_dir: Path, gt_pose_index: int) -> dict[str, list[tuple]]:
    """Read MCAP bag using native ROS 2 rosbag2_py."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    storage_opts = rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap")
    converter_opts = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader.open(storage_opts, converter_opts)

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_classes = {
        name: get_message(mtype)
        for name, mtype in topic_types.items()
        if name in REQUIRED_TOPICS
    }

    streams: dict[str, list[tuple]] = {t: [] for t in REQUIRED_TOPICS}
    while reader.has_next():
        topic, raw_data, t_ns = reader.read_next()
        if topic not in msg_classes:
            continue
        msg = deserialize_message(raw_data, msg_classes[topic])
        _append_parsed_message(streams, topic, msg, t_ns, gt_pose_index)

    return streams


def _read_bag_rosbags(bag_dir: Path, gt_pose_index: int) -> dict[str, list[tuple]]:
    """Read MCAP bag using pure-Python `rosbags` library."""
    from rosbags.highlevel import AnyReader

    streams: dict[str, list[tuple]] = {t: [] for t in REQUIRED_TOPICS}
    with AnyReader([bag_dir]) as reader:
        connections = [c for c in reader.connections if c.topic in REQUIRED_TOPICS]
        for conn, t_ns, raw_data in reader.messages(connections=connections):
            msg = reader.deserialize(raw_data, conn.msgtype)
            _append_parsed_message(streams, conn.topic, msg, t_ns, gt_pose_index)

    return streams


def _append_parsed_message(
    streams: dict[str, list[tuple]],
    topic: str,
    msg: Any,
    t_ns: int,
    gt_pose_index: int,
) -> None:
    """Extract numeric fields from a deserialized ROS message into topic streams."""
    t_sec = stamp_to_sec(msg, t_ns)

    if topic == TOPIC_GT:
        poses = getattr(msg, "poses", None)
        if poses is not None and len(poses) > gt_pose_index:
            pose = poses[gt_pose_index]
            yaw = yaw_from_quaternion(
                float(pose.orientation.w),
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
            )
            streams[TOPIC_GT].append((t_sec, float(pose.position.x), float(pose.position.y), yaw))

    elif topic == TOPIC_IMU:
        acc = msg.linear_acceleration
        gyr = msg.angular_velocity
        streams[TOPIC_IMU].append(
            (t_sec, float(acc.x), float(acc.y), float(acc.z), float(gyr.x), float(gyr.y), float(gyr.z))
        )

    elif topic == TOPIC_ODOM:
        tw = msg.twist.twist
        streams[TOPIC_ODOM].append((t_sec, float(tw.linear.x), float(tw.angular.z), t_ns * 1e-9))

    elif topic == TOPIC_CMD:
        # Handle both TwistStamped (msg.twist) and Twist
        tw = msg.twist if hasattr(msg, "twist") else msg
        streams[TOPIC_CMD].append((t_sec, float(tw.linear.x), float(tw.angular.z), t_ns * 1e-9))


def read_mcap_streams(bag_dir: Path, gt_pose_index: int = 5) -> dict[str, list[tuple]]:
    """Read required topic streams from an MCAP bag directory using available backend."""
    try:
        return _read_bag_rosbag2(bag_dir, gt_pose_index)
    except ImportError:
        pass

    try:
        return _read_bag_rosbags(bag_dir, gt_pose_index)
    except ImportError as exc:
        raise RuntimeError(
            "Neither ROS 2 `rosbag2_py` nor pure-Python `rosbags` is installed. "
            "Source `/opt/ros/jazzy/setup.bash` or install `rosbags` (`pip install rosbags`)."
        ) from exc


def _dedup_sorted(arr: np.ndarray) -> np.ndarray:
    """Sort rows by timestamp (column 0) and drop duplicate timestamps."""
    arr = arr[np.argsort(arr[:, 0])]
    _, unique_idx = np.unique(arr[:, 0], return_index=True)
    return arr[unique_idx]


def _interp_zoh(t_src: np.ndarray, y_src: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    """Zero-order hold interpolation (most recent sample <= t_grid, 0 before first sample)."""
    idx = np.searchsorted(t_src, t_grid, side="right") - 1
    out = np.zeros_like(t_grid, dtype=np.float64)
    valid = idx >= 0
    out[valid] = y_src[idx[valid]]
    return out


def synchronize_streams(
    streams: dict[str, list[tuple]],
    dt: float = 0.05,
    speed_gate_mps: float = 0.05,
) -> dict[str, np.ndarray]:
    """Resample raw topic streams onto a uniform 20 Hz grid and derive GT velocities & slip."""
    for topic in REQUIRED_TOPICS:
        if len(streams[topic]) == 0:
            raise ValueError(f"Required topic '{topic}' has 0 messages.")

    gt = _dedup_sorted(np.asarray(streams[TOPIC_GT], dtype=np.float64))
    imu = _dedup_sorted(np.asarray(streams[TOPIC_IMU], dtype=np.float64))
    odom = _dedup_sorted(np.asarray(streams[TOPIC_ODOM], dtype=np.float64))
    cmd = _dedup_sorted(np.asarray(streams[TOPIC_CMD], dtype=np.float64))

    t_start = max(gt[0, 0], imu[0, 0], odom[0, 0])
    t_end = min(gt[-1, 0], imu[-1, 0], odom[-1, 0])
    if t_end - t_start < 2.0 * dt:
        raise ValueError(f"Insufficient overlapping time range: [{t_start:.3f}, {t_end:.3f}] s.")

    t_abs = np.arange(t_start, t_end, dt, dtype=np.float64)
    t_rel = t_abs - t_abs[0]

    # Interpolate continuous signals linearly
    v_enc = np.interp(t_abs, odom[:, 0], odom[:, 1])
    w_enc = np.interp(t_abs, odom[:, 0], odom[:, 2])

    imu_ax = np.interp(t_abs, imu[:, 0], imu[:, 1])
    imu_ay = np.interp(t_abs, imu[:, 0], imu[:, 2])
    imu_az = np.interp(t_abs, imu[:, 0], imu[:, 3])
    imu_wx = np.interp(t_abs, imu[:, 0], imu[:, 4])
    imu_wy = np.interp(t_abs, imu[:, 0], imu[:, 5])
    imu_wz = np.interp(t_abs, imu[:, 0], imu[:, 6])

    gt_x = np.interp(t_abs, gt[:, 0], gt[:, 1])
    gt_y = np.interp(t_abs, gt[:, 0], gt[:, 2])
    gt_yaw_unwrapped = np.interp(t_abs, gt[:, 0], np.unwrap(gt[:, 3]))
    gt_yaw = wrap_angle(gt_yaw_unwrapped)

    # Align cmd_vel timestamps if controller used wall-clock time instead of Gazebo sim time
    cmd_t = cmd[:, 0]
    if cmd_t[-1] < t_start or cmd_t[0] > t_end:
        if odom.shape[1] >= 4 and cmd.shape[1] >= 4:
            odom_by_bag = odom[np.argsort(odom[:, 3])]
            cmd_t = np.interp(cmd[:, 3], odom_by_bag[:, 3], odom_by_bag[:, 0])
            print(
                f"[Info] Aligned wall-clock cmd_vel stamps to sim time via bag receive timestamps "
                f"(cmd_t=[{cmd_t[0]:.2f}, {cmd_t[-1]:.2f}] s)."
            )

    # Zero-order hold for commanded velocities
    cmd_vx = _interp_zoh(cmd_t, cmd[:, 1], t_abs)
    cmd_wz = _interp_zoh(cmd_t, cmd[:, 2], t_abs)

    # Differentiate world GT pose and rotate by -gt_yaw into body frame
    vx_world = np.gradient(gt_x, dt)
    vy_world = np.gradient(gt_y, dt)
    cos_y = np.cos(gt_yaw)
    sin_y = np.sin(gt_yaw)

    gt_vx = vx_world * cos_y + vy_world * sin_y
    gt_vy = -vx_world * sin_y + vy_world * cos_y
    gt_wz = np.gradient(gt_yaw_unwrapped, dt)

    # Slip discrepancy & near-zero-speed mask
    e_v = v_enc - gt_vx
    is_moving = (
        ~((np.abs(v_enc) <= speed_gate_mps) & (np.abs(cmd_vx) <= speed_gate_mps))
    ).astype(np.int64)

    return {
        "t_sec": t_rel,
        "dt_sec": np.full_like(t_rel, dt),
        "cmd_vx": cmd_vx,
        "cmd_wz": cmd_wz,
        "v_enc": v_enc,
        "w_enc": w_enc,
        "imu_ax": imu_ax,
        "imu_ay": imu_ay,
        "imu_az": imu_az,
        "imu_wx": imu_wx,
        "imu_wy": imu_wy,
        "imu_wz": imu_wz,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_yaw": gt_yaw,
        "gt_vx": gt_vx,
        "gt_vy": gt_vy,
        "gt_wz": gt_wz,
        "e_v": e_v,
        "is_moving": is_moving,
    }


def export_synchronized_csv(
    data: dict[str, np.ndarray],
    out_csv: Path,
    run_id: str,
    split: str,
    traction_regime: str,
    mu: float,
) -> int:
    """Write synchronized arrays to CSV using exact schema headers."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n = len(data["t_sec"])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for i in range(n):
            writer.writerow(
                [
                    run_id,
                    split,
                    traction_regime,
                    f"{mu:.2f}",
                    f"{data['t_sec'][i]:.4f}",
                    f"{data['dt_sec'][i]:.4f}",
                    f"{data['cmd_vx'][i]:.6f}",
                    f"{data['cmd_wz'][i]:.6f}",
                    f"{data['v_enc'][i]:.6f}",
                    f"{data['w_enc'][i]:.6f}",
                    f"{data['imu_ax'][i]:.6f}",
                    f"{data['imu_ay'][i]:.6f}",
                    f"{data['imu_az'][i]:.6f}",
                    f"{data['imu_wx'][i]:.6f}",
                    f"{data['imu_wy'][i]:.6f}",
                    f"{data['imu_wz'][i]:.6f}",
                    f"{data['gt_x'][i]:.6f}",
                    f"{data['gt_y'][i]:.6f}",
                    f"{data['gt_yaw'][i]:.6f}",
                    f"{data['gt_vx'][i]:.6f}",
                    f"{data['gt_vy'][i]:.6f}",
                    f"{data['gt_wz'][i]:.6f}",
                    f"{data['e_v'][i]:.6f}",
                    int(data["is_moving"][i]),
                ]
            )
    return n


def convert_run(
    bag_dir: Path,
    out_csv: Path,
    run_meta: dict[str, Any],
    gt_pose_index: int = 5,
    dt: float = 0.05,
) -> None:
    """Validate, read, synchronize, and export one MCAP bag."""
    print(f"[Convert] Validating {bag_dir} ...")
    report = validate_bag(bag_dir)
    if not report["verified"]:
        raise RuntimeError(
            f"Bag validation failed for '{bag_dir}': " + "; ".join(report["errors"])
        )

    print(
        f"  [Valid] duration={report['duration_sec']:.2f} s | "
        f"total_messages={report['total_messages']}"
    )
    streams = read_mcap_streams(bag_dir, gt_pose_index=gt_pose_index)
    counts_str = ", ".join(f"{k}={len(v)}" for k, v in streams.items())
    print(f"  Topic counts: {counts_str}")

    sync = synchronize_streams(streams, dt=dt)
    n_rows = export_synchronized_csv(
        data=sync,
        out_csv=out_csv,
        run_id=str(run_meta["run_id"]),
        split=str(run_meta["split"]),
        traction_regime=str(run_meta["traction_regime"]),
        mu=float(run_meta["mu"]),
    )
    moving_pct = 100.0 * float(np.mean(sync["is_moving"]))
    print(
        f"  [OK] Wrote {n_rows} rows ({sync['t_sec'][-1]:.1f} s) -> {out_csv} "
        f"| moving={moving_pct:.1f}% | mean(e_v)={np.mean(sync['e_v']):+.4f} m/s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ROS 2 MCAP bags to synchronized 20 Hz CSVs."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to runs_manifest.yaml (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Convert a single run_id from the manifest (default: convert all available bags).",
    )
    parser.add_argument(
        "--bags-dir",
        type=Path,
        default=None,
        help="Override raw MCAP bags directory (default: from manifest).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override processed CSV output directory (default: from manifest).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.05,
        help="Uniform resampling period in seconds (default: 0.05 = 20 Hz).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    defaults = manifest.get("defaults", {})
    runs = {r["run_id"]: r for r in manifest.get("runs", [])}

    bags_dir = (args.bags_dir or Path(defaults.get("raw_bags_dir", "~/orchard_data/raw_bags"))).expanduser()
    out_dir = (args.out_dir or Path(defaults.get("processed_csv_dir", "~/orchard_data/processed_csv"))).expanduser()
    gt_pose_index = int(defaults.get("gt_pose_index", 5))

    target_ids = [args.run_id] if args.run_id else list(runs.keys())
    converted = 0

    for run_id in target_ids:
        if run_id not in runs:
            raise SystemExit(f"Unknown run_id '{run_id}' in {args.manifest}.")
        bag_dir = bags_dir / run_id
        if not bag_dir.exists():
            if args.run_id:
                raise FileNotFoundError(f"Bag directory not found: {bag_dir}")
            print(f"[Skip] Bag not found yet: {bag_dir}")
            continue

        out_csv = out_dir / f"{run_id}.csv"
        convert_run(bag_dir, out_csv, runs[run_id], gt_pose_index=gt_pose_index, dt=args.dt)
        converted += 1

    print(f"\nDone. Converted {converted} run(s) into {out_dir}.")


if __name__ == "__main__":
    main()
