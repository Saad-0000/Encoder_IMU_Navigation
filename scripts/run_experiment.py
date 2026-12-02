#!/usr/bin/env python3
"""Experiment runner helper for Orchard UGV data collection.

Reads a run entry from `configs/runs_manifest.yaml`, builds the exact ROS 2 commands
for Gazebo simulation, `ros_gz_bridge`, `ros2 bag record -s mcap`, and
`scripts/corridor_waypoint_controller.py`.

Modes:
  - Default (print): Prints the exact 4 commands for manual multi-terminal execution.
  - --launch:        Launches all 4 processes in order, waits for completion,
                     verifies bag topic counts, and saves `<run_id>_metadata.json`.
  - --verify-only:   Verifies an already-recorded bag and saves metadata JSON.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any

import yaml


from check_bag import REQUIRED_TOPICS as REQUIRED_BAG_TOPICS, validate_bag

DEFAULT_MANIFEST = Path("configs/runs_manifest.yaml")


def load_manifest(manifest_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load defaults and run entries keyed by run_id."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    defaults = data.get("defaults", {})
    runs = {entry["run_id"]: entry for entry in data.get("runs", [])}
    return defaults, runs


def build_commands(
    run_cfg: dict[str, Any],
    defaults: dict[str, Any],
    bag_output_dir: Path,
    setup_path: str | None = None,
    enable_live_plot: bool = False,
) -> dict[str, list[str]]:
    """Construct exact ROS 2 CLI commands for a single manifest run."""
    world_path = Path(run_cfg["world_file"]).resolve()
    waypoint_csv = Path(run_cfg.get("waypoint_csv", defaults.get("waypoint_csv", "orchard_loop_waypoints.csv"))).resolve()
    ctrl = run_cfg.get("controller", {})

    origin_x = float(defaults.get("origin_x", 0.0))
    origin_y = float(defaults.get("origin_y", -1.5))
    gt_pose_topic = str(defaults.get("gt_pose_topic", "/model/a200_0000/robot/pose"))
    gt_pose_index = int(defaults.get("gt_pose_index", 5))
    control_rate_hz = float(defaults.get("control_rate_hz", 20.0))
    topics = list(defaults.get("record_topics", REQUIRED_BAG_TOPICS))

    # 1. Gazebo simulation via local launch/orchard_sim.launch.py (supports custom friction SDFs)
    sim_launch = Path("launch/orchard_sim.launch.py").resolve()
    sim_cmd = [
        "ros2", "launch", str(sim_launch),
        f"world_file:={world_path}",
        f"x:={origin_x}",
        f"y:={origin_y}",
    ]
    if setup_path:
        sim_cmd.append(f"setup_path:={setup_path}")

    # 2. Ground-truth pose bridge (Gazebo Pose_V -> ROS 2 PoseArray)
    bridge_cmd = [
        "ros2", "run", "ros_gz_bridge", "parameter_bridge",
        f"{gt_pose_topic}@geometry_msgs/msg/PoseArray[gz.msgs.Pose_V",
    ]

    # 3. MCAP bag recording
    bag_cmd = [
        "ros2", "bag", "record",
        "-s", "mcap",
        "-o", str(bag_output_dir),
        *topics,
    ]

    # 4. Closed-loop corridor waypoint controller
    drift_threshold = float(ctrl.get("drift_threshold", defaults.get("drift_threshold", 0.4)))
    controller_script = Path("scripts/corridor_waypoint_controller.py").resolve()
    controller_cmd = [
        sys.executable, str(controller_script),
        "--drift-threshold", f"{drift_threshold:.3f}",
        "--ros-args",
        "-p", f"csv_path:={waypoint_csv}",
        "-p", f"origin_x:={origin_x}",
        "-p", f"origin_y:={origin_y}",
        "-p", f"gt_pose_topic:={gt_pose_topic}",
        "-p", f"gt_pose_index:={gt_pose_index}",
        "-p", f"control_rate_hz:={control_rate_hz}",
        "-p", f"min_linear_vel:={float(ctrl.get('min_linear_vel', 0.12))}",
        "-p", f"max_linear_vel:={float(ctrl.get('max_linear_vel', 0.65))}",
        "-p", f"min_angular_vel:={float(ctrl.get('min_angular_vel', 0.0))}",
        "-p", f"max_angular_vel:={float(ctrl.get('max_angular_vel', 0.75))}",
        "-p", f"lookahead_dist:={float(ctrl.get('lookahead_dist', 1.8))}",
        "-p", f"kp_heading:={float(ctrl.get('kp_heading', 1.6))}",
        "-p", f"enable_live_plot:={'true' if enable_live_plot else 'false'}",
    ]

    return {
        "simulation": sim_cmd,
        "bridge": bridge_cmd,
        "bag_record": bag_cmd,
        "controller": controller_cmd,
    }


def inspect_bag_metadata(bag_dir: Path) -> dict[str, Any]:
    """Validate rosbag2 metadata.yaml for non-zero duration, message_count, and required topics."""
    return validate_bag(bag_dir)


def save_run_metadata(
    bag_dir: Path,
    run_cfg: dict[str, Any],
    commands: dict[str, list[str]],
    verification: dict[str, Any],
) -> Path:
    """Write run metadata JSON alongside the recorded bag."""
    bag_dir.mkdir(parents=True, exist_ok=True)
    out_path = bag_dir / f"{run_cfg['run_id']}_metadata.json"
    payload = {
        "run_id": run_cfg["run_id"],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_entry": run_cfg,
        "commands": {k: shlex.join(v) for k, v in commands.items()},
        "bag_verification": verification,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def terminate_process(proc: subprocess.Popen | None, name: str, timeout: float = 8.0) -> None:
    """Gracefully stop a subprocess with SIGINT, falling back to SIGTERM/SIGKILL."""
    if proc is None or proc.poll() is not None:
        return
    print(f"[Stop] Sending SIGINT to {name} (pid={proc.pid})...")
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[Stop] Escalating to SIGTERM for {name}...")
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def launch_experiment(
    commands: dict[str, list[str]],
    sim_wait: float,
    bridge_wait: float,
) -> None:
    """Launch simulation, bridge, bag recorder, and controller sequentially."""
    procs: dict[str, subprocess.Popen | None] = {
        "simulation": None,
        "bridge": None,
        "bag_record": None,
        "controller": None,
    }
    try:
        print(f"[Launch] Starting Gazebo simulation (waiting {sim_wait:.1f}s)...")
        procs["simulation"] = subprocess.Popen(commands["simulation"])
        time.sleep(sim_wait)

        print(f"[Launch] Starting ros_gz_bridge (waiting {bridge_wait:.1f}s)...")
        procs["bridge"] = subprocess.Popen(commands["bridge"])
        time.sleep(bridge_wait)

        print("[Launch] Starting MCAP bag recorder...")
        procs["bag_record"] = subprocess.Popen(commands["bag_record"])
        time.sleep(2.0)

        print("[Launch] Starting corridor waypoint controller (Ctrl+C when loop completes)...")
        procs["controller"] = subprocess.Popen(commands["controller"])
        procs["controller"].wait()
    except KeyboardInterrupt:
        print("\n[Info] Interrupted by user; shutting down cleanly...")
    finally:
        terminate_process(procs["controller"], "controller")
        terminate_process(procs["bag_record"], "bag_record")
        terminate_process(procs["bridge"], "bridge")
        terminate_process(procs["simulation"], "simulation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print, launch, or verify an orchard UGV data-collection run."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to runs manifest YAML (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run ID from manifest (e.g., run_01_high_slow_mu090_v030).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all runs defined in the manifest and exit.",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch all ROS 2 processes automatically instead of printing commands.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing bag and write its metadata JSON.",
    )
    parser.add_argument(
        "--setup-path",
        type=str,
        default=None,
        help="Optional Clearpath setup_path argument passed to simulation.launch.py.",
    )
    parser.add_argument(
        "--live-plot",
        action="store_true",
        help="Enable matplotlib live plot in corridor_waypoint_controller.py.",
    )
    parser.add_argument(
        "--sim-wait",
        type=float,
        default=12.0,
        help="Seconds to wait after launching Gazebo before starting bridge (default: 12.0).",
    )
    parser.add_argument(
        "--bridge-wait",
        type=float,
        default=3.0,
        help="Seconds to wait after launching bridge before starting recorder (default: 3.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults, runs = load_manifest(args.manifest)

    if args.list:
        print(f"Configured runs in {args.manifest}:")
        for run_id, cfg in runs.items():
            ctrl = cfg.get("controller", {})
            print(
                f"  - {run_id:30s} | split={cfg['split']:5s} | "
                f"traction={cfg['traction_regime']:4s} (mu={cfg['mu']:.2f}) | "
                f"v_max={ctrl.get('max_linear_vel', 0.0):.2f} m/s"
            )
        return

    if not args.run_id:
        raise SystemExit("Error: specify --run-id <id> or --list.")
    if args.run_id not in runs:
        raise SystemExit(f"Error: unknown run_id '{args.run_id}'. Use --list to see valid IDs.")

    run_cfg = runs[args.run_id]
    raw_bags_dir = Path(defaults.get("raw_bags_dir", "~/orchard_data/raw_bags")).expanduser()
    bag_output_dir = raw_bags_dir / args.run_id

    commands = build_commands(
        run_cfg=run_cfg,
        defaults=defaults,
        bag_output_dir=bag_output_dir,
        setup_path=args.setup_path,
        enable_live_plot=args.live_plot,
    )

    if args.verify_only:
        verification = inspect_bag_metadata(bag_output_dir)
        meta_path = save_run_metadata(bag_output_dir, run_cfg, commands, verification)
        print(json.dumps(verification, indent=2))
        print(f"[Saved] Metadata written to {meta_path}")
        if not verification["verified"]:
            sys.exit(1)
        return

    print(f"=== Run: {args.run_id} (split={run_cfg['split']}, mu={run_cfg['mu']:.2f}) ===")
    for step_name, cmd in commands.items():
        print(f"\n[{step_name}]\n  {shlex.join(cmd)}")

    if not args.launch:
        print(
            "\n[Dry Run] Run the 4 commands above in separate sourced ROS 2 terminals, "
            "or re-run with --launch to execute automatically.\n"
            f"After recording, verify with:\n  python3 scripts/run_experiment.py "
            f"--run-id {args.run_id} --verify-only"
        )
        return

    raw_bags_dir.mkdir(parents=True, exist_ok=True)
    launch_experiment(commands, sim_wait=args.sim_wait, bridge_wait=args.bridge_wait)

    verification = inspect_bag_metadata(bag_output_dir)
    meta_path = save_run_metadata(bag_output_dir, run_cfg, commands, verification)
    print("\n=== Bag Verification ===")
    print(json.dumps(verification, indent=2))
    print(f"[Saved] Metadata written to {meta_path}")
    if not verification["verified"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
