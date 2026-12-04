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
import os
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
    live_ekf: bool = False,
    ekf_model_path: Path | None = None,
    standard_ekf_only: bool = False,
    record_bag: bool = False,
    ekf_drift_threshold: float | None = None,
    compare_ekf: bool = False,
) -> dict[str, list[str]]:
    """Construct exact ROS 2 CLI commands for a single manifest run."""
    world_path = Path(run_cfg["world_file"]).resolve()
    waypoint_csv = Path(run_cfg.get("waypoint_csv", defaults.get("waypoint_csv", "orchard_loop_waypoints.csv"))).resolve()
    ctrl = run_cfg.get("controller", {})

    origin_x = float(run_cfg.get("origin_x", defaults.get("origin_x", 0.0)))
    origin_y = float(run_cfg.get("origin_y", defaults.get("origin_y", -1.5)))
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
    record_topics = list(topics)
    if live_ekf and "/a200_0000/ekf/odom" not in record_topics:
        record_topics.append("/a200_0000/ekf/odom")
    bag_cmd = [
        "ros2", "bag", "record",
        "-s", "mcap",
        "-o", str(bag_output_dir),
        *record_topics,
    ]

    # 4. Closed-loop corridor waypoint controller
    if live_ekf:
        if ekf_drift_threshold is not None:
            drift_threshold = float(ekf_drift_threshold)
        elif record_bag:
            # Use manifest safety threshold (e.g. 1.2 m) during DAgger recording so
            # the robot stays clear of orchard trees if EKF drifts, otherwise 100 m.
            cfg_dt = float(ctrl.get("drift_threshold", 1.2))
            drift_threshold = cfg_dt if cfg_dt > 0.0 else 1.2
        else:
            drift_threshold = 100.0
    else:
        drift_threshold = float(ctrl.get("drift_threshold", defaults.get("drift_threshold", 0.4)))
    ctrl_origin_x = 0.0 if live_ekf else origin_x
    ctrl_origin_y = 0.0 if live_ekf else origin_y
    controller_script = Path("scripts/corridor_waypoint_controller.py").resolve()
    controller_cmd = [
        sys.executable, str(controller_script),
        "--drift-threshold", f"{drift_threshold:.3f}",
        "--ros-args",
        "-p", "use_sim_time:=true",
        "-p", f"csv_path:={waypoint_csv}",
        "-p", f"origin_x:={ctrl_origin_x}",
        "-p", f"origin_y:={ctrl_origin_y}",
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
    if live_ekf:
        controller_cmd.extend(["-p", "odom_topic:=/a200_0000/ekf/odom"])
    if compare_ekf:
        controller_cmd.extend(["-p", "compare_odom_topic:=/a200_0000/ekf_std/odom"])

    cmds: dict[str, list[str]] = {
        "simulation": sim_cmd,
        "bridge": bridge_cmd,
    }
    if live_ekf:
        venv_py = Path(".venv/bin/python3").absolute()
        ekf_py = str(venv_py) if venv_py.exists() else sys.executable
        ekf_script = Path("scripts/ekf_slip_node.py").resolve()
        model_p = (ekf_model_path or Path("~/orchard_data/models/slip_model.pt")).expanduser()
        ekf_cmd = [
            ekf_py, str(ekf_script),
            "--mode", "ros2",
            "--origin-x", f"{origin_x}",
            "--origin-y", f"{origin_y}",
        ]
        if not standard_ekf_only:
            ekf_cmd.extend(["--use-slip-correction", "--model-path", str(model_p)])
        cmds["ekf_node"] = ekf_cmd
        if compare_ekf:
            cmds["std_ekf_node"] = [
                ekf_py, str(ekf_script),
                "--mode", "ros2",
                "--origin-x", f"{origin_x}",
                "--origin-y", f"{origin_y}",
                "--output-topic", "/a200_0000/ekf_std/odom",
            ]
    if (not live_ekf) or record_bag:
        cmds["bag_record"] = bag_cmd

    cmds["controller"] = controller_cmd
    return cmds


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


def _clean_subprocess_env() -> dict[str, str]:
    """Return a copy of os.environ stripped of Snap-injected GTK/locale vars.

    Snap-packaged terminals (e.g. VS Code) export `GTK_PATH=/snap/...` etc., which
    causes `gz sim gui` (and Qt/GTK matplotlib backends) to load incompatible
    core20 `libpthread.so.0` and crash immediately.
    """
    env = os.environ.copy()
    snap_polluted_keys = (
        "GTK_PATH",
        "GTK_EXE_PREFIX",
        "GTK_IM_MODULE_FILE",
        "GDK_PIXBUF_MODULE_FILE",
        "GDK_PIXBUF_MODULEDIR",
        "GIO_MODULE_DIR",
        "GSETTINGS_SCHEMA_DIR",
        "LOCPATH",
    )
    for key in snap_polluted_keys:
        if "/snap/" in env.get(key, ""):
            env.pop(key, None)
    for key in list(env.keys()):
        if key == "SNAP" or key.startswith("SNAP_"):
            env.pop(key, None)
    for key in ("XDG_DATA_DIRS", "XDG_CONFIG_DIRS"):
        orig_key = f"{key}_VSCODE_SNAP_ORIG"
        if orig_key in env:
            env[key] = env[orig_key]
    return env


WHEEL_LINKS = (
    "front_left_wheel_link",
    "front_right_wheel_link",
    "rear_left_wheel_link",
    "rear_right_wheel_link",
)


def apply_wheel_slip(
    run_cfg: dict[str, Any],
    env: dict[str, str],
    world_name: str = "orchard",
    robot_model: str = "a200_0000/robot",
    retries: int = 5,
) -> None:
    """Apply per-regime wheel slip compliance via Gazebo's WheelSlip service."""
    ws_cfg = run_cfg.get("wheel_slip")
    if not ws_cfg:
        return
    slip_long = float(ws_cfg.get("slip_compliance_longitudinal", 1.0))
    slip_lat = float(ws_cfg.get("slip_compliance_lateral", 1.0))
    service = f"/world/{world_name}/wheel_slip/blocking"
    print(
        f"[WheelSlip] Setting compliance on 4 wheels: "
        f"longitudinal={slip_long:.2f}, lateral={slip_lat:.2f} via {service}..."
    )
    for link in WHEEL_LINKS:
        req = (
            f'entity: {{name: "{robot_model}::{link}", type: LINK}} '
            f"slip_compliance_lateral: {slip_lat} "
            f"slip_compliance_longitudinal: {slip_long}"
        )
        ok = False
        last_err = ""
        for attempt in range(1, retries + 1):
            res = subprocess.run(
                [
                    "gz", "service", "-s", service,
                    "--reqtype", "gz.msgs.WheelSlipParametersCmd",
                    "--reptype", "gz.msgs.Boolean",
                    "--timeout", "3000",
                    "--req", req,
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and "true" in res.stdout.lower():
                ok = True
                break
            last_err = (res.stdout + " " + res.stderr).strip()
            time.sleep(1.0)
        if not ok:
            raise RuntimeError(
                f"Failed to set wheel slip on '{link}' after {retries} attempts: {last_err}"
            )
    print("[WheelSlip] Applied successfully to all 4 wheels.")


def launch_experiment(
    commands: dict[str, list[str]],
    run_cfg: dict[str, Any],
    sim_wait: float,
    bridge_wait: float,
) -> None:
    """Launch simulation, apply wheel slip, start bridge, bag recorder, and controller."""
    env = _clean_subprocess_env()
    procs: dict[str, subprocess.Popen | None] = {
        "simulation": None,
        "bridge": None,
        "ekf_node": None,
        "std_ekf_node": None,
        "bag_record": None,
        "controller": None,
    }
    try:
        print(f"[Launch] Starting Gazebo simulation (waiting {sim_wait:.1f}s)...")
        procs["simulation"] = subprocess.Popen(commands["simulation"], env=env)
        time.sleep(sim_wait)

        apply_wheel_slip(run_cfg, env=env)

        print(f"[Launch] Starting ros_gz_bridge (waiting {bridge_wait:.1f}s)...")
        procs["bridge"] = subprocess.Popen(commands["bridge"], env=env)
        time.sleep(bridge_wait)

        if "ekf_node" in commands:
            print("[Launch] Starting live EKF node...")
            procs["ekf_node"] = subprocess.Popen(commands["ekf_node"], env=env)
            time.sleep(2.0)

        if "std_ekf_node" in commands:
            print("[Launch] Starting parallel Standard EKF node for live comparison...")
            procs["std_ekf_node"] = subprocess.Popen(commands["std_ekf_node"], env=env)
            time.sleep(1.0)

        if "bag_record" in commands:
            print("[Launch] Starting MCAP bag recorder...")
            procs["bag_record"] = subprocess.Popen(commands["bag_record"], env=env)
            time.sleep(2.0)

        print("[Launch] Starting corridor waypoint controller (Ctrl+C when loop completes)...")
        procs["controller"] = subprocess.Popen(commands["controller"], env=env)
        procs["controller"].wait()
    except KeyboardInterrupt:
        print("\n[Info] Interrupted by user; shutting down cleanly...")
    finally:
        terminate_process(procs["controller"], "controller")
        terminate_process(procs["bag_record"], "bag_record")
        terminate_process(procs["std_ekf_node"], "std_ekf_node")
        terminate_process(procs["ekf_node"], "ekf_node")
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
        "--live-ekf",
        action="store_true",
        help="Closed-loop live test: run live Slip-Corrected EKF and steer purely on /a200_0000/ekf/odom (no bag recording).",
    )
    parser.add_argument(
        "--standard-ekf",
        action="store_true",
        help="With --live-ekf, run Standard EKF without neural slip correction for side-by-side comparison.",
    )
    parser.add_argument(
        "--compare-ekf",
        action="store_true",
        help="Live comparison mode: steer with AI Slip-Corrected EKF and run Standard EKF in parallel on the same live plot.",
    )
    parser.add_argument(
        "--ekf-model",
        type=Path,
        default=Path("~/orchard_data/models/slip_model.pt").expanduser(),
        help="Path to trained slip_model.pt for --live-ekf.",
    )
    parser.add_argument(
        "--record-bag",
        action="store_true",
        help="With --live-ekf, record an MCAP bag (including GT pose & /a200_0000/ekf/odom) for closed-loop DAgger retraining.",
    )
    parser.add_argument(
        "--ekf-drift-threshold",
        type=float,
        default=None,
        help="Optional GT safety-fallback threshold (m) when using --live-ekf (default: 100.0 without --record-bag, manifest value or 1.2 with --record-bag).",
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

    if args.compare_ekf:
        args.live_ekf = True
        args.live_plot = True

    commands = build_commands(
        run_cfg=run_cfg,
        defaults=defaults,
        bag_output_dir=bag_output_dir,
        setup_path=args.setup_path,
        enable_live_plot=args.live_plot,
        live_ekf=args.live_ekf,
        ekf_model_path=args.ekf_model,
        standard_ekf_only=args.standard_ekf,
        record_bag=args.record_bag,
        ekf_drift_threshold=args.ekf_drift_threshold,
        compare_ekf=args.compare_ekf,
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

    if args.live_ekf and not args.record_bag:
        launch_experiment(commands, run_cfg=run_cfg, sim_wait=args.sim_wait, bridge_wait=args.bridge_wait)
        return

    raw_bags_dir.mkdir(parents=True, exist_ok=True)
    launch_experiment(commands, run_cfg=run_cfg, sim_wait=args.sim_wait, bridge_wait=args.bridge_wait)

    verification = inspect_bag_metadata(bag_output_dir)
    meta_path = save_run_metadata(bag_output_dir, run_cfg, commands, verification)
    print("\n=== Bag Verification ===")
    print(json.dumps(verification, indent=2))
    print(f"[Saved] Metadata written to {meta_path}")
    if not verification["verified"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
