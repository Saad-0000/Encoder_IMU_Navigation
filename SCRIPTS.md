# Script-by-Script Reference Guide (`scripts/`)

Complete reference for all 10 scripts in the Orchard UGV wheel-slip estimation and Slip-Corrected EKF pipeline.

---

## 1. `scripts/loop_waypoints.py`

- **Purpose & Role:** Parses the orchard tree-trunk COLLADA mesh, extracts 2D trunk centers via DBSCAN, verifies trunk clearance, and generates a closed-loop corridor waypoint CSV (outbound leg, far headland U-turn, return leg, near headland U-turn).
- **Inputs:**
  - COLLADA mesh: `/opt/ros/jazzy/share/clearpath_gz/meshes/orchard/orchard_trunks.dae` (source `Tree_lp_11_001-mesh-positions`, scale `0.00105`, offset `(-10.0, -10.0, 0.0)`).
- **Outputs:**
  - Waypoint CSV (`wp_id,corridor_id,x,y,yaw`), e.g. `orchard_loop_waypoints.csv`.
- **Key Functions:**
  - `parse_dae_positions(dae_path, mesh_source_id)` — Extracts raw 3D vertex coordinates from the COLLADA XML.
  - `transform_and_filter_points(points, scale_factor, model_offset, ...)` — Maps mesh vertices into world coordinates.
  - `extract_trunk_centers_2d(points, eps, min_samples)` — Clusters trunk vertices with DBSCAN (with automatic fallback thresholds).
  - `group_trees_into_rows(tree_centers, row_axis, row_tol)` — Groups detected trunks into orchard rows.
  - `generate_corridor_loop_waypoints(...)` — Builds outbound/return legs and semicircular headland U-turn arcs.
  - `check_trunk_clearance(waypoints, trunk_centers, min_safe_dist)` — Warns if any waypoint is closer than `0.8 m` to a trunk center.
  - `save_waypoints_csv(waypoints, output_csv)` — Exports formatted CSV.
- **CLI Arguments:**
  - `-o, --output` (str, default `corridor_loop_waypoints.csv`): Output CSV path.
  - `--corridor-y` (float, default `-1.5`): Outbound corridor centerline Y (m).
  - `--return-y` (float, default `1.5`): Return corridor centerline Y (m).
  - `--x-start` (float, default `0.0`): Corridor start X (m).
  - `--x-end` (float, default `24.0`): Corridor end X (m).
  - `--spacing` (float, default `2.0`): Straight-leg waypoint spacing (m).
  - `--turn-points` (int, default `7`): Intermediate waypoints per U-turn arc.
- **Example Command:**
  ```bash
  python3 scripts/loop_waypoints.py -o orchard_loop_waypoints.csv --x-start 0.0 --x-end 24.0 --spacing 2.0
  ```

---

## 2. `scripts/corridor_waypoint_controller.py`

- **Purpose & Role:** ROS 2 closed-loop waypoint-following controller using a blended Pure Pursuit + heading PD law with automatic ground-truth fallback when GT-to-path drift exceeds `--drift-threshold`.
- **Inputs (ROS 2 Topics & Files):**
  - Waypoint CSV (`csv_path` parameter).
  - `/a200_0000/platform/odom` (`nav_msgs/msg/Odometry`).
  - `/model/a200_0000/robot/pose` (`geometry_msgs/msg/PoseArray`, index `5`, or `PoseStamped`).
- **Outputs (ROS 2 Topics):**
  - `/a200_0000/cmd_vel` (`geometry_msgs/msg/TwistStamped` or `Twist`).
  - Optional live Matplotlib trajectory plot showing corridor zone, odom, and GT.
- **Key Classes & Functions:**
  - `CorridorWaypointController(Node)` — Main ROS 2 controller node.
  - `point_to_polyline_distance(px, py, waypoints)` — Computes GT distance to reference corridor.
  - `compute_corridor_strip(waypoints, half_width)` — Generates shaded odom-zone polygon for live plotting.
  - `load_waypoints_csv(csv_path)` — Parses `Waypoint` dataclasses.
- **CLI Arguments & ROS 2 Parameters:**
  - CLI: `--drift-threshold` (float, default `0.4`): Max GT-to-path distance (m) before falling back to GT feedback.
  - ROS 2 Parameters (`--ros-args -p name:=value`):
    - `csv_path` (`"waypoints.csv"`), `odom_topic` (`"/a200_0000/platform/odom"`), `gt_pose_topic` (`"/model/a200_0000/robot/pose"`), `gt_pose_type` (`"pose_array"`), `gt_pose_index` (`5`), `cmd_vel_topic` (`"/a200_0000/cmd_vel"`), `use_stamped_cmd_vel` (`True`), `base_frame_id` (`"a200_0000/base_link"`).
    - `origin_x` (`0.0`), `origin_y` (`-1.5`), `drift_threshold` (`0.4`), `control_rate_hz` (`20.0`), `lookahead_dist` (`1.8`), `goal_tolerance` (`0.5`), `final_goal_tolerance` (`0.25`), `final_yaw_tolerance` (`0.08`).
    - `min_linear_vel` (`0.12`), `max_linear_vel` (`0.65`), `min_angular_vel` (`0.0`), `max_angular_vel` (`0.75`), `kp_heading` (`1.6`), `kp_final_yaw` (`1.2`).
    - `enable_live_plot` (`True`), `plot_rate_hz` (`5.0`).
- **Example Command:**
  ```bash
  python3 scripts/corridor_waypoint_controller.py --drift-threshold 0.4 \
    --ros-args -p csv_path:=orchard_loop_waypoints.csv -p max_linear_vel:=0.55 -p enable_live_plot:=false
  ```

---

## 3. `scripts/setup_worlds.py`

- **Purpose & Role:** Copies the stock Clearpath orchard SDF world into 3 traction-regime variants by cleanly updating ground-plane ODE `<mu>` and `<mu2>` friction tags.
- **Inputs:**
  - Base world SDF: `/opt/ros/jazzy/share/clearpath_gz/worlds/orchard.sdf`.
- **Outputs:**
  - `worlds/orchard_mu090.sdf` (`mu = mu2 = 0.90`)
  - `worlds/orchard_mu045.sdf` (`mu = mu2 = 0.45`)
  - `worlds/orchard_mu025.sdf` (`mu = mu2 = 0.25`)
- **Key Functions:**
  - `find_ground_collisions(root)` — Locates ground-plane collision elements in the SDF XML tree.
  - `set_ode_friction(collision, mu)` — Creates or updates `<surface><friction><ode><mu>` and `<mu2>`.
  - `generate_world_variant(source_sdf, output_sdf, mu)` — Writes formatted SDF variant.
- **CLI Arguments:**
  - `--source` (Path, default `/opt/ros/jazzy/share/clearpath_gz/worlds/orchard.sdf`): Base SDF file.
  - `--output-dir` (Path, default `worlds`): Output directory.
- **Example Command:**
  ```bash
  python3 scripts/setup_worlds.py --output-dir worlds
  ```

---

## 4. `scripts/run_experiment.py`

- **Purpose & Role:** Reads an experiment entry from `configs/runs_manifest.yaml`, prints or launches the 4 coordinated ROS 2 processes (`launch/orchard_sim.launch.py`, `ros_gz_bridge`, `ros2 bag record -s mcap`, `corridor_waypoint_controller.py`), validates the recorded bag via `check_bag.validate_bag` (failing loudly if `message_count == 0`, `duration == 0`, or any required topic has `0` messages), and writes `<run_id>_metadata.json` alongside the bag.
- **Inputs:**
  - `configs/runs_manifest.yaml`
- **Outputs:**
  - MCAP bag directory at `~/orchard_data/raw_bags/<run_id>/`
  - Metadata JSON at `~/orchard_data/raw_bags/<run_id>/<run_id>_metadata.json`
- **Key Functions:**
  - `load_manifest(manifest_path)` — Parses defaults and per-run configs.
  - `build_commands(run_cfg, defaults, bag_output_dir, ...)` — Assembles exact CLI commands.
  - `launch_experiment(commands, sim_wait, bridge_wait)` — Orchestrates startup and graceful `SIGINT` shutdown.
  - `inspect_bag_metadata(bag_dir)` — Validates topic counts in rosbag2 `metadata.yaml`.
  - `save_run_metadata(...)` — Writes reproducible run provenance JSON.
- **CLI Arguments:**
  - `--manifest` (Path, default `configs/runs_manifest.yaml`)
  - `--run-id` (str): Manifest run ID (e.g. `run_01_high_slow_mu090_v030`).
  - `--list`: List all configured runs and exit.
  - `--launch`: Automatically launch all 4 ROS 2 processes (omit to print commands only).
  - `--verify-only`: Verify an existing bag and write its metadata JSON.
  - `--setup-path` (str): Optional Clearpath `setup_path` launch argument.
  - `--live-plot`: Enable live Matplotlib window in the controller.
  - `--sim-wait` (float, default `12.0`), `--bridge-wait` (float, default `3.0`): Startup delays (s).
- **Example Command:**
  ```bash
  python3 scripts/run_experiment.py --run-id run_01_high_slow_mu090_v030 --launch
  ```

---

## 5. `scripts/mcap_to_csv.py`

- **Purpose & Role:** Reads recorded ROS 2 MCAP bags (using native `rosbag2_py` or pure-Python `rosbags`), verifies required topics, resamples onto a uniform `20 Hz` (`dt = 0.05 s`) grid, computes body-frame GT velocities (`gt_vx, gt_vy, gt_wz`), slip label `e_v = v_enc - gt_vx`, and near-zero-speed mask `is_moving`.
- **Inputs:**
  - `configs/runs_manifest.yaml`
  - MCAP bags in `~/orchard_data/raw_bags/<run_id>/`
- **Outputs:**
  - Synchronized 24-column CSVs in `~/orchard_data/processed_csv/<run_id>.csv` with exact headers:
    `run_id,split,traction_regime,mu,t_sec,dt_sec,cmd_vx,cmd_wz,v_enc,w_enc,imu_ax,imu_ay,imu_az,imu_wx,imu_wy,imu_wz,gt_x,gt_y,gt_yaw,gt_vx,gt_vy,gt_wz,e_v,is_moving`
- **Key Functions:**
  - `read_mcap_streams(bag_dir, gt_pose_index)` — Reads required topics via `rosbag2_py` or `rosbags`.
  - `synchronize_streams(streams, dt, speed_gate_mps)` — Resamples to 20 Hz, differentiates/rotates GT pose, computes `e_v` and `is_moving`.
  - `export_synchronized_csv(...)` — Writes exact-schema CSV.
  - `convert_run(...)` — End-to-end conversion for a single run.
- **CLI Arguments:**
  - `--manifest` (Path, default `configs/runs_manifest.yaml`)
  - `--run-id` (str, optional): Convert only one run (default: all available bags).
  - `--bags-dir` (Path, optional): Override raw bags directory.
  - `--out-dir` (Path, optional): Override CSV output directory.
  - `--dt` (float, default `0.05`): Uniform resampling step in seconds (`20 Hz`).
- **Example Command:**
  ```bash
  python3 scripts/mcap_to_csv.py --dt 0.05
  ```

---

## 6. `scripts/build_windows.py`

- **Purpose & Role:** Constructs causal sliding-window numpy tensors from synchronized CSVs with strict run-level `train`/`val`/`test` isolation, near-zero-speed masking (`is_moving == 1`), and training-only z-score feature normalization.
- **Inputs:**
  - Synchronized CSVs in `~/orchard_data/processed_csv/*.csv`
- **Outputs:**
  - `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy` (`float32`, shape `(N, W, 7)` and `(N,)`)
  - `scaler_stats.json` (feature names, window size, training mean/std, split counts & run IDs)
- **Key Functions:**
  - `load_run_csv(csv_path)` — Loads the 7 proprioceptive features, `e_v` target, and `is_moving` mask.
  - `extract_causal_windows(features, targets, is_moving, window_size, stride)` — Extracts causal windows `[t - W + 1, ..., t]` within a single run.
  - `build_dataset(csv_dir, out_dir, window_size, stride)` — Aggregates splits, fits scaler on `train` only, and saves `.npy` + `scaler_stats.json`.
- **CLI Arguments:**
  - `--csv-dir` (Path, default `~/orchard_data/processed_csv`)
  - `--out-dir` (Path, default `~/orchard_data/windows`)
  - `--window-size` (int, default `20`): Window length $W$ in samples (`20 = 1.0 s` at `20 Hz`).
  - `--stride` (int, default `1`): Stride between consecutive windows.
- **Example Command:**
  ```bash
  python3 scripts/build_windows.py --window-size 20 --stride 1
  ```

---

## 7. `scripts/train_slip_model.py`

- **Purpose & Role:** Trains a lightweight PyTorch temporal model (`cnn1d` or `lstm`) on the windowed datasets with early stopping on validation RMSE, saves best weights + embedded scaler stats, and benchmarks single-window CPU inference latency.
- **Inputs:**
  - `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy`, `scaler_stats.json`
- **Outputs:**
  - `slip_model.pt` (PyTorch checkpoint with `arch`, `state_dict`, `scaler_mean`, `scaler_std`, metrics)
  - `training_metrics.json` (val/test MAE, RMSE, CPU latency mean/p95 in ms)
- **Key Classes & Functions:**
  - `SlipCNN1D(nn.Module)` — 3-layer 1D Conv + BatchNorm + GlobalAvgPool + MLP head.
  - `SlipLSTM(nn.Module)` — 2-layer LSTM + MLP head.
  - `build_model(arch, in_features, hidden_dim, dropout)` — Model factory imported by `ekf_slip_node.py`.
  - `evaluate_split(model, X, y, device)` — Computes MAE & RMSE.
  - `benchmark_cpu_latency_ms(model, window_size, in_features)` — Measures single-window CPU latency.
- **CLI Arguments:**
  - `--data-dir` (Path, default `~/orchard_data/windows`)
  - `--out-dir` (Path, default `~/orchard_data/models`)
  - `--arch` (`cnn1d` | `lstm`, default `cnn1d`)
  - `--hidden-dim` (int, default `64`), `--dropout` (float, default `0.15`)
  - `--epochs` (int, default `60`), `--batch-size` (int, default `128`), `--lr` (float, default `1e-3`), `--weight-decay` (float, default `1e-4`), `--patience` (int, default `10`), `--loss` (`huber` | `mse`, default `huber`), `--seed` (int, default `42`).
- **Example Command:**
  ```bash
  python3 scripts/train_slip_model.py --arch cnn1d --epochs 60 --patience 10
  ```

---

## 8. `scripts/ekf_slip_node.py`

- **Purpose & Role:** Implements the 5-state `[x, y, psi, v, w]` EKF with analytic Jacobians $F_k, H_k$, Joseph-form covariance update, near-zero-speed gating, and `--use-slip-correction` toggle for both offline replay and live ROS 2 execution.
- **Inputs:**
  - Offline mode: Synchronized 20 Hz CSV (`--input-csv`) and optional `slip_model.pt` (`--model-path`).
  - ROS 2 mode: `/a200_0000/platform/odom`, `/a200_0000/sensors/imu_0/data`, `/a200_0000/cmd_vel`.
- **Outputs:**
  - Offline mode: Trajectory CSV (`t_sec, ekf_x, ekf_y, ekf_yaw, ekf_v, ekf_w, e_v_hat, v_corr`).
  - ROS 2 mode: Publishes `nav_msgs/msg/Odometry` on `/a200_0000/ekf/odom`.
- **Key Classes & Functions:**
  - `SlipCorrectedEKF` — Core 5D EKF (`predict(dt, q_scale)`, `update(v_meas, w_enc, w_imu, r_scale)`).
  - `NeuralSlipPredictor` — Loads `slip_model.pt`, manages causal sliding window buffer, enforces near-zero-speed gating.
  - `run_ekf_on_series(data, use_slip_correction, predictor)` — Offline replay helper reused by `evaluate_baselines.py`.
  - `run_ros2_node(args)` — Live ROS 2 node wrapper.
- **CLI Arguments & ROS 2 Parameters:**
  - `--mode` (`offline` | `ros2`, default `offline`)
  - `--use-slip-correction` (flag): Enables neural slip pre-update correction (omit for Standard EKF).
  - `--model-path` (Path, default `~/orchard_data/models/slip_model.pt`)
  - `--input-csv` (Path), `--output-csv` (Path)
  - `--origin-x` (float, default `0.0`), `--origin-y` (float, default `-1.5`)
  - ROS 2 node parameters: `use_slip_correction`, `model_path`, `origin_x`, `origin_y`, `rate_hz`, `odom_topic`, `imu_topic`, `cmd_vel_topic`, `output_topic`.
- **Example Commands:**
  ```bash
  # Offline Slip-Corrected EKF
  python3 scripts/ekf_slip_node.py --mode offline --use-slip-correction \
    --model-path ~/orchard_data/models/slip_model.pt \
    --input-csv ~/orchard_data/processed_csv/run_09_low_fast_mu025_v080.csv \
    --output-csv ~/orchard_data/eval/run_09_slip_ekf.csv

  # Live ROS 2 node
  python3 scripts/ekf_slip_node.py --mode ros2 --use-slip-correction \
    --model-path ~/orchard_data/models/slip_model.pt
  ```

---

## 9. `scripts/evaluate_baselines.py`

- **Purpose & Role:** Benchmarks **Raw Wheel Odometry**, **Standard EKF**, and **Slip-Corrected EKF** across all test runs on identical trajectories, computing Position RMSE, Final Drift, Heading RMSE, Lateral Row Deviation RMSE, Speed RMSE, and Route Completion (%), and generating summary CSVs and comparison plots.
- **Inputs:**
  - Synchronized 20 Hz CSVs (`--csv-dir`)
  - Reference waypoints CSV (`--waypoints`, default `orchard_loop_waypoints.csv`)
  - Trained model checkpoint (`--model-path`, default `~/orchard_data/models/slip_model.pt`)
- **Outputs:**
  - `baseline_summary.csv`
  - Per-run 2-panel comparison plots: `traj_<run_id>.png`
  - Aggregate bar chart: `metrics_comparison.png`
- **Key Functions:**
  - `integrate_raw_odom(data)` — Dead-reckons `(v_enc, w_enc)` from initial GT pose.
  - `compute_metrics(...)` — Computes all 6 evaluation metrics.
  - `point_to_polyline_distances(xy, polyline)` — Vectorized lateral row deviation calculation.
  - `compute_route_completion_pct(xy, waypoints, goal_tol)` — Sequential waypoint completion percentage.
  - `plot_run_comparison(...)`, `plot_aggregate_bars(...)` — Saves publication-ready figures.
- **CLI Arguments:**
  - `--csv-dir` (Path, default `~/orchard_data/processed_csv`)
  - `--waypoints` (Path, default `orchard_loop_waypoints.csv`)
  - `--model-path` (Path, default `~/orchard_data/models/slip_model.pt`)
  - `--out-dir` (Path, default `~/orchard_data/eval`)
  - `--split` (str, default `test`): `test`, `val`, `train`, or `all`.
  - `--goal-tol` (float, default `0.75`): Waypoint reach radius (m) for Route Completion %.
- **Example Command:**
  ```bash
  python3 scripts/evaluate_baselines.py --split test --out-dir ~/orchard_data/eval
  ```

---

## 10. `scripts/check_bag.py`

- **Purpose & Role:** Standalone strict ROS 2 MCAP bag validator (also imported by `run_experiment.py` and `mcap_to_csv.py`). Fails loudly with exit code `1` if `metadata.yaml` or `.mcap` is missing/empty, `message_count == 0`, `duration < min_duration`, or any of the 6 required topics (`/clock`, `/model/a200_0000/robot/pose`, `/a200_0000/sensors/imu_0/data`, `/a200_0000/platform/odom`, `/a200_0000/platform/joint_states`, `/a200_0000/cmd_vel`) has `0` messages.
- **Inputs:**
  - Rosbag2 directory path (containing `metadata.yaml` and `*.mcap`).
- **Outputs:**
  - Formatted per-topic PASS/FAIL summary (or `--json` report) and exit code `0` (valid) / `1` (invalid).
- **Key Functions:**
  - `validate_bag(bag_dir, required_topics, min_duration_sec)` — Parses `metadata.yaml`, checks `.mcap` file sizes, verifies duration, total messages, and all required topic counts.
- **CLI Arguments:**
  - `bag_dir` (Path, positional): Path to the rosbag2 directory.
  - `--min-duration` (float, default `0.1`): Minimum required duration in seconds.
  - `--json` (flag): Print structured JSON report.
- **Example Command:**
  ```bash
  python3 scripts/check_bag.py ~/orchard_data/raw_bags/run_01_high_slow_mu090_v030
  ```
