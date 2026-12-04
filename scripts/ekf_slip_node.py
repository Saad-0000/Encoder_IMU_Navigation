#!/usr/bin/env python3
"""5-State Slip-Corrected Extended Kalman Filter (Offline Replay + Live ROS 2 Node).

State vector (5D):
    x_k = [x_k, y_k, psi_k, v_k, w_k]^T

Measurement vector (3D):
    z_k = [v_meas_k, w_enc_k, w_imu_k]^T

When `--use-slip-correction` is enabled:
    - Maintains a causal sliding window of length W of onboard features
      [v_enc, w_enc, cmd_vx, cmd_wz, imu_ax, imu_ay, imu_wz].
    - Applies near-zero-speed gating (|v_enc| <= 0.05 and |cmd_vx| <= 0.05 -> e_v_hat = 0).
    - Corrects encoder forward speed before the EKF update:
          v_corr_k = v_enc_k - e_v_hat_k
          z_corr_k = [v_corr_k, w_enc_k, w_imu_k]^T

Modes:
    --mode offline : Replay a synchronized CSV (or MCAP bag) and export EKF trajectory CSV.
    --mode ros2    : Run as a live ROS 2 node publishing `nav_msgs/msg/Odometry` to
                     `/a200_0000/ekf/odom`.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    """Return (x, y, z, w) planar quaternion from yaw angle (rad)."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


class RollPitchTiltCompensator:
    """Complementary filter estimating roll (phi) & pitch (theta) from 6-axis IMU
    to project body-frame angular rates (wx, wy, wz) into world-frame yaw rate.
    """

    def __init__(self, alpha: float = 0.98) -> None:
        self.alpha = float(alpha)
        self.roll = 0.0
        self.pitch = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.roll = 0.0
        self.pitch = 0.0
        self.initialized = False

    def update_and_project_yaw_rate(
        self,
        ax: float,
        ay: float,
        az: float,
        wx: float,
        wy: float,
        wz: float,
        dt: float,
    ) -> float:
        """Update roll/pitch estimate and return tilt-compensated world yaw rate (rad/s)."""
        phi_acc = math.atan2(ay, az)
        theta_acc = math.atan2(-ax, math.hypot(ay, az))

        if not self.initialized or dt <= 0.0:
            self.roll = phi_acc
            self.pitch = theta_acc
            self.initialized = True
        else:
            sp, cp = math.sin(self.roll), math.cos(self.roll)
            ct = max(0.1, math.cos(self.pitch))
            tt = math.sin(self.pitch) / ct
            phi_dot = wx + sp * tt * wy + cp * tt * wz
            theta_dot = cp * wy - sp * wz
            self.roll = self.alpha * (self.roll + phi_dot * dt) + (1.0 - self.alpha) * phi_acc
            self.pitch = self.alpha * (self.pitch + theta_dot * dt) + (1.0 - self.alpha) * theta_acc

        ct_now = max(0.1, math.cos(self.pitch))
        return (math.sin(self.roll) * wy + math.cos(self.roll) * wz) / ct_now


class NeuralSlipPredictor:
    """Wrapper around a trained PyTorch checkpoint (`slip_model.pt`) with sliding window buffer."""

    def __init__(self, model_path: Path, speed_gate_mps: float = 0.05) -> None:
        import torch
        from train_slip_model import build_model

        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.window_size = int(ckpt["window_size"])
        self.in_features = int(ckpt["in_features"])
        self.out_dim = int(ckpt.get("out_dim", 1))
        self.mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        self.std = np.maximum(np.asarray(ckpt["scaler_std"], dtype=np.float32), 1e-6)
        self.speed_gate_mps = float(speed_gate_mps)

        self.model = build_model(
            arch=ckpt["arch"],
            in_features=self.in_features,
            hidden_dim=int(ckpt.get("hidden_dim", 64)),
            dropout=float(ckpt.get("dropout", 0.15)),
            out_dim=self.out_dim,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self._torch = torch
        self.buffer: deque[np.ndarray] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self.buffer.clear()

    def push_and_predict(
        self,
        v_enc: float,
        w_enc: float,
        cmd_vx: float,
        cmd_wz: float,
        imu_ax: float,
        imu_ay: float,
        imu_wz: float,
    ) -> tuple[float, float]:
        """Append current feature vector and return predicted (e_v_hat, vy_hat) in m/s."""
        feat = np.array(
            [v_enc, w_enc, cmd_vx, cmd_wz, imu_ax, imu_ay, imu_wz],
            dtype=np.float32,
        )
        self.buffer.append(feat)

        # Near-zero-speed gate & warm-up gate
        if abs(v_enc) <= self.speed_gate_mps and abs(cmd_vx) <= self.speed_gate_mps:
            return 0.0, 0.0
        if len(self.buffer) < self.window_size:
            return 0.0, 0.0

        window = np.stack(self.buffer, axis=0)  # (W, F)
        norm_window = (window - self.mean[None, :]) / self.std[None, :]
        x_tensor = self._torch.from_numpy(norm_window[None, :, :])
        with self._torch.no_grad():
            pred = self.model(x_tensor)
        if self.out_dim == 1:
            return float(pred.item()), 0.0
        vals = pred.squeeze(0).cpu().numpy()
        return float(vals[0]), float(vals[1])


class SlipCorrectedEKF:
    """6-state [x, y, psi, vx, vy, w] Extended Kalman Filter with analytic Jacobians."""

    def __init__(
        self,
        x0: np.ndarray | None = None,
        P0_diag: tuple[float, ...] = (1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2),
        Q_diag: tuple[float, ...] = (1e-4, 1e-4, 1e-4, 2.5e-2, 2.5e-2, 2.5e-2),
        # R_diag: [vx_meas, vy_meas, w_enc, w_imu] — w_enc heavily de-weighted so skid-steer
        # yaw-rate slip does not corrupt heading; IMU gyro dominates yaw rate.
        R_diag: tuple[float, ...] = (1.5e-2, 2.0e-2, 4.0, 4.0e-3),
    ) -> None:
        self.x = np.zeros(6, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        self.x[2] = wrap_angle(float(self.x[2]))
        self.P = np.diag(np.asarray(P0_diag, dtype=np.float64))
        self.Q = np.diag(np.asarray(Q_diag, dtype=np.float64))
        self.R = np.diag(np.asarray(R_diag, dtype=np.float64))

        # Constant linear measurement Jacobian H (4x6): [x, y, psi, vx, vy, w] -> [vx, vy, w_enc, w_imu]
        self.H = np.array(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._I6 = np.eye(6, dtype=np.float64)

    def predict(self, dt: float, q_scale: float = 1.0) -> np.ndarray:
        """EKF time update using 2D body-velocity kinematics (vx, vy) and analytic Jacobian F_k."""
        x, y, psi, vx, vy, w = self.x
        cos_p = math.cos(psi)
        sin_p = math.sin(psi)

        # Nonlinear state transition f(x, dt)
        self.x[0] = x + (vx * cos_p - vy * sin_p) * dt
        self.x[1] = y + (vx * sin_p + vy * cos_p) * dt
        self.x[2] = wrap_angle(psi + w * dt)
        self.x[3] = vx
        self.x[4] = vy
        self.x[5] = w

        # Analytic Jacobian F_k = df/dx
        F = np.array(
            [
                [1.0, 0.0, (-vx * sin_p - vy * cos_p) * dt, cos_p * dt, -sin_p * dt, 0.0],
                [0.0, 1.0, ( vx * cos_p - vy * sin_p) * dt, sin_p * dt,  cos_p * dt, 0.0],
                [0.0, 0.0,  1.0,                            0.0,         0.0,        dt ],
                [0.0, 0.0,  0.0,                            1.0,         0.0,        0.0],
                [0.0, 0.0,  0.0,                            0.0,         1.0,        0.0],
                [0.0, 0.0,  0.0,                            0.0,         0.0,        1.0],
            ],
            dtype=np.float64,
        )

        self.P = F @ self.P @ F.T + (q_scale * self.Q)
        return self.x.copy()

    def update(
        self,
        v_meas: float,
        w_enc: float,
        w_imu: float,
        vy_meas: float = 0.0,
        r_scale: float = 1.0,
    ) -> np.ndarray:
        """EKF measurement update with Joseph-form covariance stabilization."""
        z = np.array([v_meas, vy_meas, w_enc, w_imu], dtype=np.float64)
        R_eff = r_scale * self.R

        y_innov = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R_eff
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y_innov)
        self.x[2] = wrap_angle(float(self.x[2]))

        # Joseph form preserves symmetry and positive semi-definiteness
        I_KH = self._I6 - (K @ self.H)
        self.P = I_KH @ self.P @ I_KH.T + K @ R_eff @ K.T
        return self.x.copy()


def run_ekf_on_series(
    data: dict[str, np.ndarray],
    use_slip_correction: bool = False,
    predictor: NeuralSlipPredictor | None = None,
) -> dict[str, np.ndarray]:
    """Run Standard or Slip-Corrected EKF offline on a synchronized run dictionary."""
    n = len(data["t_sec"])
    if use_slip_correction and predictor is None:
        raise ValueError("use_slip_correction=True requires a loaded NeuralSlipPredictor.")
    if predictor is not None:
        predictor.reset()

    tilt_comp = RollPitchTiltCompensator(alpha=0.98)
    w_imu_0 = tilt_comp.update_and_project_yaw_rate(
        ax=float(data["imu_ax"][0]),
        ay=float(data["imu_ay"][0]),
        az=float(data["imu_az"][0]),
        wx=float(data["imu_wx"][0]),
        wy=float(data["imu_wy"][0]),
        wz=float(data["imu_wz"][0]),
        dt=0.0,
    )
    x0 = np.array(
        [
            float(data["gt_x"][0]),
            float(data["gt_y"][0]),
            float(data["gt_yaw"][0]),
            float(data["v_enc"][0]),
            0.0,
            w_imu_0,
        ],
        dtype=np.float64,
    )
    ekf = SlipCorrectedEKF(x0=x0)

    est = np.zeros((n, 6), dtype=np.float64)
    e_v_hat_arr = np.zeros(n, dtype=np.float64)
    vy_hat_arr = np.zeros(n, dtype=np.float64)
    v_corr_arr = np.zeros(n, dtype=np.float64)

    est[0] = ekf.x
    v_corr_arr[0] = float(data["v_enc"][0])

    for k in range(n):
        v_enc = float(data["v_enc"][k])
        w_enc = float(data["w_enc"][k])
        cmd_vx = float(data["cmd_vx"][k])
        cmd_wz = float(data["cmd_wz"][k])
        imu_ax = float(data["imu_ax"][k])
        imu_ay = float(data["imu_ay"][k])
        imu_az = float(data["imu_az"][k])
        imu_wx = float(data["imu_wx"][k])
        imu_wy = float(data["imu_wy"][k])
        imu_wz = float(data["imu_wz"][k])

        e_v_hat, vy_hat = 0.0, 0.0
        if use_slip_correction and predictor is not None:
            e_v_hat, vy_hat = predictor.push_and_predict(
                v_enc=v_enc,
                w_enc=w_enc,
                cmd_vx=cmd_vx,
                cmd_wz=cmd_wz,
                imu_ax=imu_ax,
                imu_ay=imu_ay,
                imu_wz=imu_wz,
            )

        v_meas = v_enc - e_v_hat
        e_v_hat_arr[k] = e_v_hat
        vy_hat_arr[k] = vy_hat
        v_corr_arr[k] = v_meas

        if k > 0:
            dt = float(data["t_sec"][k] - data["t_sec"][k - 1])
            if dt <= 0.0:
                dt = float(data["dt_sec"][k]) if "dt_sec" in data else 0.05
            w_imu_world = tilt_comp.update_and_project_yaw_rate(
                ax=imu_ax, ay=imu_ay, az=imu_az,
                wx=imu_wx, wy=imu_wy, wz=imu_wz,
                dt=dt,
            )
            ekf.predict(dt)
            ekf.update(v_meas=v_meas, w_enc=w_enc, w_imu=w_imu_world, vy_meas=vy_hat)
            est[k] = ekf.x

    return {
        "t_sec": data["t_sec"],
        "ekf_x": est[:, 0],
        "ekf_y": est[:, 1],
        "ekf_yaw": est[:, 2],
        "ekf_v": est[:, 3],
        "ekf_vy": est[:, 4],
        "ekf_w": est[:, 5],
        "e_v_hat": e_v_hat_arr,
        "vy_hat": vy_hat_arr,
        "v_corr": v_corr_arr,
    }


def load_synchronized_csv(csv_path: Path) -> dict[str, np.ndarray]:
    """Load numeric columns from a synchronized 20 Hz run CSV."""
    numeric_cols = [
        "t_sec", "dt_sec", "cmd_vx", "cmd_wz", "v_enc", "w_enc",
        "imu_ax", "imu_ay", "imu_az", "imu_wx", "imu_wy", "imu_wz",
        "gt_x", "gt_y", "gt_yaw", "gt_vx", "gt_vy", "gt_wz", "e_v", "is_moving",
    ]
    cols: dict[str, list[float]] = {c: [] for c in numeric_cols}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for c in numeric_cols:
                cols[c].append(float(row[c]))
    return {c: np.asarray(v, dtype=np.float64) for c, v in cols.items()}


def save_ekf_csv(result: dict[str, np.ndarray], out_csv: Path) -> None:
    """Save offline EKF trajectory estimates to CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["t_sec", "ekf_x", "ekf_y", "ekf_yaw", "ekf_v", "ekf_vy", "ekf_w", "e_v_hat", "vy_hat", "v_corr"]
    n = len(result["t_sec"])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for i in range(n):
            writer.writerow([f"{result[k][i]:.6f}" for k in fields])


def run_ros2_node(args: argparse.Namespace) -> None:
    """Launch live ROS 2 node publishing Slip-Corrected EKF odometry to `/a200_0000/ekf/odom`."""
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu

    class EKFRos2Node(Node):
        def __init__(self) -> None:
            super().__init__("ekf_slip_node")
            self.declare_parameter("use_slip_correction", args.use_slip_correction)
            self.declare_parameter("model_path", str(args.model_path) if args.model_path else "")
            self.declare_parameter("origin_x", args.origin_x)
            self.declare_parameter("origin_y", args.origin_y)
            self.declare_parameter("rate_hz", 20.0)
            self.declare_parameter("odom_topic", "/a200_0000/platform/odom")
            self.declare_parameter("imu_topic", "/a200_0000/sensors/imu_0/data")
            self.declare_parameter("cmd_vel_topic", "/a200_0000/cmd_vel")
            self.declare_parameter("output_topic", args.output_topic)

            self.use_slip = self.get_parameter("use_slip_correction").get_parameter_value().bool_value
            model_path_str = self.get_parameter("model_path").get_parameter_value().string_value
            origin_x = self.get_parameter("origin_x").get_parameter_value().double_value
            origin_y = self.get_parameter("origin_y").get_parameter_value().double_value
            rate_hz = self.get_parameter("rate_hz").get_parameter_value().double_value

            self.predictor = (
                NeuralSlipPredictor(Path(model_path_str).expanduser())
                if self.use_slip and model_path_str
                else None
            )
            if self.use_slip and self.predictor is None:
                raise RuntimeError("--use-slip-correction requires a valid --model-path.")

            self.ekf = SlipCorrectedEKF(x0=np.array([origin_x, origin_y, 0.0, 0.0, 0.0, 0.0]))
            self.tilt_comp = RollPitchTiltCompensator(alpha=0.98)
            self.last_time = self.get_clock().now()

            # Latest sensor readings
            self.v_enc = 0.0
            self.w_enc = 0.0
            self.imu_ax = 0.0
            self.imu_ay = 0.0
            self.imu_az = 9.81
            self.imu_wx = 0.0
            self.imu_wy = 0.0
            self.imu_wz = 0.0
            self.cmd_vx = 0.0
            self.cmd_wz = 0.0
            self.has_odom = False
            self.has_imu = False

            odom_topic = self.get_parameter("odom_topic").get_parameter_value().string_value
            imu_topic = self.get_parameter("imu_topic").get_parameter_value().string_value
            cmd_topic = self.get_parameter("cmd_vel_topic").get_parameter_value().string_value
            out_topic = self.get_parameter("output_topic").get_parameter_value().string_value

            self.create_subscription(Odometry, odom_topic, self._odom_cb, 20)
            self.create_subscription(Imu, imu_topic, self._imu_cb, 50)
            self.create_subscription(TwistStamped, cmd_topic, self._cmd_cb, 20)
            self.pub = self.create_publisher(Odometry, out_topic, 20)
            self.create_timer(1.0 / max(rate_hz, 1.0), self._step)

            mode_label = "SLIP-CORRECTED EKF" if self.use_slip else "STANDARD EKF"
            self.get_logger().info(f"Started {mode_label} -> publishing on {out_topic}")

        def _odom_cb(self, msg: Odometry) -> None:
            self.v_enc = float(msg.twist.twist.linear.x)
            self.w_enc = float(msg.twist.twist.angular.z)
            self.has_odom = True

        def _imu_cb(self, msg: Imu) -> None:
            self.imu_ax = float(msg.linear_acceleration.x)
            self.imu_ay = float(msg.linear_acceleration.y)
            self.imu_az = float(msg.linear_acceleration.z)
            self.imu_wx = float(msg.angular_velocity.x)
            self.imu_wy = float(msg.angular_velocity.y)
            self.imu_wz = float(msg.angular_velocity.z)
            self.has_imu = True

        def _cmd_cb(self, msg: TwistStamped) -> None:
            self.cmd_vx = float(msg.twist.linear.x)
            self.cmd_wz = float(msg.twist.angular.z)

        def _step(self) -> None:
            now = self.get_clock().now()
            dt = (now - self.last_time).nanoseconds * 1e-9
            self.last_time = now
            if not (self.has_odom and self.has_imu) or dt <= 0.0 or dt > 1.0:
                return

            e_v_hat, vy_hat = 0.0, 0.0
            if self.use_slip and self.predictor is not None:
                e_v_hat, vy_hat = self.predictor.push_and_predict(
                    v_enc=self.v_enc,
                    w_enc=self.w_enc,
                    cmd_vx=self.cmd_vx,
                    cmd_wz=self.cmd_wz,
                    imu_ax=self.imu_ax,
                    imu_ay=self.imu_ay,
                    imu_wz=self.imu_wz,
                )

            w_imu_world = self.tilt_comp.update_and_project_yaw_rate(
                ax=self.imu_ax, ay=self.imu_ay, az=self.imu_az,
                wx=self.imu_wx, wy=self.imu_wy, wz=self.imu_wz,
                dt=dt,
            )
            self.ekf.predict(dt)
            state = self.ekf.update(
                v_meas=self.v_enc - e_v_hat,
                w_enc=self.w_enc,
                w_imu=w_imu_world,
                vy_meas=vy_hat,
            )

            out = Odometry()
            out.header.stamp = now.to_msg()
            out.header.frame_id = "odom"
            out.child_frame_id = "a200_0000/base_link"
            out.pose.pose.position.x = float(state[0])
            out.pose.pose.position.y = float(state[1])
            qx, qy, qz, qw = quaternion_from_yaw(float(state[2]))
            out.pose.pose.orientation.x = qx
            out.pose.pose.orientation.y = qy
            out.pose.pose.orientation.z = qz
            out.pose.pose.orientation.w = qw
            out.twist.twist.linear.x = float(state[3])
            out.twist.twist.linear.y = float(state[4])
            out.twist.twist.angular.z = float(state[5])
            self.pub.publish(out)

    rclpy.init()
    node = EKFRos2Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-state Standard or Slip-Corrected EKF (offline CSV/MCAP replay or live ROS 2 node)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["offline", "ros2"],
        default="offline",
        help="Execution mode: 'offline' replay or live 'ros2' node (default: offline).",
    )
    parser.add_argument(
        "--use-slip-correction",
        action="store_true",
        help="Enable neural wheel-slip pre-update correction (default: Standard EKF).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("~/orchard_data/models/slip_model.pt").expanduser(),
        help="Path to trained slip_model.pt checkpoint (used when --use-slip-correction is set).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Synchronized 20 Hz input CSV for offline replay.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output CSV path for offline EKF trajectory.",
    )
    parser.add_argument("--origin-x", type=float, default=0.0, help="Initial X pose (m) for ROS 2 mode.")
    parser.add_argument("--origin-y", type=float, default=-1.5, help="Initial Y pose (m) for ROS 2 mode.")
    parser.add_argument(
        "--output-topic",
        type=str,
        default="/a200_0000/ekf/odom",
        help="Output Odometry topic for ROS 2 mode (default: /a200_0000/ekf/odom).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "ros2":
        run_ros2_node(args)
        return

    if args.input_csv is None:
        raise SystemExit("Error: --input-csv is required in --mode offline.")

    data = load_synchronized_csv(args.input_csv.expanduser())
    predictor = (
        NeuralSlipPredictor(args.model_path.expanduser())
        if args.use_slip_correction
        else None
    )
    result = run_ekf_on_series(
        data,
        use_slip_correction=args.use_slip_correction,
        predictor=predictor,
    )

    pos_err = np.hypot(result["ekf_x"] - data["gt_x"], result["ekf_y"] - data["gt_y"])
    pos_rmse = float(np.sqrt(np.mean(pos_err ** 2)))
    final_drift = float(pos_err[-1])
    mode_name = "Slip-Corrected EKF" if args.use_slip_correction else "Standard EKF"
    print(f"[{mode_name}] {args.input_csv.name} | Pos RMSE={pos_rmse:.3f} m | Final Drift={final_drift:.3f} m")

    if args.output_csv is not None:
        save_ekf_csv(result, args.output_csv.expanduser())
        print(f"[Saved] EKF trajectory -> {args.output_csv}")


if __name__ == "__main__":
    main()
