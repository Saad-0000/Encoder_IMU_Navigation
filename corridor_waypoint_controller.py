import argparse
import csv
import math
from dataclasses import dataclass
import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray, PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry


@dataclass
class Waypoint:
    wp_id: int
    corridor_id: int
    x: float
    y: float
    yaw: float


def normalize_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(w: float, x: float, y: float, z: float) -> float:
    """Extract planar yaw (rad) from quaternion (w, x, y, z)."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def load_waypoints_csv(csv_path: str) -> list[Waypoint]:
    waypoints: list[Waypoint] = []
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            waypoints.append(
                Waypoint(
                    wp_id=int(row["wp_id"]) if row.get("wp_id") not in (None, "") else idx,
                    corridor_id=int(row["corridor_id"]) if row.get("corridor_id") not in (None, "") else 1,
                    x=float(row["x"]),
                    y=float(row["y"]),
                    yaw=float(row["yaw"]) if row.get("yaw") not in (None, "") else 0.0,
                )
            )
    if not waypoints:
        raise ValueError(f"No waypoints found in '{csv_path}'.")
    return waypoints


def point_to_polyline_distance(px: float, py: float, waypoints: list[Waypoint]) -> float:
    """Compute the minimum Euclidean distance from (px, py) to the waypoint polyline."""
    if len(waypoints) == 1:
        return math.hypot(px - waypoints[0].x, py - waypoints[0].y)

    min_dist = float("inf")
    for i in range(len(waypoints) - 1):
        ax, ay = waypoints[i].x, waypoints[i].y
        bx, by = waypoints[i + 1].x, waypoints[i + 1].y
        abx, aby = bx - ax, by - ay
        ab_len_sq = abx * abx + aby * aby
        if ab_len_sq < 1e-12:
            d = math.hypot(px - ax, py - ay)
        else:
            t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
            t = max(0.0, min(1.0, t))
            cx, cy = ax + t * abx, ay + t * aby
            d = math.hypot(px - cx, py - cy)
        if d < min_dist:
            min_dist = d
    return min_dist


def compute_corridor_strip(
    waypoints: list[Waypoint], half_width: float
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute left and right offset boundary curves at +/- half_width around the waypoint path."""
    if len(waypoints) < 2:
        return [], [], [], []

    left_x, left_y = [], []
    right_x, right_y = [], []
    n = len(waypoints)

    for i, wp in enumerate(waypoints):
        if i == 0:
            tx = waypoints[1].x - wp.x
            ty = waypoints[1].y - wp.y
        elif i == n - 1:
            tx = wp.x - waypoints[n - 2].x
            ty = wp.y - waypoints[n - 2].y
        else:
            tx = waypoints[i + 1].x - waypoints[i - 1].x
            ty = waypoints[i + 1].y - waypoints[i - 1].y

        norm = math.hypot(tx, ty)
        if norm < 1e-9:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = -ty / norm, tx / norm  # Unit normal perpendicular to path

        left_x.append(wp.x + half_width * nx)
        left_y.append(wp.y + half_width * ny)
        right_x.append(wp.x - half_width * nx)
        right_y.append(wp.y - half_width * ny)

    return left_x, left_y, right_x, right_y


class CorridorWaypointController(Node):
    def __init__(self, default_drift_threshold: float = 0.4) -> None:
        super().__init__("corridor_waypoint_controller")

        # Runtime-configurable ROS 2 parameters
        self.declare_parameter("csv_path", "waypoints.csv")
        self.declare_parameter("odom_topic", "/a200_0000/platform/odom")
        self.declare_parameter("compare_odom_topic", "")
        self.declare_parameter("gt_pose_topic", "/model/a200_0000/robot/pose")
        self.declare_parameter("gt_pose_type", "pose_array")  # "pose_array" or "pose_stamped"
        self.declare_parameter("gt_pose_index", 5)           # Index 5 in poses array for Husky world pose
        self.declare_parameter("cmd_vel_topic", "/a200_0000/cmd_vel")
        self.declare_parameter("use_stamped_cmd_vel", True)
        self.declare_parameter("base_frame_id", "a200_0000/base_link")
        self.declare_parameter("origin_x", 0.0)
        self.declare_parameter("origin_y", -1.5)
        self.declare_parameter("drift_threshold", float(default_drift_threshold))
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("lookahead_dist", 1.8)
        self.declare_parameter("goal_tolerance", 0.5)
        self.declare_parameter("final_goal_tolerance", 0.25)
        self.declare_parameter("final_yaw_tolerance", 0.08)

        # Linear and angular velocity limits (m/s and rad/s)
        self.declare_parameter("min_linear_vel", 0.12)
        self.declare_parameter("max_linear_vel", 0.65)
        self.declare_parameter("min_angular_vel", 0.0)
        self.declare_parameter("max_angular_vel", 0.75)

        self.declare_parameter("kp_heading", 1.6)
        self.declare_parameter("kp_final_yaw", 1.2)

        # Live plot settings
        self.declare_parameter("enable_live_plot", True)
        self.declare_parameter("plot_rate_hz", 5.0)

        csv_path = self.get_parameter("csv_path").get_parameter_value().string_value
        self.odom_topic = self.get_parameter("odom_topic").get_parameter_value().string_value
        self.compare_odom_topic = self.get_parameter("compare_odom_topic").get_parameter_value().string_value
        self.gt_pose_topic = self.get_parameter("gt_pose_topic").get_parameter_value().string_value
        self.gt_pose_type = self.get_parameter("gt_pose_type").get_parameter_value().string_value.lower()
        self.gt_pose_index = self.get_parameter("gt_pose_index").get_parameter_value().integer_value
        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").get_parameter_value().string_value
        self.use_stamped = self.get_parameter("use_stamped_cmd_vel").get_parameter_value().bool_value
        self.base_frame_id = self.get_parameter("base_frame_id").get_parameter_value().string_value
        self.origin_x = self.get_parameter("origin_x").get_parameter_value().double_value
        self.origin_y = self.get_parameter("origin_y").get_parameter_value().double_value
        self.drift_threshold = self.get_parameter("drift_threshold").get_parameter_value().double_value
        rate_hz = self.get_parameter("control_rate_hz").get_parameter_value().double_value

        self.lookahead_dist = self.get_parameter("lookahead_dist").get_parameter_value().double_value
        self.goal_tol = self.get_parameter("goal_tolerance").get_parameter_value().double_value
        self.final_goal_tol = self.get_parameter("final_goal_tolerance").get_parameter_value().double_value
        self.final_yaw_tol = self.get_parameter("final_yaw_tolerance").get_parameter_value().double_value

        self.min_v = self.get_parameter("min_linear_vel").get_parameter_value().double_value
        self.max_v = self.get_parameter("max_linear_vel").get_parameter_value().double_value
        self.min_w = self.get_parameter("min_angular_vel").get_parameter_value().double_value
        self.max_w = self.get_parameter("max_angular_vel").get_parameter_value().double_value

        if self.min_v < 0.0 or self.max_v < self.min_v:
            raise ValueError(f"Invalid linear velocity limits: min={self.min_v}, max={self.max_v}")
        if self.min_w < 0.0 or self.max_w < self.min_w:
            raise ValueError(f"Invalid angular velocity limits: min={self.min_w}, max={self.max_w}")

        self.kp_heading = self.get_parameter("kp_heading").get_parameter_value().double_value
        self.kp_final_yaw = self.get_parameter("kp_final_yaw").get_parameter_value().double_value

        self.enable_live_plot = self.get_parameter("enable_live_plot").get_parameter_value().bool_value
        plot_rate_hz = self.get_parameter("plot_rate_hz").get_parameter_value().double_value

        self.waypoints = load_waypoints_csv(csv_path)
        self.current_idx = 0
        self.finished = False

        # Odometry state (shifted to waypoint frame)
        self.has_odom = False
        self.odom_x = self.origin_x
        self.odom_y = self.origin_y
        self.odom_yaw = 0.0

        # Ground-truth state
        self.has_gt = False
        self.gt_x = self.origin_x
        self.gt_y = self.origin_y
        self.gt_yaw = 0.0

        # Active state used by the controller
        self.x = self.origin_x
        self.y = self.origin_y
        self.yaw = 0.0
        self.using_gt = False
        self.current_drift = 0.0  # Distance from GT to waypoint trajectory

        # Trajectory histories for plotting
        self.odom_x_hist: list[float] = []
        self.odom_y_hist: list[float] = []
        self.compare_x_hist: list[float] = []
        self.compare_y_hist: list[float] = []
        self.gt_x_hist: list[float] = []
        self.gt_y_hist: list[float] = []

        self.odom_sub = self.create_subscription(Odometry, self.odom_topic, self._odom_cb, 20)
        self.compare_odom_sub = (
            self.create_subscription(Odometry, self.compare_odom_topic, self._compare_odom_cb, 20)
            if self.compare_odom_topic
            else None
        )

        if self.gt_pose_type == "pose_stamped":
            self.gt_sub = self.create_subscription(PoseStamped, self.gt_pose_topic, self._gt_pose_stamped_cb, 20)
        else:
            self.gt_sub = self.create_subscription(PoseArray, self.gt_pose_topic, self._gt_pose_array_cb, 20)

        if self.use_stamped:
            self.cmd_pub = self.create_publisher(TwistStamped, self.cmd_vel_topic, 10)
        else:
            self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        self.timer = self.create_timer(1.0 / max(rate_hz, 1.0), self._control_step)

        # Initialize dynamic matplotlib figure
        self.fig = None
        self.ax = None
        self.odom_line = None
        self.compare_line = None
        self.gt_line = None
        self.odom_pt = None
        self.compare_pt = None
        self.gt_pt = None
        self.active_wp_pt = None

        if self.enable_live_plot:
            self._init_plot()
            self.plot_timer = self.create_timer(1.0 / max(plot_rate_hz, 0.5), self._update_plot)

        self.get_logger().info(
            f"Loaded {len(self.waypoints)} waypoints from '{csv_path}' | "
            f"origin=({self.origin_x:.2f}, {self.origin_y:.2f}) | "
            f"gt_path_drift_threshold={self.drift_threshold:.2f} m | "
            f"v_lim=[{self.min_v:.2f}, {self.max_v:.2f}] m/s | "
            f"w_lim=[{self.min_w:.2f}, {self.max_w:.2f}] rad/s."
        )

    def _init_plot(self) -> None:
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(9, 5.5))
        wp_x = [wp.x for wp in self.waypoints]
        wp_y = [wp.y for wp in self.waypoints]

        # Draw shaded strip (+/- drift_threshold) only for reasonable thresholds so large
        # thresholds (e.g. 100 m to disable GT fallback) don't zoom the axes out.
        if 0.0 < self.drift_threshold <= 5.0:
            lx, ly, rx, ry = compute_corridor_strip(self.waypoints, self.drift_threshold)
            if lx:
                poly_x = lx + list(reversed(rx))
                poly_y = ly + list(reversed(ry))
                self.ax.fill(
                    poly_x,
                    poly_y,
                    color="lightgreen",
                    alpha=0.25,
                    zorder=1,
                    label=f"Odom Zone (±{self.drift_threshold:.2f} m)",
                )
                self.ax.plot(lx, ly, ":", color="forestgreen", linewidth=1.0, alpha=0.8, zorder=2)
                self.ax.plot(rx, ry, ":", color="forestgreen", linewidth=1.0, alpha=0.8, zorder=2)

        self.ax.plot(wp_x, wp_y, "--", color="tab:green", linewidth=1.5, zorder=2, label="Corridor Path")
        self.ax.scatter(wp_x, wp_y, c="limegreen", s=55, zorder=3, label="Waypoints")
        for wp in self.waypoints:
            self.ax.annotate(
                f"{wp.wp_id}",
                (wp.x, wp.y),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color="darkgreen",
            )

        odom_label = "AI Slip-EKF" if self.compare_odom_topic else ("EKF Odom" if "ekf" in self.odom_topic.lower() else "Odom")
        (self.odom_line,) = self.ax.plot([], [], "-", color="tab:blue", linewidth=2.0, zorder=4, label=odom_label)
        if self.compare_odom_topic:
            (self.compare_line,) = self.ax.plot([], [], "--", color="tab:red", linewidth=2.0, zorder=4, label="Standard EKF")
            (self.compare_pt,) = self.ax.plot([], [], "^", color="crimson", markersize=7, zorder=5)
        (self.gt_line,) = self.ax.plot([], [], "-", color="tab:orange", linewidth=2.0, zorder=4, label="Ground Truth")
        (self.odom_pt,) = self.ax.plot([], [], "o", color="royalblue", markersize=7, zorder=5)
        (self.gt_pt,) = self.ax.plot([], [], "s", color="darkorange", markersize=7, zorder=5)
        (self.active_wp_pt,) = self.ax.plot(
            [wp_x[0]], [wp_y[0]], "o", markerfacecolor="none", markeredgecolor="red", markersize=12, zorder=6, label="Target WP"
        )

        self.ax.set_title("Orchard Traversal: Waypoints vs. Odom vs. Ground Truth")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.grid(True, linestyle=":", alpha=0.6)
        self.ax.axis("equal")
        self.ax.legend(loc="best")
        self.fig.tight_layout()
        self.fig.canvas.draw()
        plt.pause(0.001)

    def _update_plot(self) -> None:
        if not self.enable_live_plot or self.fig is None or self.ax is None:
            return
        if not plt.fignum_exists(self.fig.number):
            self.enable_live_plot = False
            return

        if self.odom_x_hist:
            self.odom_line.set_data(self.odom_x_hist, self.odom_y_hist)
            self.odom_pt.set_data([self.odom_x_hist[-1]], [self.odom_y_hist[-1]])

        if self.compare_line is not None and self.compare_x_hist:
            self.compare_line.set_data(self.compare_x_hist, self.compare_y_hist)
            self.compare_pt.set_data([self.compare_x_hist[-1]], [self.compare_y_hist[-1]])

        if self.gt_x_hist:
            self.gt_line.set_data(self.gt_x_hist, self.gt_y_hist)
            self.gt_pt.set_data([self.gt_x_hist[-1]], [self.gt_y_hist[-1]])

        cur_wp = self.waypoints[min(self.current_idx, len(self.waypoints) - 1)]
        self.active_wp_pt.set_data([cur_wp.x], [cur_wp.y])

        if self.compare_odom_topic and self.gt_x_hist and self.odom_x_hist and self.compare_x_hist:
            ai_err = math.hypot(self.odom_x_hist[-1] - self.gt_x_hist[-1], self.odom_y_hist[-1] - self.gt_y_hist[-1])
            std_err = math.hypot(self.compare_x_hist[-1] - self.gt_x_hist[-1], self.compare_y_hist[-1] - self.gt_y_hist[-1])
            self.ax.set_title(
                f"Live Global Comparison | AI Slip-EKF Err: {ai_err:.2f} m | Standard EKF Err: {std_err:.2f} m"
            )
        else:
            source_label = "GROUND TRUTH" if self.using_gt else "ODOM"
            self.ax.set_title(
                f"Orchard Traversal | GT-to-Path Drift: {self.current_drift:.2f} m "
                f"(Thresh: {self.drift_threshold:.2f} m) | Feedback: {source_label}"
            )

        self.ax.relim()
        self.ax.autoscale_view()
        self.ax.axis("equal")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def _odom_cb(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self.odom_x = self.origin_x + float(pos.x)
        self.odom_y = self.origin_y + float(pos.y)
        self.odom_yaw = yaw_from_quaternion(float(ori.w), float(ori.x), float(ori.y), float(ori.z))
        self.has_odom = True

        self.odom_x_hist.append(self.odom_x)
        self.odom_y_hist.append(self.odom_y)

    def _compare_odom_cb(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        self.compare_x_hist.append(self.origin_x + float(pos.x))
        self.compare_y_hist.append(self.origin_y + float(pos.y))

    def _gt_pose_array_cb(self, msg: PoseArray) -> None:
        if len(msg.poses) > self.gt_pose_index:
            pose = msg.poses[self.gt_pose_index]
            self.gt_x = float(pose.position.x)
            self.gt_y = float(pose.position.y)
            self.gt_yaw = yaw_from_quaternion(
                float(pose.orientation.w),
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
            )
            self.has_gt = True
            self.gt_x_hist.append(self.gt_x)
            self.gt_y_hist.append(self.gt_y)

    def _gt_pose_stamped_cb(self, msg: PoseStamped) -> None:
        pose = msg.pose
        self.gt_x = float(pose.position.x)
        self.gt_y = float(pose.position.y)
        self.gt_yaw = yaw_from_quaternion(
            float(pose.orientation.w),
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
        )
        self.has_gt = True
        self.gt_x_hist.append(self.gt_x)
        self.gt_y_hist.append(self.gt_y)

    def _update_active_pose(self) -> bool:
        """Select odometry or ground truth based on GT distance to the waypoint path."""
        if not self.has_odom and not self.has_gt:
            return False

        if self.has_gt:
            self.current_drift = point_to_polyline_distance(self.gt_x, self.gt_y, self.waypoints)
            use_gt_now = (self.current_drift > self.drift_threshold) or (not self.has_odom)

            if use_gt_now and not self.using_gt:
                self.get_logger().warn(
                    f"GT-to-path drift ({self.current_drift:.2f} m) > {self.drift_threshold:.2f} m. "
                    "Switching controller feedback to GROUND TRUTH."
                )
            elif not use_gt_now and self.using_gt:
                self.get_logger().info(
                    f"GT-to-path drift ({self.current_drift:.2f} m) <= {self.drift_threshold:.2f} m. "
                    "Switching controller feedback back to ODOM."
                )

            self.using_gt = use_gt_now
        else:
            self.using_gt = False

        if self.using_gt:
            self.x, self.y, self.yaw = self.gt_x, self.gt_y, self.gt_yaw
        else:
            self.x, self.y, self.yaw = self.odom_x, self.odom_y, self.odom_yaw
        return True

    def _clamp_angular(self, wz: float) -> float:
        """Clamp angular velocity magnitude to [min_w, max_w] when non-zero."""
        if abs(wz) < 1e-6:
            return 0.0
        sign = 1.0 if wz > 0.0 else -1.0
        mag = max(self.min_w, min(self.max_w, abs(wz)))
        return sign * mag

    def _publish_cmd(self, vx: float, wz: float) -> None:
        if self.finished:
            vx_clamped = 0.0
            wz_clamped = 0.0
        else:
            vx_val = float(vx)
            vx_clamped = 0.0 if abs(vx_val) < 1e-6 else max(self.min_v, min(self.max_v, vx_val))
            wz_clamped = self._clamp_angular(float(wz))

        if self.use_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.base_frame_id
            msg.twist.linear.x = vx_clamped
            msg.twist.angular.z = wz_clamped
            self.cmd_pub.publish(msg)
        else:
            msg = Twist()
            msg.linear.x = vx_clamped
            msg.angular.z = wz_clamped
            self.cmd_pub.publish(msg)

    def _select_lookahead_point(self) -> tuple[float, float]:
        """Pick a point along the remaining waypoints near lookahead_dist."""
        for i in range(self.current_idx, len(self.waypoints)):
            wp = self.waypoints[i]
            d = math.hypot(wp.x - self.x, wp.y - self.y)
            if d >= self.lookahead_dist:
                return wp.x, wp.y
        last = self.waypoints[-1]
        return last.x, last.y

    def _advance_waypoint(self) -> None:
        """Advance current_idx monotonically using proximity or along-track progress.

        Prevents the controller from getting stuck on a skipped U-turn waypoint and
        circling back when lookahead cuts slightly inside a tight arc.
        """
        last_idx = len(self.waypoints) - 1
        while self.current_idx < last_idx:
            curr = self.waypoints[self.current_idx]
            dist_curr = math.hypot(curr.x - self.x, curr.y - self.y)
            if dist_curr <= self.goal_tol:
                self.get_logger().info(
                    f"Reached wp_id={curr.wp_id} at ({curr.x:.2f}, {curr.y:.2f}); advancing."
                )
                self.current_idx += 1
                continue

            # Check if robot has passed `curr` along the segment curr -> nxt
            nxt = self.waypoints[self.current_idx + 1]
            seg_x = nxt.x - curr.x
            seg_y = nxt.y - curr.y
            seg_len_sq = seg_x * seg_x + seg_y * seg_y
            dist_nxt = math.hypot(nxt.x - self.x, nxt.y - self.y)
            if seg_len_sq > 1e-9:
                proj = ((self.x - curr.x) * seg_x + (self.y - curr.y) * seg_y) / seg_len_sq
                if proj >= 1.0 and dist_nxt <= max(self.goal_tol * 2.5, 1.5):
                    self.get_logger().info(
                        f"Passed wp_id={curr.wp_id} along track; advancing to wp_id={nxt.wp_id}."
                    )
                    self.current_idx += 1
                    continue

            # Within a short forward window, advance if a subsequent waypoint is clearly closer
            window_end = min(last_idx, self.current_idx + 4)
            best_idx = self.current_idx
            best_dist = dist_curr
            for j in range(self.current_idx + 1, window_end):
                cand = self.waypoints[j]
                d_cand = math.hypot(cand.x - self.x, cand.y - self.y)
                if d_cand < best_dist and d_cand <= max(self.goal_tol * 2.0, 1.2):
                    best_dist = d_cand
                    best_idx = j
            if best_idx > self.current_idx:
                self.get_logger().info(
                    f"Advancing from wp_id={curr.wp_id} to closer ahead "
                    f"wp_id={self.waypoints[best_idx].wp_id} (d={best_dist:.2f} m)."
                )
                self.current_idx = best_idx
                continue

            break

    def _control_step(self) -> None:
        if not self._update_active_pose():
            return

        if self.finished:
            self._publish_cmd(0.0, 0.0)
            return

        self._advance_waypoint()

        target_wp = self.waypoints[self.current_idx]
        dist_to_current = math.hypot(target_wp.x - self.x, target_wp.y - self.y)
        is_last_wp = self.current_idx == len(self.waypoints) - 1

        if is_last_wp:
            dist_final = math.hypot(target_wp.x - self.x, target_wp.y - self.y)
            yaw_err_final = normalize_angle(target_wp.yaw - self.yaw)
            if dist_final <= self.final_goal_tol and abs(yaw_err_final) <= self.final_yaw_tol:
                self.finished = True
                self._publish_cmd(0.0, 0.0)
                self.get_logger().info(
                    f"Completed corridor at final wp_id={target_wp.wp_id} "
                    f"({self.x:.2f}, {self.y:.2f}, yaw={self.yaw:.2f}). Stopping."
                )
                return

            if dist_final <= self.final_goal_tol:
                wz = self.kp_final_yaw * yaw_err_final
                self._publish_cmd(0.0, wz)
                return

        lx, ly = self._select_lookahead_point()
        desired_heading = math.atan2(ly - self.y, lx - self.x)
        heading_err = normalize_angle(desired_heading - self.yaw)

        if abs(heading_err) > 1.3:
            wz = self.kp_heading * heading_err
            self._publish_cmd(0.0, wz)
            return

        turn_scale = max(0.25, 1.0 - 0.65 * min(1.0, abs(heading_err) / 1.0))
        vx = self.max_v * turn_scale
        if is_last_wp and dist_to_current < 1.5:
            vx = vx * (dist_to_current / 1.5)

        effective_ld = max(0.6, math.hypot(lx - self.x, ly - self.y))
        wz_pp = vx * (2.0 * math.sin(heading_err) / effective_ld)
        wz_pd = self.kp_heading * heading_err
        wz = 0.6 * wz_pp + 0.4 * wz_pd

        self._publish_cmd(vx, wz)


def main() -> None:
    parser = argparse.ArgumentParser(description="Corridor waypoint controller with GT-to-path drift fallback.")
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=0.4,
        help="Max allowed distance (m) from ground truth to the waypoint path before switching to GT.",
    )
    cli_args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = CorridorWaypointController(default_drift_threshold=cli_args.drift_threshold)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finished = True
        node._publish_cmd(0.0, 0.0)
        if node.fig is not None:
            plt.ioff()
            plt.close(node.fig)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
