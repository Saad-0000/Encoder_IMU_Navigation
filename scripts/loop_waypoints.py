import argparse
import csv
import math
import xml.etree.ElementTree as ET
import numpy as np
from sklearn.cluster import DBSCAN

COLLADA_NS = {"collada": "http://www.collada.org/2005/11/COLLADASchema"}


def parse_dae_positions(
    dae_path: str,
    mesh_source_id: str = "Tree_lp_11_001-mesh-positions",
) -> np.ndarray:
    tree = ET.parse(dae_path)
    root = tree.getroot()

    pos_elem = root.find(
        f'.//collada:source[@id="{mesh_source_id}"]/collada:float_array',
        COLLADA_NS,
    )
    if pos_elem is None:
        pos_elem = root.find(f'.//*[@id="{mesh_source_id}"]//float_array')
    if pos_elem is None:
        pos_elem = root.find(".//collada:mesh/collada:source[1]/collada:float_array", COLLADA_NS)
    if pos_elem is None:
        pos_elem = root.find(".//mesh//source//float_array")

    if pos_elem is None or not pos_elem.text:
        raise ValueError(f"Could not find vertex float_array in {dae_path}")

    coords = np.fromstring(pos_elem.text.strip(), sep=" ", dtype=np.float64)
    if coords.size == 0 or coords.size % 3 != 0:
        raise ValueError(
            f"Invalid vertex coordinate count ({coords.size}) in {dae_path}."
        )

    return coords.reshape(-1, 3)


def transform_and_filter_points(
    points: np.ndarray,
    scale_factor: float = 0.00105,
    model_offset: tuple[float, float, float] = (-10.0, -10.0, 0.0),
    max_abs_coord: float = 500.0,
    z_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    pts = points * scale_factor
    pts[:, 0] += model_offset[0]
    pts[:, 1] += model_offset[1]
    pts[:, 2] += model_offset[2]

    mask = (np.abs(pts[:, 0]) <= max_abs_coord) & (np.abs(pts[:, 1]) <= max_abs_coord)
    if z_bounds is not None:
        z_min, z_max = z_bounds
        mask &= (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)

    filtered = pts[mask]
    if filtered.shape[0] == 0:
        raise ValueError(
            f"0 points remained out of {points.shape[0]} after scale={scale_factor}, "
            f"offset={model_offset}, and max_abs_coord={max_abs_coord}."
        )
    return filtered


def extract_trunk_centers_2d(
    points: np.ndarray,
    eps: float = 0.8,
    min_samples: int = 10,
) -> np.ndarray:
    xy = points[:, :2]
    attempts = [
        (eps, min_samples),
        (eps, max(2, min_samples // 2)),
        (max(eps, 1.5), 3),
        (2.5, 2),
    ]

    for cur_eps, cur_min in attempts:
        labels = DBSCAN(eps=cur_eps, min_samples=cur_min).fit_predict(xy)
        centers = [
            xy[labels == lbl].mean(axis=0)
            for lbl in sorted(set(labels))
            if lbl != -1
        ]
        if centers:
            if (cur_eps, cur_min) != (eps, min_samples):
                print(
                    f"[Info] Fallback DBSCAN(eps={cur_eps}, min_samples={cur_min}) "
                    f"found {len(centers)} clusters."
                )
            return np.array(centers, dtype=np.float64)

    raise RuntimeError(f"DBSCAN found 0 trunk clusters across {len(xy)} points.")


def group_trees_into_rows(
    tree_centers: np.ndarray,
    row_axis: str = "x",
    row_tol: float = 1.1,
) -> list[np.ndarray]:
    if len(tree_centers) == 0:
        return []

    axis_idx = 0 if row_axis.lower() == "x" else 1
    along_idx = 1 - axis_idx

    sorted_pts = tree_centers[np.argsort(tree_centers[:, axis_idx])]
    rows: list[np.ndarray] = []
    current_row: list[np.ndarray] = [sorted_pts[0]]
    row_start_coord = float(sorted_pts[0, axis_idx])

    for pt in sorted_pts[1:]:
        if abs(float(pt[axis_idx]) - row_start_coord) <= row_tol:
            current_row.append(pt)
        else:
            arr = np.array(current_row, dtype=np.float64)
            rows.append(arr[np.argsort(arr[:, along_idx])])
            current_row = [pt]
            row_start_coord = float(pt[axis_idx])

    if current_row:
        arr = np.array(current_row, dtype=np.float64)
        rows.append(arr[np.argsort(arr[:, along_idx])])

    rows.sort(key=lambda r: float(np.mean(r[:, axis_idx])))
    return rows


def attach_path_yaw(waypoints: list[dict]) -> list[dict]:
    if not waypoints:
        return waypoints
    for i in range(len(waypoints) - 1):
        dx = waypoints[i + 1]["x"] - waypoints[i]["x"]
        dy = waypoints[i + 1]["y"] - waypoints[i]["y"]
        waypoints[i]["yaw"] = math.atan2(dy, dx)
    waypoints[-1]["yaw"] = waypoints[-2]["yaw"] if len(waypoints) >= 2 else 0.0
    return waypoints


def check_trunk_clearance(
    waypoints: list[dict],
    trunk_centers: np.ndarray,
    min_safe_dist: float = 0.8,
) -> float:
    if len(waypoints) == 0 or len(trunk_centers) == 0:
        return float("inf")
    wp_xy = np.array([[wp["x"], wp["y"]] for wp in waypoints], dtype=np.float64)
    dists = np.linalg.norm(wp_xy[:, None, :] - trunk_centers[None, :, :], axis=2)
    min_dist = float(np.min(dists))
    if min_dist < min_safe_dist:
        print(
            f"[Warning] Minimum distance to a trunk center is {min_dist:.2f} m "
            f"(< {min_safe_dist:.2f} m safety threshold)."
        )
    return min_dist


def generate_corridor_loop_waypoints(
    corridor_y: float = -1.5,
    return_y: float = 1.5,
    x_start: float = 0.0,
    x_end: float = 30.0,
    waypoint_spacing: float = 2.0,
    turn_points: int = 7,
    corridor_id: int = 1,
) -> list[dict]:
    """Generate a closed loop: outbound along corridor_y, headland U-turn,
    return along return_y, and closing U-turn back to (x_start, corridor_y)."""
    if x_end <= x_start:
        raise ValueError("x_end must be greater than x_start.")
    if waypoint_spacing <= 0.0:
        raise ValueError("waypoint_spacing must be positive.")
    if abs(return_y - corridor_y) < 1e-6:
        raise ValueError("return_y must differ from corridor_y to form a loop.")

    num_steps = max(2, int(np.ceil((x_end - x_start) / waypoint_spacing)) + 1)
    x_out = np.linspace(x_start, x_end, num_steps)
    x_ret = np.linspace(x_end, x_start, num_steps)

    y_mid = 0.5 * (corridor_y + return_y)
    radius = 0.5 * abs(return_y - corridor_y)

    # Semicircular headland U-turns
    if return_y > corridor_y:
        far_angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, turn_points + 2)[1:-1]
        near_angles = np.linspace(math.pi / 2.0, 1.5 * math.pi, turn_points + 2)[1:-1]
    else:
        far_angles = np.linspace(math.pi / 2.0, -math.pi / 2.0, turn_points + 2)[1:-1]
        near_angles = np.linspace(-math.pi / 2.0, -1.5 * math.pi, turn_points + 2)[1:-1]

    points: list[tuple[float, float]] = []
    # 1. Outbound straight leg
    for x_val in x_out:
        points.append((float(x_val), float(corridor_y)))
    # 2. Far headland U-turn (around x_end)
    for theta in far_angles:
        points.append((x_end + radius * math.cos(theta), y_mid + radius * math.sin(theta)))
    # 3. Return straight leg
    for x_val in x_ret:
        points.append((float(x_val), float(return_y)))
    # 4. Near headland U-turn (around x_start) + close loop at start point
    for theta in near_angles:
        points.append((x_start + radius * math.cos(theta), y_mid + radius * math.sin(theta)))
    points.append((float(x_start), float(corridor_y)))

    waypoints = [
        {
            "wp_id": wp_id,
            "corridor_id": corridor_id,
            "x": px,
            "y": py,
            "yaw": 0.0,
        }
        for wp_id, (px, py) in enumerate(points)
    ]
    return attach_path_yaw(waypoints)


def save_waypoints_csv(waypoints: list[dict], output_csv: str) -> None:
    if not waypoints:
        raise ValueError("Cannot save empty waypoints list.")
    fieldnames = list(waypoints[0].keys())
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for wp in waypoints:
            row = {
                k: (f"{v:.4f}" if isinstance(v, float) else v)
                for k, v in wp.items()
            }
            writer.writerow(row)
    print(f"Saved {len(waypoints)} waypoints to '{output_csv}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a closed-loop corridor waypoint CSV for the orchard simulation."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="corridor_loop_waypoints.csv",
        help="Output CSV file path (default: corridor_loop_waypoints.csv).",
    )
    parser.add_argument("--corridor-y", type=float, default=-1.5, help="Outbound corridor Y (m).")
    parser.add_argument("--return-y", type=float, default=1.5, help="Return corridor Y (m).")
    parser.add_argument("--x-start", type=float, default=0.0, help="Corridor start X (m).")
    parser.add_argument("--x-end", type=float, default=24.0, help="Corridor end X (m).")
    parser.add_argument("--spacing", type=float, default=2.0, help="Straight-leg waypoint spacing (m).")
    parser.add_argument("--turn-points", type=int, default=7, help="Intermediate points per U-turn arc.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    DAE_FILE = "/opt/ros/jazzy/share/clearpath_gz/meshes/orchard/orchard_trunks.dae"
    SCALE_FACTOR = 0.00105
    MODEL_OFFSET = (-10.0, -10.0, 0.0)
    ROW_SPACING = 3.0
    ROW_AXIS = "x"

    raw_pts = parse_dae_positions(DAE_FILE, mesh_source_id="Tree_lp_11_001-mesh-positions")
    pts = transform_and_filter_points(
        raw_pts,
        scale_factor=SCALE_FACTOR,
        model_offset=MODEL_OFFSET,
        max_abs_coord=500.0,
    )

    centers = extract_trunk_centers_2d(pts, eps=0.5, min_samples=6)
    rows = group_trees_into_rows(centers, row_axis=ROW_AXIS, row_tol=0.37 * ROW_SPACING)

    print(f"Detected {len(centers)} tree trunk centers across {len(rows)} rows.")
    for i, r in enumerate(rows):
        print(
            f"  Row {i}: {len(r)} trees | mean X = {np.mean(r[:, 0]):.2f}, "
            f"mean Y = {np.mean(r[:, 1]):.2f}"
        )

    wps = generate_corridor_loop_waypoints(
        corridor_y=args.corridor_y,
        return_y=args.return_y,
        x_start=args.x_start,
        x_end=args.x_end,
        waypoint_spacing=args.spacing,
        turn_points=args.turn_points,
        corridor_id=1,
    )
    check_trunk_clearance(wps, centers, min_safe_dist=0.8)
    save_waypoints_csv(wps, args.output)
