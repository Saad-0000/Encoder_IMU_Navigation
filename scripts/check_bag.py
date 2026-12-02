#!/usr/bin/env python3
"""Strict ROS 2 MCAP bag validator for Orchard UGV experiments.

Fails loudly (exit code 1) if:
  - `metadata.yaml` or `.mcap` file is missing or empty
  - `message_count == 0` or `duration == 0`
  - Any required topic is missing or has `0` messages:
      /clock
      /model/a200_0000/robot/pose
      /a200_0000/sensors/imu_0/data
      /a200_0000/platform/odom
      /a200_0000/platform/joint_states
      /a200_0000/cmd_vel
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml


REQUIRED_TOPICS: tuple[str, ...] = (
    "/clock",
    "/model/a200_0000/robot/pose",
    "/a200_0000/sensors/imu_0/data",
    "/a200_0000/platform/odom",
    "/a200_0000/platform/joint_states",
    "/a200_0000/cmd_vel",
)


def validate_bag(
    bag_dir: Path,
    required_topics: tuple[str, ...] = REQUIRED_TOPICS,
    min_duration_sec: float = 0.1,
) -> dict[str, Any]:
    """Validate a rosbag2 MCAP directory and return a structured report."""
    bag_dir = bag_dir.expanduser()
    errors: list[str] = []

    if not bag_dir.exists() or not bag_dir.is_dir():
        return {
            "verified": False,
            "bag_dir": str(bag_dir),
            "duration_sec": 0.0,
            "total_messages": 0,
            "storage_identifier": "unknown",
            "mcap_files": [],
            "topic_counts": {},
            "missing_or_empty_required": list(required_topics),
            "errors": [f"Bag directory does not exist: {bag_dir}"],
        }

    meta_yaml = bag_dir / "metadata.yaml"
    if not meta_yaml.exists():
        errors.append(f"metadata.yaml not found in {bag_dir}")
        return {
            "verified": False,
            "bag_dir": str(bag_dir),
            "duration_sec": 0.0,
            "total_messages": 0,
            "storage_identifier": "unknown",
            "mcap_files": [],
            "topic_counts": {},
            "missing_or_empty_required": list(required_topics),
            "errors": errors,
        }

    with open(meta_yaml, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}

    info = meta.get("rosbag2_bagfile_information", {})
    duration_ns = int(info.get("duration", {}).get("nanoseconds", 0))
    duration_sec = round(duration_ns * 1e-9, 3)
    total_messages = int(info.get("message_count", 0))
    storage_id = str(info.get("storage_identifier", "unknown"))

    topic_counts: dict[str, int] = {}
    for entry in info.get("topics_with_message_count", []) or []:
        name = entry.get("topic_metadata", {}).get("name", "")
        count = int(entry.get("message_count", 0))
        if name:
            topic_counts[name] = count

    mcap_files = sorted(bag_dir.glob("*.mcap"))
    mcap_sizes = {p.name: p.stat().st_size for p in mcap_files}

    if not mcap_files:
        errors.append(f"No .mcap files found in {bag_dir}")
    elif all(sz == 0 for sz in mcap_sizes.values()):
        errors.append("All .mcap files are 0 bytes.")

    if total_messages <= 0:
        errors.append("Bag message_count is 0 (empty recording).")

    if duration_sec < min_duration_sec:
        errors.append(
            f"Bag duration is {duration_sec:.3f} s (< {min_duration_sec:.3f} s minimum)."
        )

    missing_or_empty = [t for t in required_topics if topic_counts.get(t, 0) <= 0]
    if missing_or_empty:
        errors.append(
            "Missing or zero-message required topics: " + ", ".join(missing_or_empty)
        )

    return {
        "verified": len(errors) == 0,
        "bag_dir": str(bag_dir),
        "duration_sec": duration_sec,
        "total_messages": total_messages,
        "storage_identifier": storage_id,
        "mcap_files": mcap_sizes,
        "topic_counts": topic_counts,
        "missing_or_empty_required": missing_or_empty,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate that a ROS 2 MCAP bag has non-zero duration, messages, and required topics."
    )
    parser.add_argument(
        "bag_dir",
        type=Path,
        help="Path to the rosbag2 directory (containing metadata.yaml and *.mcap).",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.1,
        help="Minimum acceptable bag duration in seconds (default: 0.1).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate_bag(args.bag_dir, min_duration_sec=args.min_duration)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["verified"] else "FAIL"
        print(
            f"[{status}] {report['bag_dir']} | duration={report['duration_sec']:.2f} s | "
            f"messages={report['total_messages']}"
        )
        for topic in REQUIRED_TOPICS:
            cnt = report["topic_counts"].get(topic, 0)
            flag = "OK" if cnt > 0 else "MISSING/EMPTY"
            print(f"  {topic:36s} : {cnt:7d}  [{flag}]")
        if report["errors"]:
            print("\nErrors:")
            for err in report["errors"]:
                print(f"  - {err}")

    if not report["verified"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
