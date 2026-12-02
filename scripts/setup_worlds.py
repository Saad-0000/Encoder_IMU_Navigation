#!/usr/bin/env python3
"""Generate traction-variant orchard SDF worlds by updating ground-plane ODE friction.

Copies `/opt/ros/jazzy/share/clearpath_gz/worlds/orchard.sdf` into:
  - worlds/orchard_mu090.sdf  (mu = mu2 = 0.90)
  - worlds/orchard_mu045.sdf  (mu = mu2 = 0.45)
  - worlds/orchard_mu025.sdf  (mu = mu2 = 0.25)

If the ground plane collision lacks an explicit `<surface><friction><ode>` block,
this script inserts one cleanly so Gazebo's physics engine applies the exact target
friction coefficients.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


DEFAULT_SOURCE_SDF = Path("/opt/ros/jazzy/share/clearpath_gz/worlds/orchard.sdf")
DEFAULT_OUTPUT_DIR = Path("worlds")

TRACTION_VARIANTS: dict[str, float] = {
    "orchard_mu090.sdf": 0.90,
    "orchard_mu045.sdf": 0.45,
    "orchard_mu025.sdf": 0.25,
}


def find_ground_collisions(root: ET.Element) -> list[ET.Element]:
    """Locate ground-plane collision elements in an SDF world tree."""
    ground_collisions: list[ET.Element] = []

    for model in root.findall(".//model"):
        model_name = (model.attrib.get("name") or "").lower()
        for collision in model.findall(".//collision"):
            col_name = (collision.attrib.get("name") or "").lower()
            has_plane = collision.find(".//geometry/plane") is not None
            is_ground_name = any(
                key in model_name or key in col_name
                for key in ("ground", "terrain", "floor", "orchard_ground")
            )
            if has_plane or is_ground_name:
                ground_collisions.append(collision)

    # Fallback: if no explicit ground model matched, update all collisions with <ode> friction
    if not ground_collisions:
        for collision in root.findall(".//collision"):
            if collision.find(".//surface/friction/ode") is not None:
                ground_collisions.append(collision)

    return ground_collisions


def set_ode_friction(collision: ET.Element, mu: float) -> None:
    """Set `<surface><friction><ode><mu>` and `<mu2>` on a collision element."""
    surface = collision.find("surface")
    if surface is None:
        surface = ET.SubElement(collision, "surface")

    friction = surface.find("friction")
    if friction is None:
        friction = ET.SubElement(surface, "friction")

    ode = friction.find("ode")
    if ode is None:
        ode = ET.SubElement(friction, "ode")

    mu_elem = ode.find("mu")
    if mu_elem is None:
        mu_elem = ET.SubElement(ode, "mu")
    mu_elem.text = f"{mu:.2f}"

    mu2_elem = ode.find("mu2")
    if mu2_elem is None:
        mu2_elem = ET.SubElement(ode, "mu2")
    mu2_elem.text = f"{mu:.2f}"


def generate_world_variant(source_sdf: Path, output_sdf: Path, mu: float) -> int:
    """Create a friction-modified SDF file and return the number of collisions updated."""
    tree = ET.parse(source_sdf)
    root = tree.getroot()

    collisions = find_ground_collisions(root)
    if not collisions:
        raise RuntimeError(
            f"No ground-plane collision elements found in '{source_sdf}'. "
            "Check that the SDF contains a ground model or plane geometry."
        )

    for col in collisions:
        set_ode_friction(col, mu)

    ET.indent(tree, space="  ")
    output_sdf.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_sdf, encoding="utf-8", xml_declaration=True)
    return len(collisions)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate high/medium/low traction orchard SDF world files."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_SDF,
        help=f"Path to base orchard.sdf (default: {DEFAULT_SOURCE_SDF}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for generated SDF files (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source.exists():
        raise FileNotFoundError(
            f"Base SDF not found at '{args.source}'. "
            "Pass --source <path/to/orchard.sdf> if installed elsewhere."
        )

    for filename, mu in TRACTION_VARIANTS.items():
        out_path = args.output_dir / filename
        count = generate_world_variant(args.source, out_path, mu)
        print(f"[OK] Wrote {out_path} (mu=mu2={mu:.2f}, updated {count} collision(s)).")


if __name__ == "__main__":
    main()
