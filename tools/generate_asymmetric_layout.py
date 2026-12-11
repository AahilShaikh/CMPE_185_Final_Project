#!/usr/bin/env python3
"""Generate the asymmetric indoor layout (map CSV, yaml, waypoints, Webots world).

One list of wall rectangles drives both the occupancy grid and the Webots wall
boxes, so the map and the simulated world cannot disagree.  Every wall is one
cell (0.1 m) thick and aligned to the grid, so each wall is exactly one cell
wide in the map.

The layout is deliberately NOT symmetric under x-flip, y-flip or 180 degree
rotation, so a particle filter cannot confuse a pose with its mirror image.

Run from the project root:  python3 tools/generate_asymmetric_layout.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

RESOLUTION = 0.1
ORIGIN_X = -4.0
ORIGIN_Y = -3.0
WIDTH = 80
HEIGHT = 60
EPS = 1e-9

LAYOUT = "asymmetric"

# (xmin, xmax, ymin, ymax) in the project frame (x right, y up).
WALL_RECTANGLES = [
    # outer walls (inside edge at +-3.9 / +-2.9, same as the original map)
    (-4.0, -3.9, -3.0, 3.0),
    (3.9, 4.0, -3.0, 3.0),
    (-4.0, 4.0, -3.0, -2.9),
    (-4.0, 4.0, 2.9, 3.0),
    # lower edge of the corridor (y = -0.8): doors at x[-2.5,-1.3] and x[1.9,3.1]
    (-4.0, -2.5, -0.8, -0.7),
    (-1.3, 1.9, -0.8, -0.7),
    (3.1, 4.0, -0.8, -0.7),
    # upper edge of the corridor (y = 0.6): doors at x[-3.3,-2.1] and x[0.3,1.5]
    (-4.0, -3.3, 0.6, 0.7),
    (-2.1, 0.3, 0.6, 0.7),
    (1.5, 4.0, 0.6, 0.7),
    # south divider between the HOME room and the large south-east room
    (-0.9, -0.8, -3.0, -0.8),
    # north divider (NW room is wider than the NE room)
    (0.2, 0.3, 0.7, 3.0),
    # HOME room: nook stub above HOME
    (-3.9, -3.0, -1.7, -1.6),
    # south-east room: long stub that forces a detour to C
    (2.0, 3.2, -1.8, -1.7),
    # NW room: alcove stub hanging from the north wall
    (-1.3, -1.2, 1.7, 2.9),
    # NE room: free-standing pillar
    (2.4, 3.0, 1.4, 2.0),
]

HOME = (-3.2, -2.3)
GOALS = [("A", (-3.0, 2.3), "blue"), ("B", (1.8, 2.3), "green"), ("C", (3.2, -2.3), "orange")]
INITIAL_POSE = (HOME[0], HOME[1], 0.0)
# Keys 1/2/3 in the Supervisor.  Index 0 is also the default block position in the world.
BLOCKER_POSITIONS = [(-0.9, 0.15), (-2.7, 1.5), (3.55, -1.75)]
KIDNAP_POSE = (1.2, -1.3, 3.14159265)

BLOCK_SIZE = 0.45
BLOCK_HEIGHT = 0.36
WALL_HEIGHT = 0.35


def cell_overlaps(row: int, col: int, rect: tuple[float, float, float, float]) -> bool:
    xmin, xmax, ymin, ymax = rect
    cx0 = ORIGIN_X + col * RESOLUTION
    cx1 = cx0 + RESOLUTION
    cy1 = ORIGIN_Y + (HEIGHT - row) * RESOLUTION
    cy0 = cy1 - RESOLUTION
    # EPS keeps cells that merely touch a wall edge from being marked.
    return cx1 > xmin + EPS and cx0 < xmax - EPS and cy1 > ymin + EPS and cy0 < ymax - EPS


def build_grid() -> list[list[int]]:
    grid = [[0] * WIDTH for _ in range(HEIGHT)]
    for row in range(HEIGHT):
        for col in range(WIDTH):
            if any(cell_overlaps(row, col, rect) for rect in WALL_RECTANGLES):
                grid[row][col] = 100
    return grid


def fmt(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def wall_solid(index: int, rect: tuple[float, float, float, float]) -> str:
    xmin, xmax, ymin, ymax = rect
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    sx, sy = xmax - xmin, ymax - ymin
    size = f"{fmt(sx)} {fmt(sy)} {fmt(WALL_HEIGHT)}"
    color = "0.25 0.34 0.43" if index < 4 else "0.42 0.49 0.56"
    return (
        "Solid {\n"
        f"  translation {fmt(cx)} {fmt(cy)} {fmt(WALL_HEIGHT / 2)}\n"
        f"  children [ Shape {{ appearance PBRAppearance {{ baseColor {color} roughness 0.8 metalness 0 }} "
        f"geometry Box {{ size {size} }} }} ]\n"
        f"  name \"wall {index}\"\n"
        f"  boundingObject Box {{ size {size} }}\n"
        "  locked TRUE\n"
        "}\n"
    )


def marker(position: tuple[float, float], color: str) -> str:
    return (
        "Transform {\n"
        f"  translation {fmt(position[0])} {fmt(position[1])} 0.006\n"
        f"  children [ Shape {{ appearance PBRAppearance {{ baseColor {color} roughness 0.9 metalness 0 }} "
        "geometry Cylinder { height 0.01 radius 0.18 } } ]\n"
        "}\n"
    )


COLORS = {"blue": "0.12 0.38 0.85", "green": "0.20 0.68 0.30", "orange": "0.95 0.48 0.10"}


def build_world(template: str) -> str:
    """Reuse the original world's header, robot and supervisor; replace the geometry."""
    start = template.index("# Outer walls")
    end = template.index("DEF STUDENT_ROBOT")
    header, robot_and_after = template[:start], template[end:]

    body = "# Walls (generated from tools/generate_asymmetric_layout.py)\n"
    body += "".join(wall_solid(i, rect) for i, rect in enumerate(WALL_RECTANGLES))
    body += "\n# Floor markers. These have no bounding objects.\n"
    body += marker(HOME, "0.50 0.50 0.50")
    body += "".join(marker(pos, COLORS[color]) for _, pos, color in GOALS)
    bx, by = BLOCKER_POSITIONS[0]
    body += (
        "\n# The red obstacle appears in LiDAR but is absent from the static map.\n"
        "DEF DYNAMIC_BLOCK Solid {\n"
        f"  translation {fmt(bx)} {fmt(by)} {fmt(BLOCK_HEIGHT / 2)}\n"
        "  children [\n    Shape {\n"
        "      appearance PBRAppearance { baseColor 0.82 0.08 0.08 roughness 0.65 metalness 0 }\n"
        f"      geometry Box {{ size {BLOCK_SIZE} {BLOCK_SIZE} {BLOCK_HEIGHT} }}\n"
        "    }\n  ]\n"
        "  name \"movable unexpected obstacle\"\n"
        f"  boundingObject Box {{ size {BLOCK_SIZE} {BLOCK_SIZE} {BLOCK_HEIGHT} }}\n"
        "  locked TRUE\n}\n\n"
    )

    # Robot starts at HOME and tells the controllers which layout to load.
    robot_and_after = robot_and_after.replace(
        "translation -3.2 -2.2 0", f"translation {fmt(HOME[0])} {fmt(HOME[1])} 0", 1
    )
    robot_and_after = robot_and_after.replace(
        '  controller "project_starter"\n',
        f'  controller "project_starter"\n  controllerArgs [ "--layout", "{LAYOUT}" ]\n',
        1,
    )
    robot_and_after = robot_and_after.replace(
        '  controller "evaluation_supervisor"\n',
        f'  controller "evaluation_supervisor"\n  controllerArgs [ "--layout", "{LAYOUT}" ]\n',
        1,
    )
    header = header.replace(
        "Release 4.0.0: calibrated e-puck drive model and verified nominal route",
        "Asymmetric layout variant (generated)",
    )
    return header + body + robot_and_after


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    maps = root / "maps"

    grid = build_grid()
    with (maps / "asymmetric_map.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(grid)

    (maps / "asymmetric_map.yaml").write_text(
        "image: asymmetric_map.csv\n"
        f"resolution: {RESOLUTION}\n"
        f"origin: [{ORIGIN_X}, {ORIGIN_Y}, 0.0]\n"
        f"width: {WIDTH}\n"
        f"height: {HEIGHT}\n"
        "occupied_value: 100\n"
        "free_value: 0\n"
        "unknown_value: -1\n"
        "row_order: top_to_bottom\n"
        "inflation_radius: 0.12\n"
        'coordinate_frame: "x right, y up, theta counterclockwise"\n'
        'notes: "Asymmetric layout. The movable red obstacle is intentionally absent from the static map."\n',
        encoding="utf-8",
    )

    waypoints = {
        "mission_name": "indoor_delivery_asymmetric",
        "home": {"name": "HOME", "position": list(HOME)},
        "initial_pose": list(INITIAL_POSE),
        "delivery_goals": [{"name": n, "position": list(p), "color": c} for n, p, c in GOALS],
        "required_goal_order": ["A", "B", "C", "HOME"],
        "blocker_positions": [list(p) for p in BLOCKER_POSITIONS],
        "kidnap_pose": list(KIDNAP_POSE),
        "baseline_waypoints": [],
    }
    (maps / "asymmetric_waypoints.json").write_text(json.dumps(waypoints, indent=2) + "\n", encoding="utf-8")

    template = (root / "worlds" / "cmpe185_indoor_delivery.wbt").read_text(encoding="utf-8")
    # If the original has already been replaced by a generated world, keep its template parts.
    world_path = root / "worlds" / "cmpe185_asymmetric.wbt"
    world_path.write_text(build_world(template), encoding="utf-8")
    # Regenerating drops the camera landmark panels; put them back (no-op if the
    # camera extension files are not present).
    try:
        import add_camera_landmarks
    except ImportError:
        pass
    else:
        add_camera_landmarks.patch_world(world_path, "asymmetric")

    occupied = sum(cell == 100 for row in grid for cell in row)
    print(f"Wrote {HEIGHT} x {WIDTH} grid ({occupied} occupied cells), yaml, waypoints and world.")


if __name__ == "__main__":
    main()
