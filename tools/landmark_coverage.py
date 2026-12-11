#!/usr/bin/env python3
"""How much of the map can the camera see landmarks from?  (offline, no Webots)

For free positions on a lattice and 12 headings, counts panels that are in the
camera's field of view, in front of the panel, 0.5-3.5 m away and not hidden by
a wall.  Use it to judge a landmark layout before running Webots.

    python3 tools/landmark_coverage.py --layout symmetric
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import offline_camera_check as oc  # noqa: E402


def coverage(layout: str, step: float = 0.25, headings: int = 12, min_r=0.5, max_r=3.5):
    config, grid, _wp, lm_map, _rgb = oc.load_world(layout)
    cam = config["camera"]
    half = cam["field_of_view_rad"] / 2 - 0.05
    xo = cam["position_in_robot_m"][0]
    lms = lm_map.landmarks
    cells = []
    x = -3.7
    while x <= 3.7:
        y = -2.7
        while y <= 2.7:
            r0, c0 = grid.world_to_cell(x, y)
            if not any(grid.occupied(r0 + dr, c0 + dc) for dr in range(-2, 3) for dc in range(-2, 3)):
                cells.append((x, y))
            y += step
        x += step
    seen_any_heading = 0
    per_pose = []
    worst = []
    for (x, y) in cells:
        hits_by_heading = []
        for k in range(headings):
            th = 2 * math.pi * k / headings
            cx, cy = x + xo * math.cos(th), y + xo * math.sin(th)
            n = 0
            for lm in lms:
                dx, dy = lm.x - cx, lm.y - cy
                r = math.hypot(dx, dy)
                if not (min_r <= r <= max_r):
                    continue
                if (cx - lm.x) * math.cos(lm.normal) + (cy - lm.y) * math.sin(lm.normal) <= 0:
                    continue
                b = oc.wrap_angle(math.atan2(dy, dx) - th)
                if abs(b) > half:
                    continue
                # foreshortening: panel must face the camera within 75 degrees
                inc = abs(oc.wrap_angle(math.atan2(cy - lm.y, cx - lm.x) - lm.normal))
                if inc > math.radians(75):
                    continue
                if oc.line_clear(grid, cx, cy, lm.x, lm.y):
                    n += 1
            hits_by_heading.append(n)
        per_pose.extend(hits_by_heading)
        if any(hits_by_heading):
            seen_any_heading += 1
        worst.append((sum(1 for h in hits_by_heading if h) / headings, x, y))
    total = len(per_pose)
    print(f"Layout {layout}: {len(lms)} panels, {len(cells)} free positions x {headings} headings")
    print(f"  poses seeing >=1 panel (facing any given way): {100 * sum(1 for h in per_pose if h) / total:5.1f}%")
    print(f"  poses seeing >=2 panels                      : {100 * sum(1 for h in per_pose if h >= 2) / total:5.1f}%")
    print(f"  positions that see a panel at SOME heading   : {100 * seen_any_heading / len(cells):5.1f}%")
    worst.sort()
    print("  worst positions (fraction of headings with a view):",
          ", ".join(f"({x:.2f},{y:.2f}):{f:.2f}" for f, x, y in worst[:6]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="asymmetric", choices=["symmetric", "asymmetric"])
    a = ap.parse_args()
    coverage(a.layout)
