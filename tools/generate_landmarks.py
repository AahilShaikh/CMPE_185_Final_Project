#!/usr/bin/env python3
"""Generate ``config/landmarks.json`` (panel positions + colours for both layouts).

One panel is placed on the middle of every usable wall face; long faces get two.
Colours come from a 5-hue palette chosen to stay >= 29 degrees away from every
other colour in the scene (the floor discs and the red blocker).  A greedy
assignment spreads each colour out, so a colour seen twice is usually in a
different room, and a mirror-image pose never shows the same colour pattern.

Run from the project root, then re-patch the worlds:
    python3 tools/generate_landmarks.py
    python3 tools/add_camera_landmarks.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]

PANEL = {"width_m": 0.24, "height_m": 0.30, "base_z_m": 0.02, "thickness_m": 0.012}
COLORS = {
    "yellow": {"rgb": [1.0, 0.92, 0.0]},    # hue ~55
    "lime": {"rgb": [0.6, 1.0, 0.0]},       # hue ~84
    "cyan": {"rgb": [0.0, 0.9, 0.9]},       # hue 180
    "violet": {"rgb": [0.45, 0.1, 1.0]},    # hue ~263
    "magenta": {"rgb": [0.9, 0.0, 0.7]},    # hue ~313
}
OFF = PANEL["thickness_m"] / 2  # panel centre sits half its thickness off the wall face

# Each entry: (x, y, normal_deg, room).  Coordinates are the panel CENTRE.
# Walls are described by their room-side face; OFF is added here.


def p(x, y, n, room):
    return (x, y, n, room)


ASYMMETRIC = [
    # HOME room x[-3.9,-0.9] y[-2.9,-0.8]
    p(-3.9 + OFF, -2.3, 0, "home"), p(-0.9 - OFF, -1.85, 180, "home"),
    p(-2.2, -2.9 + OFF, 90, "home"), p(-3.2, -0.8 - OFF, 270, "home"),
    p(-3.45, -1.7 - OFF, 270, "home"),
    # south-east room x[-0.8,3.9] y[-2.9,-0.8]
    p(-0.8 + OFF, -1.85, 0, "se"), p(3.9 - OFF, -1.85, 180, "se"),
    p(0.2, -2.9 + OFF, 90, "se"), p(2.8, -2.9 + OFF, 90, "se"),
    p(0.5, -0.8 - OFF, 270, "se"), p(2.6, -1.8 - OFF, 270, "se"), p(2.6, -1.7 + OFF, 90, "se"),
    # corridor y[-0.7,0.6]
    p(-3.9 + OFF, -0.05, 0, "cor"), p(3.9 - OFF, -0.05, 180, "cor"),
    p(-0.9, 0.6 - OFF, 270, "cor"), p(2.7, 0.6 - OFF, 270, "cor"),
    p(-3.2, -0.7 + OFF, 90, "cor"), p(0.3, -0.7 + OFF, 90, "cor"),
    # north-west room x[-3.9,0.2] y[0.7,2.9]
    p(-3.9 + OFF, 1.8, 0, "nw"), p(-2.6, 2.9 - OFF, 270, "nw"), p(0.2 - OFF, 1.9, 180, "nw"),
    p(-0.9, 0.7 + OFF, 90, "nw"), p(-1.3 - OFF, 2.3, 180, "nw"), p(-1.2 + OFF, 2.3, 0, "nw"),
    p(-0.5, 2.9 - OFF, 270, "nw"),
    # north-east room x[0.3,3.9] y[0.7,2.9]
    p(0.3 + OFF, 1.8, 0, "ne"), p(3.9 - OFF, 1.4, 180, "ne"),
    p(1.4, 2.9 - OFF, 270, "ne"), p(3.2, 2.9 - OFF, 270, "ne"),
    p(2.7, 0.7 + OFF, 90, "ne"), p(2.4 - OFF, 1.7, 180, "ne"), p(2.7, 1.4 - OFF, 270, "ne"),
]

SYMMETRIC = [
    # south-west room x[-3.95,-0.05] y[-2.95,-0.65]
    p(-3.95 + OFF, -1.8, 0, "sw"), p(-0.05 - OFF, -1.8, 180, "sw"), p(-2.0, -2.95 + OFF, 90, "sw"),
    p(-3.3, -0.65 - OFF, 270, "sw"), p(-0.8, -0.65 - OFF, 270, "sw"),
    # south-east room
    p(0.05 + OFF, -1.8, 0, "se"), p(3.95 - OFF, -1.8, 180, "se"), p(2.0, -2.95 + OFF, 90, "se"),
    p(0.8, -0.65 - OFF, 270, "se"), p(3.3, -0.65 - OFF, 270, "se"),
    # north-west room
    p(-3.95 + OFF, 1.8, 0, "nw"), p(-0.05 - OFF, 1.8, 180, "nw"), p(-2.0, 2.95 - OFF, 270, "nw"),
    p(-3.3, 0.65 + OFF, 90, "nw"), p(-0.8, 0.65 + OFF, 90, "nw"),
    # north-east room
    p(0.05 + OFF, 1.8, 0, "ne"), p(3.95 - OFF, 1.8, 180, "ne"), p(2.0, 2.95 - OFF, 270, "ne"),
    p(0.8, 0.65 + OFF, 90, "ne"), p(3.3, 0.65 + OFF, 90, "ne"),
    # corridor y[-0.55,0.55]
    p(-3.95 + OFF, 0.0, 0, "cor"), p(3.95 - OFF, 0.0, 180, "cor"),
    p(0.0, 0.55 - OFF, 270, "cor"), p(-3.3, 0.55 - OFF, 270, "cor"), p(3.3, 0.55 - OFF, 270, "cor"),
    p(0.0, -0.55 + OFF, 90, "cor"), p(-3.3, -0.55 + OFF, 90, "cor"), p(3.3, -0.55 + OFF, 90, "cor"),
]


def assign_colors(panels, prefix: str, seed: int):
    """Greedy spread: each colour goes where the nearest same-coloured panel is farthest."""
    rng = Random(seed)
    names = list(COLORS)
    placed: list[tuple[float, float, str, str]] = []  # x, y, room, colour
    result = []
    order = list(range(len(panels)))
    rng.shuffle(order)
    colour_of = {}
    for idx in order:
        x, y, _n, room = panels[idx]
        best, best_cost = None, None
        candidates = names[:]
        rng.shuffle(candidates)
        for c in candidates:
            cost = 0.0
            for px, py, proom, pc in placed:
                if pc != c:
                    continue
                d = math.hypot(x - px, y - py)
                cost += 1.0 / (0.25 + d * d) + (4.0 if proom == room else 0.0)
            count = sum(1 for _, _, _, pc in placed if pc == c)
            cost += 0.15 * count  # keep colour counts balanced
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = c, cost
        colour_of[idx] = best
        placed.append((x, y, room, best))
    for idx, (x, y, n, room) in enumerate(panels):
        result.append({
            "id": f"{prefix}{idx + 1:02d}",
            "color": colour_of[idx],
            "x": round(x, 4),
            "y": round(y, 4),
            "normal_deg": n,
        })
    return result


def main() -> None:
    data = {
        "_comment": (
            "Camera landmark panels. Positions are MAP KNOWLEDGE for the controller (like the "
            "occupancy grid). Generated by tools/generate_landmarks.py; apply to the worlds with "
            "tools/add_camera_landmarks.py"
        ),
        "panel": PANEL,
        "colors": COLORS,
        "layouts": {
            "symmetric": assign_colors(SYMMETRIC, "S", seed=11),
            "asymmetric": assign_colors(ASYMMETRIC, "A", seed=5),
        },
    }
    path = ROOT / "config" / "landmarks.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for name, items in data["layouts"].items():
        counts = {}
        for it in items:
            counts[it["color"]] = counts.get(it["color"], 0) + 1
        print(f"{name}: {len(items)} panels, colours {counts}")


if __name__ == "__main__":
    main()
