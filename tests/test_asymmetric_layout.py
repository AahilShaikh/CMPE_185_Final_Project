"""Checks for the asymmetric map layout and layout selection."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "controllers" / "project_starter"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from map_layout import resolve_layout  # noqa: E402
from occupancy_grid import OccupancyGrid  # noqa: E402
import generate_asymmetric_layout as gen  # noqa: E402


class AsymmetricLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads((PROJECT_ROOT / "config" / "project_config.json").read_text())
        cls.layout = resolve_layout(cls.config, PROJECT_ROOT, ["--layout", "asymmetric"])
        cls.grid = OccupancyGrid.from_files(cls.layout.metadata_file, cls.layout.grid_file)
        cls.waypoints = json.loads(cls.layout.waypoints_file.read_text())
        cls.inflated = cls.grid.inflated(0.15)

    def test_default_layout_is_the_original(self) -> None:
        layout = resolve_layout(self.config, PROJECT_ROOT, [])
        self.assertEqual(layout.name, "symmetric")
        self.assertEqual(layout.grid_file.name, "building_map.csv")

    def test_unknown_layout_is_rejected(self) -> None:
        with self.assertRaises(KeyError):
            resolve_layout(self.config, PROJECT_ROOT, ["--layout", "nope"])

    def test_csv_matches_generator(self) -> None:
        with self.layout.grid_file.open() as handle:
            on_disk = [[int(v) for v in row] for row in csv.reader(handle)]
        self.assertEqual(on_disk, gen.build_grid())

    def test_layout_has_no_mirror_or_rotational_symmetry(self) -> None:
        c = self.grid.cells
        h, w = len(c), len(c[0])
        flips = {
            "x": lambda r, k: c[r][w - 1 - k],
            "y": lambda r, k: c[h - 1 - r][k],
            "rot180": lambda r, k: c[h - 1 - r][w - 1 - k],
        }
        for name, f in flips.items():
            diff = sum(c[r][k] != f(r, k) for r in range(h) for k in range(w))
            self.assertGreater(diff, 200, f"layout too close to {name} symmetry")

    def test_goals_home_blockers_and_kidnap_pose_are_free(self) -> None:
        points = [self.waypoints["home"]["position"]]
        points += [g["position"] for g in self.waypoints["delivery_goals"]]
        points += self.waypoints["blocker_positions"]
        points.append(self.waypoints["kidnap_pose"][:2])
        for point in points:
            self.assertFalse(self.inflated.world_occupied(*point), f"{point} too close to a wall")

    def test_everything_reachable_from_home(self) -> None:
        start = self.inflated.world_to_cell(*self.waypoints["home"]["position"])
        seen, queue = {start}, deque([start])
        while queue:
            row, col = queue.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (row + dr, col + dc)
                if n not in seen and not self.inflated.occupied(*n):
                    seen.add(n)
                    queue.append(n)
        targets = [g["position"] for g in self.waypoints["delivery_goals"]]
        targets.append(self.waypoints["kidnap_pose"][:2])
        for point in targets:
            self.assertIn(self.inflated.world_to_cell(*point), seen)

    def test_world_selects_layout_and_starts_at_home(self) -> None:
        world = (PROJECT_ROOT / "worlds" / "cmpe185_asymmetric.wbt").read_text()
        home = self.waypoints["home"]["position"]
        self.assertEqual(world.count('controllerArgs [ "--layout", "asymmetric" ]'), 2)
        self.assertIn(f"translation {gen.fmt(home[0])} {gen.fmt(home[1])} 0\n", world)
        self.assertIn("DEF DYNAMIC_BLOCK", world)


if __name__ == "__main__":
    unittest.main()
