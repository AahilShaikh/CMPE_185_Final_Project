"""Tests for the camera landmark extension (detector, fusion, world files)."""

from __future__ import annotations

import colorsys
import json
import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "controllers" / "project_starter"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import add_camera_landmarks as acl  # noqa: E402
from landmark_camera import (  # noqa: E402
    CameraModel,
    Detection,
    Landmark,
    LandmarkDetector,
    load_landmark_map,
    render_landmark_image,
)
from localization import StudentLocalizer  # noqa: E402
from map_layout import resolve_layout  # noqa: E402
from occupancy_grid import OccupancyGrid  # noqa: E402
from odometry import Pose2D, wrap_angle  # noqa: E402

CONFIG = json.loads((PROJECT_ROOT / "config" / "project_config.json").read_text())
LANDMARKS_JSON = json.loads((PROJECT_ROOT / CONFIG["landmarks_file"]).read_text())
RGB255 = {n: tuple(int(round(255 * c)) for c in s["rgb"]) for n, s in LANDMARKS_JSON["colors"].items()}


def hue(rgb):
    return colorsys.rgb_to_hsv(*rgb)[0] * 360.0


def hue_gap(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def make_camera():
    c = CONFIG["camera"]
    return CameraModel(c["width"], c["height"], c["field_of_view_rad"], c["position_in_robot_m"][0])


def make_detector(lm_map, camera):
    c = CONFIG["camera"]
    return LandmarkDetector(
        camera, lm_map.hues_deg, lm_map.panel_height_m,
        min_saturation=c["min_saturation"], min_value=c["min_value"],
        hue_tolerance_deg=c["hue_tolerance_deg"], min_blob_pixels=c["min_blob_pixels"],
        max_range_m=c["max_range_m"],
    )


class LandmarkFileTests(unittest.TestCase):
    def test_palette_is_distinct_from_scene_colours(self) -> None:
        palette = {n: hue(s["rgb"]) for n, s in LANDMARKS_JSON["colors"].items()}
        scene = {"red blocker": 0.0, "orange disc": 28.0, "green disc": 133.0, "blue disc": 219.0}
        names = list(palette)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertGreaterEqual(hue_gap(palette[a], palette[b]), 25.0, (a, b))
            for label, h in scene.items():
                self.assertGreaterEqual(hue_gap(palette[a], h), 25.0, (a, label))
        self.assertGreater(CONFIG["camera"]["hue_tolerance_deg"], 0.0)
        self.assertLess(CONFIG["camera"]["hue_tolerance_deg"], 25.0 / 1.5)

    def test_panels_sit_on_walls_facing_free_space(self) -> None:
        for layout_name in ("symmetric", "asymmetric"):
            layout = resolve_layout(CONFIG, PROJECT_ROOT, ["--layout", layout_name])
            grid = OccupancyGrid.from_files(layout.metadata_file, layout.grid_file)
            lm_map = load_landmark_map(PROJECT_ROOT / CONFIG["landmarks_file"], layout_name)
            ids = [lm.id for lm in lm_map.landmarks]
            self.assertEqual(len(ids), len(set(ids)))
            for lm in lm_map.landmarks:
                nx, ny = math.cos(lm.normal), math.sin(lm.normal)
                self.assertFalse(grid.world_occupied(lm.x + 0.15 * nx, lm.y + 0.15 * ny), (layout_name, lm.id))
                behind = any(
                    grid.world_occupied(lm.x - d * nx, lm.y - d * ny) for d in (0.03, 0.06, 0.09, 0.12, 0.15)
                )
                self.assertTrue(behind, f"{layout_name} {lm.id} is not against a wall")

    def test_colour_pattern_is_not_mirror_symmetric(self) -> None:
        # A mirrored/rotated pose must not see the same colours in the same places.
        for layout_name in ("symmetric", "asymmetric"):
            lm_map = load_landmark_map(PROJECT_ROOT / CONFIG["landmarks_file"], layout_name)
            for fx, fy in ((-1, 1), (1, -1), (-1, -1)):
                mismatches = 0
                for lm in lm_map.landmarks:
                    twin = [o for o in lm_map.landmarks
                            if abs(o.x - fx * lm.x) < 0.3 and abs(o.y - fy * lm.y) < 0.3]
                    if not twin or twin[0].color != lm.color:
                        mismatches += 1
                self.assertGreater(mismatches, 0, (layout_name, fx, fy))

    def test_worlds_contain_camera_and_are_in_sync(self) -> None:
        for layout_name, path in acl.WORLDS.items():
            text = path.read_text(encoding="utf-8")
            self.assertIn(f'name "{CONFIG["camera"]["device_name"]}"', text)
            self.assertEqual(text.count("{"), text.count("}"))
            self.assertEqual(
                acl.patched_text(text, layout_name, CONFIG, LANDMARKS_JSON), text,
                f"{path.name} is out of date: run python3 tools/add_camera_landmarks.py",
            )
            self.assertEqual(text.count("translation 0 0 0.055"), 1)  # robot turret unchanged
            self.assertEqual(text.count("Transform {"), 4 + len(LANDMARKS_JSON["layouts"][layout_name]))


class DetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = make_camera()
        self.lm_map = load_landmark_map(PROJECT_ROOT / CONFIG["landmarks_file"], "asymmetric")
        self.detector = make_detector(self.lm_map, self.camera)

    def render(self, landmarks, x, y, theta):
        cx = x + self.camera.x_offset * math.cos(theta)
        cy = y + self.camera.x_offset * math.sin(theta)
        return cx, cy, render_landmark_image(self.camera, landmarks, self.lm_map, cx, cy, theta, RGB255)

    def test_bearing_and_range_of_a_panel_ahead(self) -> None:
        for color in RGB255:
            lm = Landmark("T", color, 0.0, 0.0, 0.0)           # panel at origin facing +x (toward the robot)
            for dist, bearing_off in ((1.0, 0.0), (2.0, 0.2), (3.0, -0.3)):
                # place robot at +x looking at the panel, rotated so it appears at bearing_off
                x = dist * math.cos(0.0) + 0.0
                cx0, cy0 = x, 0.0
                theta = wrap_angle(math.pi - bearing_off)
                rx = cx0 - self.camera.x_offset * math.cos(theta)
                ry = cy0 - self.camera.x_offset * math.sin(theta)
                cx, cy, image = self.render([lm], rx, ry, theta)
                found = self.detector.detect(image)
                self.assertEqual(len(found), 1, (color, dist))
                det = found[0]
                self.assertEqual(det.color, color)
                true_range = math.hypot(lm.x - cx, lm.y - cy)
                true_bearing = wrap_angle(math.atan2(lm.y - cy, lm.x - cx) - theta)
                self.assertAlmostEqual(det.bearing, true_bearing, delta=0.04)
                self.assertIsNotNone(det.range_m)
                self.assertAlmostEqual(det.range_m, true_range, delta=0.15 * true_range + 0.1)

    def test_ignores_floor_and_wall_colours(self) -> None:
        w, h = self.camera.width, self.camera.height
        for rgb in ((255, 122, 26), (31, 97, 217), (51, 173, 77), (209, 20, 20), (107, 125, 143), (128, 128, 128)):
            buf = bytearray(b"\x40\x40\x40\xff" * (w * h))
            for row in range(30, 50):
                for col in range(40, 60):
                    i = (row * w + col) * 4
                    buf[i], buf[i + 1], buf[i + 2] = rgb[2], rgb[1], rgb[0]
            self.assertEqual(self.detector.detect(bytes(buf)), [], rgb)

    def test_blob_below_horizon_is_rejected(self) -> None:
        w, h = self.camera.width, self.camera.height
        r, g, b = RGB255["yellow"]
        buf = bytearray(b"\x40\x40\x40\xff" * (w * h))
        for row in range(h - 14, h - 4):
            for col in range(40, 52):
                i = (row * w + col) * 4
                buf[i], buf[i + 1], buf[i + 2] = b, g, r
        self.assertEqual(self.detector.detect(bytes(buf)), [])

    def test_two_panels_of_one_colour_give_two_detections(self) -> None:
        a = Landmark("A", "cyan", 2.0, 0.7, math.radians(200))
        b = Landmark("B", "cyan", 2.0, -0.7, math.radians(160))
        _, _, image = self.render([a, b], 0.0, 0.0, 0.0)
        found = [d for d in self.detector.detect(image) if d.color == "cyan"]
        self.assertEqual(len(found), 2)
        self.assertNotAlmostEqual(found[0].bearing, found[1].bearing, delta=0.2)


class FusionTests(unittest.TestCase):
    def setUp(self) -> None:
        layout = resolve_layout(CONFIG, PROJECT_ROOT, ["--layout", "asymmetric"])
        self.grid = OccupancyGrid.from_files(layout.metadata_file, layout.grid_file)
        self.lm_map = load_landmark_map(PROJECT_ROOT / CONFIG["landmarks_file"], "asymmetric")
        self.camera = make_camera()

    def localizer(self, pose, seed=3):
        loc = StudentLocalizer(pose, 200, initial_position_std=0.1, initial_heading_std=0.05, seed=seed)
        loc.initialize(self.grid)
        loc.set_landmarks(self.lm_map.landmarks, camera_x_offset=self.camera.x_offset)
        return loc

    def observation_from(self, pose, landmark):
        cx = pose[0] + self.camera.x_offset * math.cos(pose[2])
        cy = pose[1] + self.camera.x_offset * math.sin(pose[2])
        return Detection(
            landmark.color,
            wrap_angle(math.atan2(landmark.y - cy, landmark.x - cx) - pose[2]),
            math.hypot(landmark.x - cx, landmark.y - cy),
            8, 10, 80,
        )

    def test_fusion_is_a_noop_when_not_enabled(self) -> None:
        loc = StudentLocalizer((-3.2, -2.3, 0.0), 100, seed=1)
        loc.initialize(self.grid)
        before = [(p.x, p.y, p.theta, p.weight) for p in loc.particles]
        obs = [Detection("yellow", 0.1, 2.0, 8, 10, 80)]
        loc.update(Pose2D(0, 0, 0), (0.0, 0.0), [], self.grid, landmark_observations=obs)
        self.assertEqual(loc.landmark_updates, 0)
        self.assertEqual(before, [(p.x, p.y, p.theta, p.weight) for p in loc.particles])

    def test_correct_pose_scores_higher_than_wrong_pose(self) -> None:
        loc = self.localizer((-3.2, -2.3, 0.0))
        truth = (-3.2, -2.3, 0.0)
        lm = next(l for l in self.lm_map.landmarks if l.id == "A01")
        obs = self.observation_from(truth, lm)
        good, hit_good = loc._landmark_hit(*truth, obs)
        bad, hit_bad = loc._landmark_hit(-1.5, -1.5, 1.0, obs)
        self.assertGreater(good, bad)
        self.assertGreater(hit_good, 0.9)
        self.assertLess(hit_bad, 0.1)

    def test_back_of_panel_is_not_visible(self) -> None:
        loc = self.localizer((-3.2, -2.3, 0.0))
        lm = next(l for l in self.lm_map.landmarks if l.id == "A02")   # on the south wall of the HOME room
        obs = Detection(lm.color, 0.0, 1.0, 8, 10, 80)
        _, hit = loc._landmark_hit(lm.x, lm.y - 1.0, math.pi / 2, obs)  # standing on the wrong side
        self.assertLess(hit, 1e-3)

    def test_kidnapped_cloud_is_corrected_by_landmark_injection(self) -> None:
        old_pose = (-3.2, -2.3, 0.0)
        truth = (1.0, -1.5, math.pi)           # SE room, facing west
        loc = self.localizer(old_pose)
        visible = []
        cx = truth[0] + self.camera.x_offset * math.cos(truth[2])
        cy = truth[1] + self.camera.x_offset * math.sin(truth[2])
        for lm in self.lm_map.landmarks:
            if (cx - lm.x) * math.cos(lm.normal) + (cy - lm.y) * math.sin(lm.normal) <= 0:
                continue
            b = wrap_angle(math.atan2(lm.y - cy, lm.x - cx) - truth[2])
            r = math.hypot(lm.x - cx, lm.y - cy)
            if abs(b) < 0.55 and 0.6 < r < 3.4:
                visible.append(lm)
        self.assertTrue(visible, "test pose should see a panel")
        obs = [self.observation_from(truth, visible[0])]
        for _ in range(6):
            loc.update(Pose2D(0, 0, 0), (0.0, 0.08), [], self.grid, landmark_observations=obs)
        self.assertGreater(loc.landmark_injection_count, 0)
        # some injected particle now sits on a ring through the true camera position
        near = [p for p in loc.particles
                if abs(math.hypot(p.x - visible[0].x, p.y - visible[0].y)
                       - math.hypot(truth[0] - visible[0].x, truth[1] - visible[0].y)) < 0.5]
        self.assertGreater(len(near), 20)


if __name__ == "__main__":
    unittest.main()
