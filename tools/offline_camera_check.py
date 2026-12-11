#!/usr/bin/env python3
"""Offline kidnapped-robot comparison: LiDAR-only MCL vs LiDAR + camera landmarks.

No Webots needed.  A kinematic robot moves in the occupancy grid; LiDAR scans
are ray-cast from the TRUE pose, the camera frame is rendered from the true
pose with the real pinhole projection of the panels and then run through the
real LandmarkDetector, and the real StudentLocalizer consumes both.  The robot
is teleported ("kidnapped") once; we time how long the estimate takes to get
back within 0.3 m and stay there for 2 s.

This is a sanity check and tuning aid, NOT a replacement for Webots runs: the
LiDAR/camera here have no lighting, no sensor dynamics and no blocker.  Use it
to see whether the camera helps in principle and to pick a landmark layout;
then report the Webots numbers.

Examples (from the project root):
    python3 tools/offline_camera_check.py --layout symmetric  --seeds 3
    python3 tools/offline_camera_check.py --layout asymmetric --seeds 3 --horizon 90
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controllers" / "project_starter"))

from landmark_camera import (  # noqa: E402
    CameraModel,
    LandmarkDetector,
    load_landmark_map,
    render_landmark_image,
)
from localization import StudentLocalizer  # noqa: E402
from map_layout import resolve_layout  # noqa: E402
from occupancy_grid import OccupancyGrid  # noqa: E402
from odometry import Pose2D, wrap_angle  # noqa: E402

DT = 0.032
LIDAR_X = -0.0095
BEAMS = 72


def load_world(layout_name: str):
    config = json.loads((ROOT / "config" / "project_config.json").read_text(encoding="utf-8"))
    layout = resolve_layout(config, ROOT, ["--layout", layout_name])
    grid = OccupancyGrid.from_files(layout.metadata_file, layout.grid_file)
    waypoints = json.loads(layout.waypoints_file.read_text(encoding="utf-8"))
    lm_map = load_landmark_map(ROOT / config["landmarks_file"], layout_name)
    landmarks_json = json.loads((ROOT / config["landmarks_file"]).read_text(encoding="utf-8"))
    rgb = {
        name: tuple(int(round(255 * c)) for c in spec["rgb"])
        for name, spec in landmarks_json["colors"].items()
    }
    return config, grid, waypoints, lm_map, rgb


def ray_hit(grid, x, y, angle, max_range=4.0, step=0.03):
    c, s = math.cos(angle), math.sin(angle)
    d = step
    while d <= max_range:
        if grid.world_occupied(x + d * c, y + d * s):
            return d
        d += step
    return None


def lidar_scan(grid, pose, rng):
    ox = pose[0] + LIDAR_X * math.cos(pose[2])
    oy = pose[1] + LIDAR_X * math.sin(pose[2])
    pts = []
    for i in range(BEAMS):
        a = 2 * math.pi * i / BEAMS
        d = ray_hit(grid, ox, oy, pose[2] + a)
        if d is None:
            continue
        d += rng.gauss(0.0, 0.002)
        pts.append((d * math.cos(a), d * math.sin(a)))
    return pts


def line_clear(grid, x0, y0, x1, y1, stop_short=0.12):
    dist = math.hypot(x1 - x0, y1 - y0)
    for k in range(1, int((dist - stop_short) / 0.04) + 1):
        t = k * 0.04 / dist
        if grid.world_occupied(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t):
            return False
    return True


def free_poses(grid, count, seed, clearance_cells=3):
    rng = Random(seed)
    out = []
    while len(out) < count:
        x = rng.uniform(-3.5, 3.5)
        y = rng.uniform(-2.5, 2.5)
        r0, c0 = grid.world_to_cell(x, y)
        if any(
            grid.occupied(r0 + dr, c0 + dc)
            for dr in range(-clearance_cells, clearance_cells + 1)
            for dc in range(-clearance_cells, clearance_cells + 1)
        ):
            continue
        out.append((x, y, rng.uniform(-math.pi, math.pi)))
    return out


def run_trial(args):
    layout_name, kidnap_pose, seed, use_camera, horizon_s, localizer_overrides, *rest = args
    scenario = rest[0] if rest else "kidnap"
    config, grid, waypoints, lm_map, rgb = load_world(layout_name)
    cam_cfg = config["camera"]
    rng = Random(1000 + seed)
    home = tuple(waypoints.get("initial_pose", config["coordinate_frame"]["initial_pose"]))
    truth = list(home)
    loc_cfg = config["localization"]
    loc = StudentLocalizer(
        home,
        loc_cfg["particle_count_recommendation"],
        initial_position_std=loc_cfg["initial_position_std_m"],
        initial_heading_std=loc_cfg["initial_heading_std_rad"],
        use_lidar_correction=True,
        seed=seed,
    )
    for key, value in (localizer_overrides or {}).items():
        setattr(loc, key, value)
    loc.initialize(grid)
    if scenario == "global":
        # Uncertain start: uniform belief over free space, robot somewhere unknown.
        loc.particles = [loc._random_particle() for _ in range(loc.particle_count)]
        truth = list(kidnap_pose)

    model = CameraModel(cam_cfg["width"], cam_cfg["height"], cam_cfg["field_of_view_rad"],
                        cam_cfg["position_in_robot_m"][0])
    detector = LandmarkDetector(
        model, lm_map.hues_deg, lm_map.panel_height_m,
        min_saturation=cam_cfg["min_saturation"], min_value=cam_cfg["min_value"],
        hue_tolerance_deg=cam_cfg["hue_tolerance_deg"], min_blob_pixels=cam_cfg["min_blob_pixels"],
        max_range_m=cam_cfg["max_range_m"],
    )
    if use_camera:
        loc.set_landmarks(lm_map.landmarks, camera_x_offset=model.x_offset)
    every = cam_cfg["process_every_steps"]

    kidnap_step = 1 if scenario == "global" else int(6.0 / DT)
    err_sq, err_n, err_max = 0.0, 0, 0.0
    total_steps = kidnap_step + int(horizon_s / DT)
    turning = 0
    recovered_at = None
    streak_start = None
    kidnapped_t = None
    max_detections = 0

    for step in range(1, total_steps + 1):
        if step == kidnap_step:
            if scenario == "kidnap":
                truth = list(kidnap_pose)
            kidnapped_t = step * DT
        # --- behaviour: spin while lost, otherwise wander and turn away from walls
        front = ray_hit(grid, truth[0], truth[1], truth[2], max_range=0.45) if step > 1 else None
        if not loc.converged:
            v, w = 0.0, 0.6
        elif turning > 0 or front is not None:
            v, w = 0.0, 0.7
            turning = turning - 1 if turning > 0 else 20
        else:
            v, w = 0.09, 0.0
        dist = v * DT
        rot = w * DT
        mid = truth[2] + 0.5 * rot
        truth[0] += dist * math.cos(mid)
        truth[1] += dist * math.sin(mid)
        truth[2] = wrap_angle(truth[2] + rot)
        d_meas = dist * (1 + rng.gauss(0, 0.01))
        r_meas = rot * (1 + rng.gauss(0, 0.01))

        scan = lidar_scan(grid, truth, rng)
        observations = None
        if use_camera and step % every == 0:
            cx = truth[0] + model.x_offset * math.cos(truth[2])
            cy = truth[1] + model.x_offset * math.sin(truth[2])
            image = render_landmark_image(
                model, lm_map.landmarks, lm_map, cx, cy, truth[2], rgb,
                visible=lambda lm: line_clear(grid, cx, cy, lm.x, lm.y),
            )
            observations = detector.detect(image)
            max_detections = max(max_detections, len(observations))
        est = loc.update(Pose2D(0, 0, 0), (d_meas, r_meas), scan, grid, landmark_observations=observations)

        if scenario == "tracking" and step > kidnap_step:
            err = math.hypot(est.x - truth[0], est.y - truth[1])
            err_sq += err * err
            err_n += 1
            err_max = max(err_max, err)
        if scenario != "tracking" and kidnapped_t is not None and step >= kidnap_step:
            err = math.hypot(est.x - truth[0], est.y - truth[1])
            t = step * DT
            if err < 0.3:
                if streak_start is None:
                    streak_start = t
                if t - streak_start >= 2.0 and recovered_at is None:
                    recovered_at = streak_start - kidnapped_t
                    break
            else:
                streak_start = None
    if scenario == "tracking":
        return math.sqrt(err_sq / max(1, err_n)), loc.landmark_injection_count, err_max
    return recovered_at, loc.landmark_injection_count, loc.landmark_updates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="asymmetric", choices=["symmetric", "asymmetric"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--poses", type=int, default=4, help="random kidnap poses (plus the fixed K pose)")
    ap.add_argument("--horizon", type=float, default=90.0, help="seconds allowed to recover")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--scenario", default="kidnap", choices=["kidnap", "global", "tracking"],
                    help="kidnap: teleport once; global: uniform initial belief; tracking: no disturbance (RMSE)")
    args = ap.parse_args()

    _, grid, waypoints, _, _ = load_world(args.layout)
    poses = [tuple(waypoints.get("kidnap_pose", (0.9, -2.1, math.pi)))] + free_poses(grid, args.poses, seed=7)
    jobs = []
    for pi, pose in enumerate(poses):
        for seed in range(1, args.seeds + 1):
            for cam in (False, True):
                jobs.append((args.layout, pose, seed, cam, args.horizon, None, args.scenario))
    with Pool(args.workers) as pool:
        results = pool.map(run_trial, jobs)

    rows = {False: [], True: []}
    for job, res in zip(jobs, results):
        rows[job[3]].append(res[0])
    if args.scenario == "tracking":
        print(f"\nTracking (no disturbance), layout {args.layout}, {args.horizon:.0f} s, {args.seeds} seeds")
        for cam, label in ((False, "LiDAR only"), (True, "LiDAR + camera")):
            vals = [res for job, res in zip(jobs, results) if job[3] == cam]
            seen = {}
            rm = [v[0] for v in vals]
            print(f"  {label:<15} mean RMSE {statistics.mean(rm):.3f} m   worst max error {max(v[2] for v in vals):.3f} m")
        return 0
    print(f"\nLayout: {args.layout}   kidnap poses: {len(poses)}   seeds: {args.seeds}   horizon: {args.horizon:.0f} s")
    for cam, label in ((False, "LiDAR only"), (True, "LiDAR + camera")):
        ok = [t for t in rows[cam] if t is not None]
        n = len(rows[cam])
        med = f"{statistics.median(ok):6.1f} s" if ok else "   n/a"
        mean = f"{statistics.mean(ok):6.1f} s" if ok else "   n/a"
        print(f"  {label:<15} recovered {len(ok):2d}/{n:2d}   median {med}   mean {mean}")
    print("\nPer trial (pose index, seed): LiDAR-only s | camera s")
    k = 0
    for pi, pose in enumerate(poses):
        for seed in range(1, args.seeds + 1):
            a, b = results[k][0], results[k + 1][0]
            fa = "fail" if a is None else f"{a:5.1f}"
            fb = "fail" if b is None else f"{b:5.1f}"
            print(f"  pose {pi} ({pose[0]:5.2f},{pose[1]:5.2f}) seed {seed}: {fa:>5} | {fb:>5}   injections={results[k + 1][1]}")
            k += 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
