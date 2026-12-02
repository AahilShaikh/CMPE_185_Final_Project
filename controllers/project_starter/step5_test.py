import sys
from math import atan2, sin, cos, exp, pi, dist
from pathlib import Path
sys.path.insert(0, "controllers/project_starter")
sys.path.insert(0, "tools")
from occupancy_grid import OccupancyGrid
from odometry import Pose2D
from simulate_baseline import STATIC_RECTANGLES, blocker_rectangle, lidar_scan
from localization import StudentLocalizer

grid = OccupancyGrid.from_files(Path("maps/building_map.yaml"))
loc = StudentLocalizer((-3.2, -2.2, 0.0))
loc.initialize(grid)

# ---------- TEST 1: how does the score change as a pose gets worse? ----------
scan = lidar_scan(Pose2D(-3.2, -2.2, 0.0), STATIC_RECTANGLES, ray_count=360)  # robot truly at HOME
beams = loc._select_beams(scan)
print("TEST 1: scan points", len(scan), "-> beams used", len(beams))
for name, pose in [("true pose", (-3.2, -2.2, 0.0)),
                   ("0.05 m off in x", (-3.15, -2.2, 0.0)),
                   ("0.10 m off in x", (-3.1, -2.2, 0.0)),
                   ("0.20 m off in x", (-3.0, -2.2, 0.0)),
                   ("0.40 m off in x", (-2.8, -2.2, 0.0)),
                   ("0.10 rad off heading", (-3.2, -2.2, 0.1)),
                   ("0.50 rad off heading", (-3.2, -2.2, 0.5)),
                   ("a different room", (-1.0, -1.5, 0.0)),
                   ("180-degree twin", (3.2, 2.2, pi))]:
    ll = loc._log_likelihood(*pose, beams)
    print(f"  {name:22s} total log = {ll:7.2f}   per-beam match = {exp(ll / len(beams)):.3f}")

# ---------- TEST 2: an unmapped obstacle in view ----------
print("\nTEST 2: robot truly at (-1.0, 0.0, 0), facing the 0.45 m blocker at (0, 0)")
for label, rects in [("no blocker", STATIC_RECTANGLES),
                     ("blocker present", STATIC_RECTANGLES + [blocker_rectangle()])]:
    b = loc._select_beams(lidar_scan(Pose2D(-1.0, 0.0, 0.0), rects, ray_count=360))
    row = {n: loc._log_likelihood(*p, b) for n, p in
           [("true", (-1.0, 0.0, 0.0)), ("0.3 m ahead", (-0.7, 0.0, 0.0)),
            ("0.3 m sideways", (-1.0, 0.3, 0.0)), ("0.3 rad off", (-1.0, 0.0, 0.3))]}
    print(f"  {label:16s}", "  ".join(f"{n} = {v:7.2f}" for n, v in row.items()))

# ---------- TEST 3: one full measurement update ----------
truth = (-3.2, -2.2)
loc = StudentLocalizer((-3.2, -2.2, 0.0)); loc.initialize(grid)
print("\nTEST 3: before: N_eff =", round(loc.n_eff, 1))
loc._measure(scan)
wx = sum(p.weight * p.x for p in loc.particles)
wy = sum(p.weight * p.y for p in loc.particles)
best = max(loc.particles, key=lambda p: p.weight)
print(f"  after : N_eff = {loc.n_eff:.1f}   weights sum to {sum(p.weight for p in loc.particles):.6f}")
print(f"  weighted-mean error = {dist((wx, wy), truth):.3f} m   match quality w_avg = {loc.w_avg:.3f}")
print(f"  best particle = ({best.x:.2f}, {best.y:.2f}, {best.theta:.2f}) with weight {best.weight:.3f}")

# ---------- TEST 4: why we need resampling ----------
print("\nTEST 4: score the same scan again and again (no resampling yet)")
for k in range(2, 6):
    loc._measure(scan)
    print(f"  after {k} updates: N_eff = {loc.n_eff:.2f}")

# ---------- TEST 5: the movement gate ----------
print("\nTEST 5: how many measurement updates happen in 100 control steps?")
for label, (d, r) in [("driving 3 mm/step", (0.003, 0.0)),
                      ("turning 0.0176 rad/step", (0.0, 0.0176)),
                      ("standing still", (0.0, 0.0))]:
    l = StudentLocalizer((-3.2, -2.2, 0.0)); l.initialize(grid)
    for _ in range(100):
        l.update(Pose2D(0, 0, 0), (d, r), scan, grid)
    print(f"  {label:24s} -> {l.measurment_updates}")