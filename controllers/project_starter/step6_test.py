import json, math, random, sys, time
from math import atan2, sin, cos, pi, dist
from pathlib import Path
sys.path.insert(0, "controllers/project_starter")
sys.path.insert(0, "tools")
from occupancy_grid import OccupancyGrid
from odometry import Pose2D, wrap_angle
from navigation import WaypointFollower
from simulate_baseline import STATIC_RECTANGLES, blocker_rectangle, lidar_scan
from localization import StudentLocalizer, Particle

grid = OccupancyGrid.from_files(Path("maps/building_map.yaml"))

def fresh():
    loc = StudentLocalizer((-3.2, -2.2, 0.0)); loc.initialize(grid); return loc

# ---------- TEST 1: resampling copies the heavy particle ----------
loc = fresh()
for p in loc.particles: p.weight = 0.1 / 299
heavy = loc.particles[0]; heavy.weight = 0.9
hx, hy = heavy.x, heavy.y
loc._resample()
near = sum(1 for p in loc.particles if dist((p.x, p.y), (hx, hy)) < 0.05)
print("TEST 1: particles after resampling:", len(loc.particles))
print("  every weight equals 1/300:", all(abs(p.weight - 1/300) < 1e-12 for p in loc.particles))
print("  particles within 5 cm of the heavy one:", near, "(it held 90% of the weight)")
print("  N_eff reset to:", loc.n_eff)

# ---------- TEST 2: estimate of the starting cloud ----------
loc = fresh()
e = loc._estimate()
print(f"\nTEST 2: estimate = ({e.x:.3f}, {e.y:.3f}, {e.theta:.3f})  spread = {loc.spread:.3f} m  converged = {loc.converged}")

# ---------- TEST 3: heading is circular ----------
loc = fresh()
for i, p in enumerate(loc.particles):
    p.x, p.y, p.theta, p.weight = -3.0, -2.0, (3.1 if i % 2 else -3.1), 1 / 300
e = loc._estimate()
plain = sum(p.theta for p in loc.particles) / 300
print(f"\nTEST 3: headings +3.1 and -3.1 rad -> plain average = {plain:.2f}, our estimate = {e.theta:.2f}")

# ---------- TEST 4: two clumps ----------
loc = fresh()
for i, p in enumerate(loc.particles):
    if i < 200: p.x, p.y = -3.0 + 0.02 * (i % 5), -2.0 + 0.02 * (i % 7)
    else:       p.x, p.y = 3.0 + 0.02 * (i % 5), 2.0 + 0.02 * (i % 7)
    p.theta, p.weight = 0.0, 1 / 300
e = loc._estimate()
mx = sum(p.x for p in loc.particles) / 300; my = sum(p.y for p in loc.particles) / 300
print(f"\nTEST 4: 200 particles near (-3,-2), 100 near (3,2)")
print(f"  plain mean = ({mx:.2f}, {my:.2f})   our estimate = ({e.x:.2f}, {e.y:.2f})   converged = {loc.converged}")

# ---------- TEST 5: closed loop, robot drives the route, wheel odometry is biased ----------
def closed_loop(seconds=120, use_lidar=True, seed=1):
    cfg = json.loads(Path("config/project_config.json").read_text())
    route = [tuple(p) for p in json.loads(Path("maps/waypoints.json").read_text())["baseline_waypoints"]]
    rc, cc = cfg["robot"], cfg["controller"]
    f = WaypointFollower(rc["cruise_speed_m_s"], cc["waypoint_slowdown_distance_m"], cc["minimum_drive_speed_m_s"],
        cc["rotate_enter_heading_error_rad"], cc["rotate_exit_heading_error_rad"], cc["heading_gain"], cc["maximum_angular_speed_rad_s"])
    rng = random.Random(seed); DT = 0.032
    home = tuple(cfg["coordinate_frame"]["initial_pose"])
    truth, odo = Pose2D(*home), Pose2D(*home)
    loc = StudentLocalizer(home, use_lidar_correction=use_lidar); loc.initialize(grid)
    rects = STATIC_RECTANGLES + [blocker_rectangle()]
    active, t, prev, errs, jumps, hjumps, busy = 0, 0.0, None, [], [], [], 0.0
    rows = []
    for k in range(int(seconds / DT)):
        t += DT
        while active < len(route) and f.distance_to(truth, route[active]) <= cc["waypoint_tolerance_m"]: active += 1
        if active >= len(route): break
        v, w = f.command(truth, route[active])
        d, dth = v * DT, w * DT; mid = truth.theta + 0.5 * dth
        truth.x += d * cos(mid); truth.y += d * sin(mid); truth.theta = wrap_angle(truth.theta + dth)
        md = d * 1.03 + (rng.gauss(0, 0.0003) if d else 0.0)          # biased encoders
        mth = dth * 1.04 + (rng.gauss(0, 0.0005) if (d or dth) else 0.0)
        om = odo.theta + 0.5 * mth
        odo.x += md * cos(om); odo.y += md * sin(om); odo.theta = wrap_angle(odo.theta + mth)
        scan = lidar_scan(truth, rects, ray_count=360)
        t0 = time.perf_counter()
        est = loc.update(odo, (md, mth), scan, grid)
        busy += time.perf_counter() - t0
        errs.append((dist((est.x, est.y), (truth.x, truth.y)), dist((odo.x, odo.y), (truth.x, truth.y)),
                     abs(wrap_angle(est.theta - truth.theta))))
        if prev is not None:
            jumps.append(dist((est.x, est.y), prev[:2])); hjumps.append(abs(wrap_angle(est.theta - prev[2])))
        prev = (est.x, est.y, est.theta)
        if k % int(20 / DT) == 0:
            rows.append((t, errs[-1][0], errs[-1][1], math.degrees(errs[-1][2])))
    return loc, errs, jumps, hjumps, busy, rows

loc, errs, jumps, hjumps, busy, rows = closed_loop()
rm = lambda xs: math.sqrt(sum(x * x for x in xs) / len(xs))
print("\nTEST 5: closed loop, 120 s of driving (estimate IS returned to the controller)")
for t, em, eo, hd in rows:
    print(f"  t={t:5.1f}s  MCL error={em:.3f} m  odometry error={eo:.3f} m  heading error={hd:4.1f} deg")
print(f"  position RMSE: MCL {rm([e[0] for e in errs]):.3f} m   odometry {rm([e[1] for e in errs]):.3f} m")
print(f"  heading  RMSE: MCL {math.degrees(rm([e[2] for e in errs])):.2f} deg")
print(f"  biggest step-to-step jump of the estimate: {max(jumps)*1000:.1f} mm, {math.degrees(max(hjumps)):.2f} deg")
print(f"  resamples: {loc.resample_count}   measurement updates: {loc.measurment_updates}   avg time per update: {1000*busy/len(errs):.1f} ms")

# ---------- TEST 6: baseline switch ----------
loc_b, errs_b, *_ = closed_loop(60, use_lidar=False)
print(f"\nTEST 6: use_lidar_correction=False -> returned pose is odometry: error after 60 s = {errs_b[-1][0]:.3f} m (same as odometry {errs_b[-1][1]:.3f} m)")