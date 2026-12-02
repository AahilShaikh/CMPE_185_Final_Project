import json, math, random, sys, time
from math import cos, sin, pi, dist
from pathlib import Path
sys.path.insert(0, "controllers/project_starter")
sys.path.insert(0, "tools")
from occupancy_grid import OccupancyGrid
from odometry import Pose2D, wrap_angle
from navigation import WaypointFollower
from simulate_baseline import STATIC_RECTANGLES, blocker_rectangle, lidar_scan
from localization import StudentLocalizer, Particle

grid = OccupancyGrid.from_files(Path("maps/building_map.yaml"))
KIDNAP_POSE = (0.9, -2.1, pi)        # the pose the Supervisor's K key uses

def fresh():
    loc = StudentLocalizer((-3.2, -2.2, 0.0)); loc.initialize(grid); return loc

def drive(seconds, seed=1, kidnap_at=None, ray_count=90):
    """Simulated robot follows the route with biased wheel odometry; returns a log."""
    cfg = json.loads(Path("config/project_config.json").read_text())
    route = [tuple(p) for p in json.loads(Path("maps/waypoints.json").read_text())["baseline_waypoints"]]
    rc, cc = cfg["robot"], cfg["controller"]
    f = WaypointFollower(rc["cruise_speed_m_s"], cc["waypoint_slowdown_distance_m"], cc["minimum_drive_speed_m_s"],
        cc["rotate_enter_heading_error_rad"], cc["rotate_exit_heading_error_rad"], cc["heading_gain"], cc["maximum_angular_speed_rad_s"])
    rng = random.Random(seed); DT = 0.032
    home = tuple(cfg["coordinate_frame"]["initial_pose"])
    truth, odo = Pose2D(*home), Pose2D(*home)
    loc = StudentLocalizer(home); loc.initialize(grid)
    rects = STATIC_RECTANGLES + [blocker_rectangle()]
    active, t, kidnapped, kid_t, recovered_at, errs = 0, 0.0, False, None, None, []
    for k in range(int(seconds / DT)):
        t += DT
        if kidnap_at is not None and not kidnapped and t >= kidnap_at:
            kidnapped, kid_t = True, t
            truth = Pose2D(*KIDNAP_POSE); active = 16        # keep the simulated driver sensible
        while active < len(route) and f.distance_to(truth, route[active]) <= cc["waypoint_tolerance_m"]: active += 1
        if active >= len(route): break
        v, w = f.command(truth, route[active])
        d, dth = v * DT, w * DT; mid = truth.theta + 0.5 * dth
        truth.x += d * cos(mid); truth.y += d * sin(mid); truth.theta = wrap_angle(truth.theta + dth)
        md = d * 1.03 + (rng.gauss(0, 0.0003) if d else 0.0)
        mth = dth * 1.04 + (rng.gauss(0, 0.0005) if (d or dth) else 0.0)
        om = odo.theta + 0.5 * mth
        odo.x += md * cos(om); odo.y += md * sin(om); odo.theta = wrap_angle(odo.theta + mth)
        est = loc.update(odo, (md, mth), lidar_scan(truth, rects, ray_count=ray_count), grid)
        e = dist((est.x, est.y), (truth.x, truth.y)); errs.append(e)
        if kidnapped and recovered_at is None and t > kid_t + 0.5 and loc.converged and e < 0.2:
            recovered_at = t - kid_t
    return loc, errs, truth, est

# ---------- TEST 1: the recovery statistics ----------
loc = fresh()
def feed(value, n):
    for _ in range(n):
        loc.w_avg = value; loc._update_recovery_statistics()
print("TEST 1: match quality (w_avg) fed to the detector")
feed(0.95, 100);  print(f"  steady 0.95 for 100 updates     -> inject probability {loc.p_random:.2f}")
feed(0.85, 10);   print(f"  dip to 0.85 (blocker nearby)     -> inject probability {loc.p_random:.2f}   (should stay 0)")
feed(0.30, 10);   print(f"  collapse to 0.30 (kidnapped)     -> inject probability {loc.p_random:.2f}")
n = 0
while loc.p_random > 0 and n < 500: feed(0.30, 1); n += 1
print(f"  injection stays on for about {n + 10} more updates, then switches off")

# ---------- TEST 2: injection ----------
loc = fresh()
for p in loc.particles: p.x, p.y, p.theta = -3.0, -2.0, 0.0
loc._resample(0.5)
far = sum(1 for p in loc.particles if dist((p.x, p.y), (-3.0, -2.0)) > 0.5)
print(f"\nTEST 2: resample with 50% injection -> {far} of {len(loc.particles)} particles now lie more than 0.5 m away")
print("  any injected particle inside a wall:", any(grid.world_occupied(p.x, p.y) for p in loc.particles))
print("  injection_count:", loc.injection_count)

# ---------- TEST 3: the pose-jump flag ----------
loc = fresh()
def step_to(x, y, th, rotation=0.0):
    loc.particles = [Particle(x, y, th, 1 / 300) for _ in range(300)]   # 300 separate particles
    loc.update(Pose2D(0, 0, 0), (0.0, rotation), [], grid)
step_to(-3.2, -2.2, 0.0); step_to(-3.19, -2.2, 0.0); print("\nTEST 3: 1 cm step -> jump_count =", loc.jump_count)
step_to(-3.19, -2.2, 0.0 + 0.0176, 0.0176);            print("  spinning 0.0176 rad (matches the wheels) -> jump_count =", loc.jump_count)
step_to(0.9, -2.1, pi);                                 print("  teleport to (0.9, -2.1, pi) -> jump_count =", loc.jump_count, " pose_jumped =", loc.pose_jumped)

# ---------- TEST 4: no false alarms on a normal run ----------
loc, errs, *_ = drive(200)
rm = math.sqrt(sum(e * e for e in errs) / len(errs))
print(f"\nTEST 4: 200 s normal drive past the blocker: RMSE {rm:.3f} m, injections {loc.injection_count}, pose jumps {loc.jump_count}")

# ---------- TEST 5: kidnapped robot ----------
print("\nTEST 5: robot is teleported to (0.9, -2.1, pi) at t = 60 s; where does the estimate end up?")
for seed in (1, 2, 3, 4):
    loc, errs, truth, est = drive(150, seed=seed, kidnap_at=60.0)
    to_truth = dist((est.x, est.y), (truth.x, truth.y))
    to_twin = dist((est.x, est.y), (-truth.x, -truth.y))      # the map's 180-degree twin
    outcome = "TRUE pose" if to_truth < 0.3 else ("180-deg TWIN" if to_twin < 0.3 else "LOST")
    print(f"  seed {seed}: ends on {outcome:13s} injections {loc.injection_count:3d}   pose jumps {loc.jump_count}")