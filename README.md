# CMPE 185 Autonomous Indoor Delivery: LiDAR Particle-Filter Localization, A* Planning, and Camera-Landmark Fusion

San José State University, CMPE 185 Autonomous Mobile Robots, Fall 2026 (Dr. Wencen Wu)

**Team:** Aahil Shaikh, Hemang Mehra
**Repository:** https://github.com/AahilShaikh/CMPE_185_Final_Project

An e-puck2 in Webots R2025a starts from an uncertain pose, visits goals A → B → C in order,
returns HOME, handles an unmapped obstacle, and recovers from a pose change ("kidnapped robot").
The controller uses only wheel encoders and 2D LiDAR (plus the camera for the extension); it never
reads ground truth.

## 1. What is implemented

| Stage | Where | What it does |
|---|---|---|
| Localization | `controllers/project_starter/localization.py` | Monte Carlo Localization: noisy differential-drive motion model, LiDAR likelihood-field scoring against the static map, effective-sample-size monitoring with conditional resampling, densest-cluster pose estimate, random-particle injection and pose-jump detection for kidnapped-robot recovery |
| Global planning | `controllers/project_starter/planning.py`, `project_starter.py` | A* on an inflated grid (no diagonal corner cutting, empty result when no path exists); the grid is rebuilt with unmapped LiDAR points; the route is simplified into metric waypoints |
| Avoidance and replanning | `controllers/project_starter/project_starter.py`, `navigation.py` | Potential-field avoidance of unmapped obstacles, replanning when progress stalls or after the filter re-localizes; the robot spins in place while the belief has not converged |
| Extension | `controllers/project_starter/landmark_camera.py`, `localization.py` | A forward camera detects colored wall panels (known map positions); landmark bearings and ranges weight the particles and re-seed them after a kidnapping |
| Baseline comparison | `config/project_config.json` | `localization.mode = "odometry_baseline"` returns pure encoder odometry; `"mcl"` returns the filter estimate |

The Supervisor, maps, reference traces, and most tools come from the provided course package.

## 2. Requirements (everything needed to run)

- **Webots R2025a** (the worlds are written for R2025a; other versions are untested).
- **Python 3** as configured in Webots (developed and tested with Python 3.12).
- **No third-party Python packages** are needed to run the controllers, tools, or tests.
  `matplotlib` is optional and only used for plots by `tools/analyze_run.py` and `tools/plot_expected_route.py`.
- **Internet access the first time a world is opened.** Each world references the official, version-pinned
  e-puck PROTO on `raw.githubusercontent.com`; Webots downloads and caches it. After that the project
  runs offline.
- The camera and its landmark panels are defined inside the `.wbt` files. No extra assets, models, or
  downloads are required.

## 3. Setup

1. Clone or extract the **complete** repository. Keep the folder structure intact. In particular, always keep
   whole `controllers/`, `config/`, `maps/`, `worlds/` and `tools/` folders (see Troubleshooting).
2. Install Webots R2025a and make sure Webots uses a Python 3 interpreter
   (`Webots > Preferences > General > Python command`, for example `python3` or the full path to it).
3. From the project root, run the offline checks. They need no Webots:

   ```bash
   python3 tools/validate_project.py          # prints: Static project validation passed.
   python3 -m unittest discover -s tests -v   # 44 tests, all OK
   python3 tools/simulate_baseline.py         # prints JSON containing "passed": true
   ```

## 4. Running the simulation in Webots

1. Open one of the two worlds (File > Open World):
   - `worlds/cmpe185_asymmetric.wbt`: non-symmetric layout (different room sizes, offset doors, a pillar,
     stubs and an alcove). Passes `--layout asymmetric` to both controllers.
   - `worlds/cmpe185_indoor_delivery.wbt`: the original symmetric layout (`symmetric` is the default layout).

   The map, goals, start pose, blocker positions, kidnap pose, and camera landmarks all switch with the world,
   so no other file needs editing.

   We built the asymmetric world while exploring how much of the localization difficulty comes from the
   symmetric map. It is not used for any results in the report: every reported experiment ran in
   `worlds/cmpe185_indoor_delivery.wbt` (Section 8).
2. Reset the simulation (so both controllers restart), then press Run. The first run needs internet access (Section 2).
3. Controller console output should include a `Run settings: planning=astar, localization=mcl, seed=...` line and
   `Camera fusion: on (N landmarks, 96x72 px, ...)`. The Supervisor prints `Evaluation log: results/run_YYYYMMDD_HHMMSS.csv`.
4. For the untouched nominal run, do not press `1`, `2`, `3`, `K`, `L` or `N`. The robot should follow
   HOME → A → B → C → HOME and stop.
5. Each run writes `results/run_YYYYMMDD_HHMMSS.csv` (the `results/` folder is created automatically).

### Keyboard controls (click the Webots 3D view first)

| Key | Action |
|---|---|
| `1`, `2`, `3` | Move the unmapped red obstacle to test position 1, 2, or 3 |
| `K` | Kidnap: move the robot to a fixed pose (set per layout) |
| `L` | Move the robot to a random free pose and heading, at least 1 m from where it was |
| `N` | Start a new CSV log |
| `H` | Print the controls |

## 5. Evaluation scenarios

| Scenario | How to run |
|---|---|
| Nominal | Default world, blocker at position 1, no keys |
| Uncertain start | Widen the initial belief in `config/project_config.json`: increase `localization.initial_position_std_m` and `initial_heading_std_rad`, then reset and run |
| Blocked route | Press `2` or `3` (or move the blocker after planning) during the mission |
| Kidnapped robot | Press `K` (fixed pose) or `L` (random pose) while the robot is moving |
| Method comparison | Set `localization.mode` to `"odometry_baseline"` for encoder odometry only, or `"mcl"` for LiDAR-corrected localization |
| Camera on/off | Set `localization.use_camera` to `false` (LiDAR-only) or `true` (LiDAR + camera) |

Use `evaluation.random_relocation_seed` to make the `L` pose sequence repeatable (default `null` picks a new
seed every run; the seed used is printed to the console). The particle filter seed is `localization.seed`.
Record the seeds and settings for every trial. After changing the config, reset the simulation so the controllers reload it.

## 6. Configuration (`config/project_config.json`)

| Key | Meaning |
|---|---|
| `controller.planning_mode` | `"astar"` (A* + avoidance + replanning) or any other value for the provided waypoint follower |
| `localization.mode` | `"mcl"` or `"odometry_baseline"` |
| `localization.particle_count_recommendation` | Number of particles (default 300) |
| `localization.initial_position_std_m`, `initial_heading_std_rad` | Spread of the initial belief around the configured start pose |
| `localization.seed` | Random seed of the particle filter |
| `localization.use_camera` | Enable camera landmark fusion |
| `camera.*` | Camera resolution, field of view, detection thresholds, processing rate |
| `landmarks_file` | Landmark panel positions and colors (`config/landmarks.json`) |
| `evaluation.*` | Goal tolerance, collision debounce, logging rate, relocation seed and limits |
| `map.layouts` | Map, grid, and waypoint files per layout |

If the loaded world has no `landmark_camera` device, the controller prints a message and runs LiDAR-only.

## 7. Analyzing a run

```bash
python3 tools/check_run_health.py results/run_YYYYMMDD_HHMMSS.csv --require-complete
python3 tools/analyze_run.py results/run_YYYYMMDD_HHMMSS.csv     # summary; plots if matplotlib is installed
```

Without a file argument, `tools/analyze_run.py` uses the newest `results/run_*.csv`. Note that `.gitignore` excludes
`results/run_*.csv`; copy the experiment CSVs you want to submit to another folder (or edit `.gitignore`).

## 8. Reported experiments

Everything behind the tables and figures in the report is in `experiments/`.

### Settings

- World: `worlds/cmpe185_indoor_delivery.wbt` (symmetric layout), Webots R2025a, 32 ms time step.
- Seeds 1 to 5. For seed `N`, set `localization.seed` to `N` in `config/project_config.json` and add
  `randomSeed N` to the `WorldInfo` node of the world (below `basicTimeStep 32`).
- Time limit: 1200 s of simulated time. Goal tolerance: 0.20 m (`evaluation.position_goal_tolerance_m`).
- Each system runs each scenario once per seed: 5 trials per system and scenario.

| System | `controller.planning_mode` | `localization.mode` | Code |
|---|---|---|---|
| Baseline (encoder odometry) | `"provided_waypoints"` | `"odometry_baseline"` | current |
| Our approach (MCL + camera every frame) | `"astar"` | `"mcl"`, `use_camera: true` | current (`3f9b5c7`) |
| Ablation: LiDAR only | `"astar"` | `"mcl"` | commit `6204ec1` with `QUALITY_BEAM_FRACTION = 1.0` in `localization.py` |
| Ablation: camera with 2 cm gate | `"astar"` | `"mcl"`, `use_camera: true` | commit `8ea4905` with `QUALITY_BEAM_FRACTION = 1.0` (camera gate `LM_MIN_MOTION_M = 0.02`, `LM_MIN_ROT = 0.05`) |

| Scenario | Initial belief std (`initial_position_std_m`, `initial_heading_std_rad`) | Event |
|---|---|---|
| Nominal | 0.45, 0.50 | None; blocker stays at position 1 |
| Uncertain start | 1.0, 1.0 | Robot starts at (-2.8, -1.9, 0.6) instead of (-3.2, -2.2, 0): set the robot's `translation -2.8 -1.9 0` and `rotation 0 0 1 0.6` in the world |
| Blocked route | 0.45, 0.50 | Blocker moved to position 2 (key `2`) at t = 5 s |
| Kidnapped robot | 0.45, 0.50 | Kidnap to the fixed pose (0.9, -2.1, pi) (key `K`) at t = 90 s |

### Files

| Path | Contents |
|---|---|
| `experiments/data/` | Evaluation Supervisor CSV of every run of the baseline and our approach (40 runs) |
| `experiments/data_v2/data/`, `experiments/data_v3/data/` | The same 40 runs for the LiDAR-only and 2 cm camera gate ablations |
| `experiments/run_log.csv` (and `data_v2/run_log_v2.csv`, `data_v3/run_log_v3.csv`) | Which CSV belongs to which system, scenario, and seed |
| `experiments/code_version.txt` (and the `_v2`, `_v3` versions) | Commit and settings used for each data set |
| `experiments/results_trials.csv`, `results_summary.csv` (and the `_v2`, `_v3` versions) | Metrics per run and per system and scenario (report Tables II and IV; the ablation versions give Table III) |
| `experiments/debug/` | Evaluation log and particle-filter trace of the 2 cm camera gate failure (nominal, seed 4) behind Fig. 5. The trace came from a one-off instrumented run and cannot be regenerated with the code in this repository |
| `experiments/figures/` | Report figures: `fig1_architecture.png` to `fig5_false_jump_2cm_gate_nominal_s4.png` match Figs. 1 to 5; `extra_trajectories_nominal_s1.png` is not in the report |

Metrics are defined in the docstring of `experiments/summarize.py` (success, completion time, recovery time, RMSE).
To recompute the results and figures from the logs, run from the project root:

```bash
python3 experiments/summarize.py      # writes experiments/results_trials.csv and results_summary.csv
python3 experiments/make_figures.py   # writes experiments/figures/ (needs matplotlib)
```

## 9. Repository layout

```
worlds/        Webots worlds (symmetric original and asymmetric variant), with camera and panels
controllers/
  project_starter/        robot controller: odometry, MCL, A*, avoidance, camera detector, display
  evaluation_supervisor/  public ground-truth logger and keyboard controls (do not modify for evaluated runs)
maps/          occupancy grids, metadata, goals, and waypoints for both layouts
config/        project_config.json (all parameters), landmarks.json (camera landmarks)
tools/         validation, offline simulation, run analysis, layout and landmark generators
tests/         unit and integration tests (44)
reference/     expected baseline route and trace from the provided package
docs/          assignment, baseline validation, drive model, A* pseudocode
results/       evaluation CSV logs (created at run time)
experiments/   logs, results, figures, and analysis scripts for the report (Section 8)
VERSION
```

### Offline tools

| Command | Purpose |
|---|---|
| `python3 tools/validate_project.py` | Static checks of world, map, and configuration consistency |
| `python3 tools/simulate_baseline.py` | Deterministic controller-in-the-loop check of the provided baseline |
| `python3 tools/offline_camera_check.py --layout asymmetric --seeds 2 --poses 3` | Offline kidnap comparison, LiDAR-only vs LiDAR + camera (idealized sensors, not Webots) |
| `python3 tools/landmark_coverage.py --layout asymmetric` | Fraction of poses from which the camera sees a landmark |
| `python3 tools/generate_asymmetric_layout.py` | Regenerate the asymmetric map files and world (re-applies camera panels) |
| `python3 tools/generate_landmarks.py` then `python3 tools/add_camera_landmarks.py` | Regenerate `landmarks.json`, then patch the camera and panels into both worlds (`--check` reports stale worlds) |

## 10. Information used by the controller

Allowed inputs: wheel encoder angles, 2D LiDAR point cloud, the static occupancy map, the destination sequence,
robot and map parameters, and the landmark camera frames (landmark positions are map knowledge loaded from
`config/landmarks.json`). The controller does not use GPS or ground-truth pose, Supervisor calls, the evaluation
CSV, manual driving, or a route tuned to a hidden test. The Supervisor records ground truth, counts contacts, moves
the blocker, and relocates the robot, but never sends pose truth to the controller.

## 11. Coordinate frames and drive model

- World frame is ENU: `x` right, `y` up on the map, `z` vertical. `theta = 0` points along `+x`, counterclockwise positive.
- Robot, LiDAR, and camera use FLU: local `+x` forward, `+y` left, `+z` up. LiDAR points are already `(x_forward, y_left)`.
- e-puck2: wheel radius 0.0200 m, effective track width 0.0574 m (calibrated; used for both odometry and control),
  body radius 0.037 m, baseline cruise speed 0.09 m/s. See `docs/drive_model_and_expected_behavior.md`.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'coordinate_frames'`, or `Could not find controller file: evaluation_supervisor` | Part of `controllers/` is missing, usually because a folder was replaced instead of merged when copying files. Restore the missing files from the repository (`git ls-files --deleted \| xargs git checkout --`) or re-extract the full ZIP. |
| Webots cannot load the e-puck PROTO | No internet on first load. Connect once so Webots can cache it. |
| Controller starts with the wrong Python or fails to import | Set `Webots > Preferences > General > Python command` to a Python 3 interpreter. |
| Console says `no 'landmark_camera' device` | The opened world lacks the camera; run `python3 tools/add_camera_landmarks.py`. The controller still runs LiDAR-only. |
| Tests report `out of date` worlds | Run `python3 tools/add_camera_landmarks.py` and re-run the tests. |
| Config change has no effect | Reset the simulation so the controllers restart and reload `project_config.json`. |
