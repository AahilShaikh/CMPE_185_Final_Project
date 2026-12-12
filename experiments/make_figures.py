"""Make the report figures from the experiment CSVs.

Usage (from the project root):
    python experiments/make_figures.py

Inputs:
  experiments/data/            final runs (v4: LiDAR + camera, camera update every frame)
  experiments/data_v2/data/    LiDAR-only MCL runs (v2)
  experiments/data_v3/data/    LiDAR + camera with the 2 cm camera gate (v3)
  experiments/debug/           filter-stage log of the v3 nominal seed 4 failure
Outputs: experiments/figures/*.png
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = EXP / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "controllers" / "project_starter"))
from landmark_camera import load_landmark_map  # noqa: E402

V2 = EXP / "data_v2" / "data"
V3 = EXP / "data_v3" / "data"
V4 = EXP / "data"
plt.rcParams.update({"font.size": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def col(rows, key):
    return [float(r[key]) for r in rows]


# ---------------------------------------------------------------- 1. map
def fig_map() -> None:
    grid = [[int(v) for v in row] for row in csv.reader((ROOT / "maps" / "building_map.csv").open())]
    res, ox, oy = 0.1, -4.0, -3.0
    h, w = len(grid), len(grid[0])
    occ = [[1 if grid[r][c] >= 100 else 0 for c in range(w)] for r in range(h)]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.imshow(occ, cmap="Greys", extent=(ox, ox + w * res, oy, oy + h * res), origin="upper", vmin=0, vmax=1.4)

    run = load(V4 / "mcl_nominal_s1.csv")
    ax.plot(col(run, "gt_x_m"), col(run, "gt_y_m"), color="0.45", lw=1.2, label="Robot path (our approach, nominal seed 1)")

    lm_map = load_landmark_map(ROOT / "config" / "landmarks.json", "symmetric")
    lm_colors = {"yellow": "#e6c800", "lime": "#8fd400", "cyan": "#00b3b3", "violet": "#6a1aff", "magenta": "#d4009f"}
    for lm in lm_map.landmarks:
        ax.plot(lm.x, lm.y, "s", ms=6, color=lm_colors[lm.color], mec="k", mew=0.5)
    ax.plot([], [], "s", color="#00b3b3", mec="k", mew=0.5, label="Camera landmark panels (by color)")

    wp = json.loads((ROOT / "maps" / "waypoints.json").read_text(encoding="utf-8"))
    goals = [wp["home"]] + wp["delivery_goals"]
    for g in goals:
        x, y = g["position"]
        ax.plot(x, y, "o", ms=11, mfc="none", mec="k", mew=1.4)
        ax.annotate(g["name"], (x, y), xytext=(6, 6), textcoords="offset points", fontweight="bold")

    ax.annotate("", xy=(0.25, 0.38), xytext=(0.0, 0.38), arrowprops=dict(arrowstyle="->", color="tab:green", lw=2))
    ax.plot(0.0, 0.38, "o", color="tab:green", ms=7, label="True pose before the false jump (2 cm gated camera)")
    ax.annotate("", xy=(3.71, 0.44), xytext=(3.71, 0.69), arrowprops=dict(arrowstyle="->", color="tab:red", lw=2))
    ax.plot(3.71, 0.69, "X", color="tab:red", ms=9, label="Look-alike pose it jumped to (2 cm gated camera)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    fig.savefig(OUT / "fig2_map.png")
    plt.close(fig)


# ------------------------------------------------- 2. trajectories + error
def fig_trajectory_and_error() -> None:
    base = load(V4 / "baseline_nominal_s1.csv")
    mcl = load(V4 / "mcl_nominal_s1.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, run, title in ((axes[0], base, "Baseline"), (axes[1], mcl, "Our approach")):
        ax.plot(col(run, "gt_x_m"), col(run, "gt_y_m"), "k-", lw=1.4, label="Ground truth")
        ax.plot(col(run, "est_x_m"), col(run, "est_y_m"), "--", color="tab:red" if run is base else "tab:blue",
                lw=1.2, label="Estimate")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-4, 4)
        ax.set_ylim(-3, 3)
        ax.set_xlabel("x (m)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("y (m)")
    fig.savefig(OUT / "extra_trajectories_nominal_s1.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(col(base, "time_s"), col(base, "position_error_m"), color="tab:red", label="Baseline")
    ax.plot(col(mcl, "time_s"), col(mcl, "position_error_m"), color="tab:blue", label="Our approach")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position error (m)")
    ax.set_xlim(0, max(col(mcl, "time_s")))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(OUT / "fig3_position_error_nominal_s1.png")
    plt.close(fig)


# ---------------------------------------------------------- 3. kidnap
def fig_kidnap() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for ax, folder, title in ((axes[0], V2, "LiDAR only"),
                              (axes[1], V3, "2 cm gated camera"),
                              (axes[2], V4, "Our approach")):
        for seed in range(1, 6):
            run = load(folder / f"mcl_kidnap_s{seed}.csv")
            ax.plot(col(run, "time_s"), col(run, "position_error_m"), lw=1, label=f"seed {seed}")
        ax.axvline(90, color="k", ls=":", lw=1)
        ax.set_xlim(80, 300)
        ax.set_yscale("log")
        ax.set_ylim(0.005, 10)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Position error (m, log scale)")
    axes[2].legend(fontsize=7, loc="upper right")
    fig.savefig(OUT / "fig4_kidnap_recovery.png")
    plt.close(fig)


# ---------------------------------------------------------- 4. failure
def fig_failure() -> None:
    run = load(EXP / "debug" / "v3_nominal_s4_debug_run.csv")
    stages = [json.loads(line) for line in (EXP / "debug" / "v3_nominal_s4_filter_stages.jsonl").open()]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))

    ax = axes[0]
    ax.plot(col(run, "time_s"), col(run, "position_error_m"), color="tab:red")
    ax.axvline(140.16, color="k", ls=":", lw=1)
    ax.set_xlim(100, 175)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position error (m)")
    ax.set_title("2 cm gated camera, nominal seed 4")
    ax.grid(alpha=0.3)

    ax = axes[1]
    # The LiDAR update (_measure) runs the injection first and resampling last, and was logged
    # after both, so its "after" value is the state after LiDAR weighting + resampling.
    keep = [s for s in stages if s["t"] >= 139.7 and s["stage"] in ("_inject_random_particles", "_measure",
                                                                    "_measure_landmarks")]
    names = {"_inject_random_particles": "random\ninject", "_measure": "LiDAR\nupdate",
             "_measure_landmarks": "camera\nupdate"}
    labels, ref, bad = ["start"], [keep[0]["ref_mass"][0]], [keep[0]["bad_mass"][0]]
    for s in keep:
        labels.append(f"{names[s['stage']]}\n{s['t']:.2f} s")
        ref.append(s["ref_mass"][1])
        bad.append(s["bad_mass"][1])
    x = range(len(labels))
    ax.plot(x, ref, "o-", color="tab:green", label="weight near true pose")
    ax.plot(x, bad, "s-", color="tab:red", label="weight near look-alike pose")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Share of particle weight")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Filter steps around the jump")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.savefig(OUT / "fig5_false_jump_2cm_gate_nominal_s4.png")
    plt.close(fig)


# ---------------------------------------------------------- 5. architecture
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 42)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=color, ec="k", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1))

    sensor, est, plan, act = "#dbe9f6", "#e2f0d9", "#fff2cc", "#f4dcdc"
    box(1, 32, 13, 7, "Wheel\nencoders", sensor)
    box(1, 19, 13, 7, "2D LiDAR", sensor)
    box(1, 6, 13, 7, "Camera\n(96x72)", sensor)
    box(20, 32, 13, 7, "Odometry", est)
    box(20, 6, 13, 7, "Landmark\ndetector", est)
    box(39, 17, 17, 11, "MCL particle filter\n(LiDAR + camera)", est)
    box(63, 31, 19, 8, "A* planner\n+ replanning", plan)
    box(63, 3, 19, 10, "Waypoint follower\n+ potential-field\navoidance", plan)
    box(88, 4, 11, 8, "Wheel\nspeeds", act)
    arrow(14.6, 35.5, 19.4, 35.5)
    arrow(14.6, 9.5, 19.4, 9.5)
    arrow(33.6, 34, 38.4, 26)
    arrow(14.6, 22.5, 38.4, 22.5)
    arrow(33.6, 11, 38.4, 19)
    arrow(56.6, 25, 62.4, 33)
    arrow(56.6, 19, 62.4, 12)
    arrow(72.5, 30.4, 72.5, 13.6)
    arrow(82.6, 8, 87.4, 8)
    ax.plot([7.5, 7.5, 58, 58], [18.4, 15.5, 15.5, 6], "k--", lw=1)
    ax.annotate("", xy=(62.4, 6), xytext=(58, 6), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(21, 16.3, "unmapped obstacles", fontsize=7, ha="center")
    ax.text(50, -2.5, "Evaluation Supervisor (ground truth, blocker, kidnap) runs separately; "
            "the robot never reads ground truth.", ha="center", fontsize=7, style="italic")
    fig.savefig(OUT / "fig1_architecture.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_map()
    fig_trajectory_and_error()
    fig_kidnap()
    fig_failure()
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))
