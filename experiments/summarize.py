"""Compute the report metrics for every experiment run and per system/scenario.

Reads experiments/run_log.csv and the CSVs in experiments/data/, then writes:
  experiments/results_trials.csv   one row per run (individual trials)
  experiments/results_summary.csv  one row per system x scenario (aggregates)
and prints the summary as a Markdown table.

Definitions (state these in the report):
  success        all four goals reached in order by ground truth
                 (goals_reached_ground_truth == 4) with zero collision episodes,
                 within the time limit.
  completion     simulation time at which the fourth goal (HOME) was reached.
  recovery time  kidnap scenario only: time from the kidnap until the position
                 error is below 0.2 m and stays below 0.3 m for 10 s.
                 "not recovered" if that never happens.
  RMSE           over every logged sample of the run (the kidnap jump included).
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parent
RECOVERED_M, STAY_BELOW_M, STAY_FOR_S = 0.2, 0.3, 10.0
KIDNAP_JUMP_M = 0.5


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def analyze(path: Path) -> dict:
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["gt_x_m"] and r["est_x_m"]]
    if not rows:
        return {}
    pos_sq = [float(r["position_error_m"]) ** 2 for r in rows]
    head_sq = [float(r["heading_error_rad"]) ** 2 for r in rows]
    last = rows[-1]
    goals = int(last["goals_reached_ground_truth"])
    collisions = int(last["collision_episodes"])

    completion = ""
    for r in rows:
        if int(r["goals_reached_ground_truth"]) >= 4:
            completion = f"{float(r['time_s']):.1f}"
            break

    # Kidnap: the first ground-truth jump bigger than KIDNAP_JUMP_M between samples.
    kidnap_t, recovery = "", ""
    for prev, cur in zip(rows, rows[1:]):
        if math.hypot(float(cur["gt_x_m"]) - float(prev["gt_x_m"]),
                      float(cur["gt_y_m"]) - float(prev["gt_y_m"])) > KIDNAP_JUMP_M:
            kidnap_t = float(cur["time_s"])
            break
    if kidnap_t != "":
        after = [(float(r["time_s"]), float(r["position_error_m"])) for r in rows if float(r["time_s"]) >= kidnap_t]
        recovery = "not recovered"
        for i, (t, err) in enumerate(after):
            if err >= RECOVERED_M:
                continue
            window = [e for tt, e in after[i:] if tt <= t + STAY_FOR_S]
            if after[-1][0] >= t + STAY_FOR_S and all(e < STAY_BELOW_M for e in window):
                recovery = f"{t - kidnap_t:.1f}"
                break
        kidnap_t = f"{kidnap_t:.1f}"

    return {
        "position_rmse_m": f"{math.sqrt(sum(pos_sq) / len(pos_sq)):.3f}",
        "heading_rmse_rad": f"{math.sqrt(sum(head_sq) / len(head_sq)):.3f}",
        "goals_reached": goals,
        "collisions": collisions,
        "success": int(goals >= 4 and collisions == 0),
        "completion_time_s": completion,
        "path_length_m": f"{float(last['ground_truth_path_length_m']):.2f}",
        "kidnap_time_s": kidnap_t,
        "recovery_time_s": recovery,
        "final_position_error_m": f"{float(last['position_error_m']):.3f}",
        "duration_s": f"{float(last['time_s']):.1f}",
    }


def mean_std(values: list[float]) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def main() -> None:
    log = list(csv.DictReader((EXP / "run_log.csv").open(encoding="utf-8")))
    latest = {}
    for entry in log:                      # keep the latest attempt of each run
        if entry["file"]:
            latest[(entry["system"], entry["scenario"], entry["seed"])] = entry

    trials = []
    for (system, scenario, seed), entry in sorted(latest.items()):
        path = EXP / "data" / entry["file"]
        if not path.exists():
            continue
        metrics = analyze(path)
        if metrics:
            trials.append({"system": system, "scenario": scenario, "seed": seed,
                           "file": entry["file"], "end_reason": entry["end_reason"], **metrics})

    if not trials:
        print("No runs found yet.")
        return
    with (EXP / "results_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)

    summary = []
    for key in sorted({(t["system"], t["scenario"]) for t in trials}):
        group = [t for t in trials if (t["system"], t["scenario"]) == key]
        num = lambda field: [float(t[field]) for t in group if t[field] not in ("", "not recovered")]
        recovered = [t for t in group if t["recovery_time_s"] not in ("", "not recovered")]
        kidnapped = [t for t in group if t["kidnap_time_s"]]
        summary.append({
            "system": key[0], "scenario": key[1], "trials": len(group),
            "success_rate": f"{sum(t['success'] for t in group)}/{len(group)}",
            "goals_reached": mean_std(num("goals_reached")),
            "position_rmse_m": mean_std(num("position_rmse_m")),
            "heading_rmse_rad": mean_std(num("heading_rmse_rad")),
            "completion_time_s": mean_std(num("completion_time_s")),
            "path_length_m": mean_std(num("path_length_m")),
            "collisions": sum(t["collisions"] for t in group),
            "recovered": f"{len(recovered)}/{len(kidnapped)}" if kidnapped else "-",
            "recovery_time_s": mean_std(num("recovery_time_s")) if kidnapped else "-",
        })
    with (EXP / "results_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    columns = list(summary[0])
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for row in summary:
        print("| " + " | ".join(str(row[c]) for c in columns) + " |")


if __name__ == "__main__":
    main()
