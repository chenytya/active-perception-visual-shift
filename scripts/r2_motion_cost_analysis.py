"""R2 Phase 2, step 2: re-score the frozen methodology-v3 benchmark with real robot motion costs.

Every v3 episode stores its view sequence. This script keeps every decision exactly as the
frozen methods made it and replaces only the cost measure: the Euclidean camera travel
(normalized by the camera radius) is compared with what the R2 Franka actually spends on
the same view transitions in Isaac Sim (measured execution time, joint path length, camera
path length; ``docs/results/r2/transitions_isaac.csv``).

Assumption: a v3 episode with start yaw psi is executed by the robot as the same
object-relative views with the object rotated by -psi (as in step 1), so the robot cost of
a view transition does not depend on the start yaw or on the object.

Robot utilities use a cost weight calibrated so that, averaged over the 30 robot
transitions, a move is penalized exactly as much as under the v3 rule (0.02 x normalized
Euclidean travel). Ranking changes therefore come from the cost *structure*, not its scale.

    python scripts/r2_motion_cost_analysis.py --publish-results docs/results/r2_phase2/motion_cost
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3 = Path("D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020")
VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
COST_WEIGHT = 0.02
METHOD_ORDER = ("front_only", "fixed_sequence", "coverage", "random", "oracle", "bc_full", "ppo_bc", "ppo_bc_nostop",
                "ppo_scratch", "ppo_scratch_nostop")
ROBOT_METRICS = {"time_s": "sim_execution_time_s", "joint_rad": "joint_path_length_rad", "camera_path_m": "camera_path_length_m"}


def spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)

    def rank(x):
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x))
        ranks[order] = np.arange(len(x))
        for value in np.unique(x):  # average ties
            tie = x == value
            ranks[tie] = ranks[tie].mean()
        return ranks

    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


def load_robot_costs(path: Path) -> dict:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if len(rows) != 30 or not all(r["success"] == "True" for r in rows):
        raise ValueError("Expected 30 successful robot transitions")
    costs = {name: {(r["source"], r["target"]): float(r[column]) for r in rows} for name, column in ROBOT_METRICS.items()}
    costs["euclid_norm"] = {(r["source"], r["target"]): float(r["camera_straight_line_m"]) for r in rows}
    return costs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot-transitions", type=Path, default=ROOT / "docs" / "results" / "r2" / "transitions_isaac.csv")
    parser.add_argument("--robot-summary", type=Path, default=ROOT / "docs" / "results" / "r2" / "summary_isaac.json")
    parser.add_argument("--episodes", type=Path, nargs="+",
                        default=[V3 / "benchmark" / "episodes.jsonl", V3 / "final_test" / "episodes.jsonl"])
    parser.add_argument("--publish-results", type=Path, default=None)
    args = parser.parse_args()

    costs = load_robot_costs(args.robot_transitions)
    radius = float(json.loads(args.robot_summary.read_text())["view_radius_m"])
    euclid_norm = {k: v / radius for k, v in costs["euclid_norm"].items()}
    pairs = sorted(euclid_norm)
    # Per-move scale match: lambda_metric = 0.02 * mean(normalized Euclidean) / mean(metric) over the 30 moves.
    lam = {name: COST_WEIGHT * np.mean([euclid_norm[p] for p in pairs]) / np.mean([costs[name][p] for p in pairs])
           for name in ROBOT_METRICS}
    transition_corr = {name: spearman([euclid_norm[p] for p in pairs], [costs[name][p] for p in pairs]) for name in ROBOT_METRICS}

    episodes = []
    consistency = []
    for path in args.episodes:
        for line in open(path, encoding="utf-8"):
            e = json.loads(line)
            views = [t["view_id"] for t in e["trace"]]
            moves = list(zip(views[:-1], views[1:]))
            row = {"method": e["method"], "policy_seed": e["policy_seed"], "split": e["split"], "condition": e["condition"],
                   "instance_id": e["instance_id"], "class_name": e["class_name"], "correct": int(e["prediction"] == e["class_index"]),
                   "views": len(views), "euclid_norm": float(e["total_cost_normalized"]), "moves": moves,
                   "robot_euclid_norm": float(sum(euclid_norm[m] for m in moves))}
            for name in ROBOT_METRICS:
                row[name] = float(sum(costs[name][m] for m in moves))
            consistency.append(row["euclid_norm"] - row["robot_euclid_norm"])
            episodes.append(row)
    consistency = np.abs(consistency)

    def aggregate(rows):
        n = len(rows)
        out = {"episodes": n, "accuracy": np.mean([r["correct"] for r in rows]), "mean_views": np.mean([r["views"] for r in rows]),
               "euclid_cost_norm": np.mean([r["euclid_norm"] for r in rows])}
        for name in ROBOT_METRICS:
            out[f"robot_{name}"] = np.mean([r[name] for r in rows])
        out["utility_v3"] = out["accuracy"] - COST_WEIGHT * out["euclid_cost_norm"]
        for name in ROBOT_METRICS:
            out[f"utility_robot_{name}"] = out["accuracy"] - lam[name] * out[f"robot_{name}"]
        moving = [r for r in rows if r["views"] > 1]
        out["robot_time_per_move_s"] = (np.sum([r["time_s"] for r in moving]) / max(1, sum(r["views"] - 1 for r in moving)))
        return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}

    scopes = {
        "final_test_all": lambda r: r["split"] == "final_test",
        "final_test_normal": lambda r: r["split"] == "final_test" and r["condition"] == "iid_normal",
        "dev_test_all": lambda r: r["split"] == "test",
        "policy_val_normal": lambda r: r["split"] == "val",
    }
    summary, ranking = [], {}
    for scope, keep in scopes.items():
        by_method = defaultdict(list)
        for r in episodes:
            if keep(r):
                by_method[r["method"]].append(r)
        table = {m: aggregate(by_method[m]) for m in METHOD_ORDER if m in by_method}
        for m, values in table.items():
            summary.append({"scope": scope, "method": m, **values})
        methods = list(table)
        ranking[scope] = {
            "methods": methods,
            "spearman_utility_v3_vs_robot_time": spearman([table[m]["utility_v3"] for m in methods],
                                                          [table[m]["utility_robot_time_s"] for m in methods]),
            "spearman_utility_v3_vs_robot_joint": spearman([table[m]["utility_v3"] for m in methods],
                                                           [table[m]["utility_robot_joint_rad"] for m in methods]),
            "spearman_cost_v3_vs_robot_time": spearman([table[m]["euclid_cost_norm"] for m in methods],
                                                       [table[m]["robot_time_s"] for m in methods]),
            "order_by_utility_v3": sorted(methods, key=lambda m: -table[m]["utility_v3"]),
            "order_by_utility_robot_time": sorted(methods, key=lambda m: -table[m]["utility_robot_time_s"]),
            "order_by_cost_v3": sorted(methods, key=lambda m: table[m]["euclid_cost_norm"]),
            "order_by_robot_time": sorted(methods, key=lambda m: table[m]["robot_time_s"]),
        }

    moving = [r for r in episodes if r["views"] > 1]
    episode_corr = {name: spearman([r["euclid_norm"] for r in moving], [r[name] for r in moving]) for name in ROBOT_METRICS}
    usage = defaultdict(Counter)
    for r in episodes:
        if r["split"] == "final_test":
            for m in r["moves"]:
                usage[r["method"]][f"{m[0]}->{m[1]}"] += 1
    usage_rows = []
    for method in METHOD_ORDER:
        total = sum(usage[method].values())
        for move, count in usage[method].most_common(5):
            a, b = move.split("->")
            usage_rows.append({"method": method, "move": move, "share_of_moves": count / total if total else 0.0,
                               "robot_time_s": costs["time_s"][(a, b)], "euclid_norm": euclid_norm[(a, b)]})

    report = {
        "episodes": len(episodes), "episode_files": [str(p) for p in args.episodes],
        "robot_transitions": str(args.robot_transitions), "robot_view_radius_m": radius,
        "cost_weight_v3": COST_WEIGHT, "calibrated_robot_cost_weights": lam,
        "max_abs_difference_v3_cost_vs_robot_straight_line_norm": float(consistency.max()),
        "transition_level_spearman_euclid_vs_robot": transition_corr,
        "episode_level_spearman_euclid_vs_robot": episode_corr, "ranking": ranking,
    }
    print(json.dumps({k: report[k] for k in ("episodes", "calibrated_robot_cost_weights",
                                             "max_abs_difference_v3_cost_vs_robot_straight_line_norm",
                                             "transition_level_spearman_euclid_vs_robot", "episode_level_spearman_euclid_vs_robot")}, indent=1))
    for scope in ("final_test_all", "dev_test_all"):
        print(f"\n== {scope}")
        print(f"{'method':20s} {'acc':>6s} {'views':>5s} {'cost_v3':>7s} {'time_s':>6s} {'joint':>6s} {'U_v3':>7s} {'U_time':>7s} {'s/move':>6s}")
        for row in summary:
            if row["scope"] == scope:
                print(f"{row['method']:20s} {row['accuracy']:6.3f} {row['mean_views']:5.2f} {row['euclid_cost_norm']:7.3f} "
                      f"{row['robot_time_s']:6.2f} {row['robot_joint_rad']:6.2f} {row['utility_v3']:7.4f} {row['utility_robot_time_s']:7.4f} "
                      f"{row['robot_time_per_move_s']:6.2f}")
        print({k: v for k, v in ranking[scope].items() if k != "methods"})

    if args.publish_results:
        args.publish_results.mkdir(parents=True, exist_ok=True)
        (args.publish_results / "report.json").write_text(json.dumps(report, indent=2))
        for name, rows in (("method_summary.csv", summary), ("transition_usage_final_test.csv", usage_rows)):
            with open(args.publish_results / name, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows([{k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()} for row in rows])
        print(f"published to {args.publish_results}")


if __name__ == "__main__":
    sys.exit(main())
