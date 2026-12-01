"""R2 Phase 3, stage 2: analysis of the closed-loop episodes under Normal, Low Light and Partial Occlusion.

Reads the per-episode logs of ``r2_phase3_stage2_visual_shift.py run``, the single-image predictions written
by its ``verify`` mode (``observations.json``) and the measured occlusion per view of the occlusion
validation. Computes every table of ``docs/r2_phase3_stage2_visual_shift.md``. No simulation, no model::

    python scripts/r2_phase3_stage2_analysis.py --stage extended --publish-results docs/results/r2_phase3_stage2
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_stage2"
CONDITIONS = ("normal", "low_light", "partial_occlusion")
SHIFTS = ("low_light", "partial_occlusion")
METHODS = ("front_only", "random", "fixed_sequence", "bc_full", "ppo_bc_nostop")
TITLES = {"front_only": "FRONT only", "random": "Random", "fixed_sequence": "Fixed sequence", "bc_full": "Full BC", "ppo_bc_nostop": "PPO-BC-NoSTOP",
          "normal": "Normal", "low_light": "Low Light", "partial_occlusion": "Partial Occlusion"}
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
STAGES = {"pilot": [0], "extended": [0, 1, 2, 3]}
THRESHOLD = 0.7000000000000001


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in row.items()})


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def load_episodes(out: Path, starts) -> dict:
    episodes = {}
    for condition in CONDITIONS:
        for path in sorted((out / condition / "episodes").glob("*/start_*/*/episode.json")):
            e = json.loads(path.read_text(encoding="utf-8"))
            if e["start_index"] in starts:
                episodes[(condition, e["instance_id"], e["start_index"], e["method"])] = e
    return episodes


def moves_of(e: dict) -> list[dict]:
    return [s["move"] for s in e["steps"] if s["move"] is not None]


def episode_row(e: dict) -> dict:
    """Flat per-episode record with the quantities every table uses."""
    steps, moves = e["steps"], moves_of(e)
    executed = [m for m in moves if "planned_duration_s" in m]
    failed = e["status"] == "failed"
    first = steps[0] if steps else None
    reason = e["termination_reason"]
    return {
        "condition": e["condition"], "method": e["method"], "class_name": e["class_name"], "instance_id": e["instance_id"],
        "start_index": e["start_index"], "status": e["status"], "views": e["views"], "num_views": e["num_views"],
        "termination_reason": reason, "motion_failure": e.get("motion_failure"),
        "predicted_class": e.get("predicted_class"), "task_success": bool(e["correct"]),
        "belief_correct_at_end": e.get("belief_correct_at_end"), "final_entropy": e.get("final_entropy"),
        "final_p_true": steps[-1]["probabilities"][e["class_index"]] if steps else None,
        "first_view_correct": bool(first["prediction"] == e["class_index"]) if first else None,
        "first_view_p_true": first["probabilities"][e["class_index"]] if first else None, "first_view_entropy": first["entropy"] if first else None,
        "learned_stop": reason == "policy_stop", "confidence_stop": reason == "confidence_threshold", "budget_exhausted": reason == "budget_exhausted",
        "wrong_learned_stop": bool(reason == "policy_stop" and not e["correct"]),
        "wrong_confidence_stop": bool(reason == "confidence_threshold" and not e["correct"]),
        "moves_requested": len(moves), "moves_planned": len(executed), "moves_succeeded": sum(bool(m.get("success")) for m in executed),
        "infeasible_viewpoint": int(failed and e.get("motion_failure") == "infeasible_viewpoint"),
        "planned_motion_time_s": e.get("planned_motion_time_s", 0.0), "robot_sim_time_s": e.get("robot_sim_time_s", 0.0),
        "joint_path_length_rad": e.get("joint_path_length_rad", 0.0), "planning_wall_s": e.get("planning_wall_s", 0.0),
        "execution_wall_s": e.get("execution_wall_s", 0.0), "inference_wall_s": e.get("inference_wall_s", 0.0),
        "render_wall_s": e.get("render_wall_s", 0.0), "physx_contacts": e.get("physx_contacts", 0),
        "min_planned_world_clearance_m": min((m["planned_min_world_clearance_m"] for m in executed if m.get("moved")), default=None),
        "min_executed_world_clearance_m": min((m["executed_min_world_clearance_m"] for m in executed if m.get("moved")), default=None),
        "min_executed_self_clearance_m": min((m["executed_min_self_clearance_m"] for m in executed if m.get("moved")), default=None),
        "max_tracking_error_rad": max((m["sim_max_tracking_error_rad"] for m in executed if m.get("moved")), default=None),
        "max_final_camera_error_m": max((m["final_camera_position_error_m"] for m in executed), default=None),
        "max_capture_camera_error_m": e.get("max_camera_position_error_m"),
    }


def summarize(rows: list[dict]) -> dict:
    """One condition-method cell. Every scheduled episode is in the denominator of the task success rate."""
    n = len(rows)
    completed = [r for r in rows if r["status"] == "completed"]
    moved = [r for r in rows if r["moves_planned"]]
    requested = sum(r["moves_requested"] for r in rows)
    planned = sum(r["moves_planned"] for r in rows)
    return {
        "episodes": n, "completed": len(completed), "failed": n - len(completed), "failed_rate": (n - len(completed)) / n,
        "failure_kinds": dict(Counter(r["motion_failure"] for r in rows if r["status"] == "failed")),
        "task_success": sum(r["task_success"] for r in rows), "task_success_rate": sum(r["task_success"] for r in rows) / n,
        "accuracy_completed": mean([float(r["task_success"]) for r in completed]),
        "belief_accuracy_at_end": mean([float(r["belief_correct_at_end"]) for r in rows if r["belief_correct_at_end"] is not None]),
        "first_view_accuracy": mean([float(r["first_view_correct"]) for r in rows]),
        "improvement_from_additional_views": (mean([float(r["belief_correct_at_end"]) for r in rows]) - mean([float(r["first_view_correct"]) for r in rows])),
        "wrong_first_view_recovered": sum(bool(not r["first_view_correct"] and r["task_success"]) for r in rows),
        "wrong_first_view": sum(not r["first_view_correct"] for r in rows),
        "correct_first_view_lost": sum(bool(r["first_view_correct"] and r["status"] == "completed" and not r["task_success"]) for r in rows),
        "mean_views": mean([r["num_views"] for r in rows]), "mean_final_entropy": mean([r["final_entropy"] for r in rows]),
        "mean_final_p_true": mean([r["final_p_true"] for r in rows]),
        "learned_stop": sum(r["learned_stop"] for r in rows), "confidence_stop": sum(r["confidence_stop"] for r in rows),
        "budget_exhausted": sum(r["budget_exhausted"] for r in rows), "motion_failure": n - len(completed),
        "wrong_learned_stop": sum(r["wrong_learned_stop"] for r in rows), "wrong_learned_stop_rate": sum(r["wrong_learned_stop"] for r in rows) / n,
        "wrong_confidence_stop": sum(r["wrong_confidence_stop"] for r in rows),
        "moves_requested": requested, "moves_planned": planned, "moves_succeeded": sum(r["moves_succeeded"] for r in rows),
        "planning_success_rate": planned / requested if requested else None,
        "execution_success_rate": sum(r["moves_succeeded"] for r in rows) / planned if planned else None,
        "infeasible_viewpoint_requests": sum(r["infeasible_viewpoint"] for r in rows),
        "planned_motion_time_s": mean([r["planned_motion_time_s"] for r in rows]), "robot_sim_time_s": mean([r["robot_sim_time_s"] for r in rows]),
        "robot_sim_time_s_completed": mean([r["robot_sim_time_s"] for r in completed]),
        "joint_path_length_rad": mean([r["joint_path_length_rad"] for r in rows]),
        "planning_wall_s": mean([r["planning_wall_s"] for r in rows]), "execution_wall_s": mean([r["execution_wall_s"] for r in rows]),
        "inference_wall_s": mean([r["inference_wall_s"] for r in rows]), "render_wall_s": mean([r["render_wall_s"] for r in rows]),
        "physx_contacts": int(sum(r["physx_contacts"] for r in rows)),
        "min_planned_world_clearance_m": min((r["min_planned_world_clearance_m"] for r in moved if r["min_planned_world_clearance_m"] is not None), default=None),
        "min_executed_world_clearance_m": min((r["min_executed_world_clearance_m"] for r in moved if r["min_executed_world_clearance_m"] is not None), default=None),
        "min_executed_self_clearance_m": min((r["min_executed_self_clearance_m"] for r in moved if r["min_executed_self_clearance_m"] is not None), default=None),
        "max_tracking_error_rad": max((r["max_tracking_error_rad"] for r in moved if r["max_tracking_error_rad"] is not None), default=None),
        "max_final_camera_error_m": max((r["max_final_camera_error_m"] for r in moved if r["max_final_camera_error_m"] is not None), default=None),
        "max_capture_camera_error_m": max((r["max_capture_camera_error_m"] for r in rows if r["max_capture_camera_error_m"] is not None), default=None),
    }


def object_bootstrap(pairs: list[tuple[str, float]], samples: int, seed: int) -> list[float] | None:
    """95% percentile interval of the mean of per-pair differences, resampling whole objects."""
    by_object = defaultdict(list)
    for instance, value in pairs:
        by_object[instance].append(value)
    objects = sorted(by_object)
    if not objects:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        chosen = rng.integers(0, len(objects), len(objects))
        draws.append(np.mean(np.concatenate([by_object[objects[k]] for k in chosen])))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def paired(rows_by_key: dict, shift: str, method: str, samples: int, seed: int) -> dict:
    """Shift versus Normal on the same object, orientation and method."""
    keys = sorted((i, s) for (c, i, s, m) in rows_by_key if c == "normal" and m == method and (shift, i, s, m) in rows_by_key)
    a = [rows_by_key[("normal", i, s, method)] for i, s in keys]
    b = [rows_by_key[(shift, i, s, method)] for i, s in keys]
    diff = lambda key: [(x["instance_id"], float(y[key]) - float(x[key])) for x, y in zip(a, b)]   # noqa: E731
    same_sequence = sum(x["views"] == y["views"] for x, y in zip(a, b))
    second = [(x["views"][1] if len(x["views"]) > 1 else "STOP", y["views"][1] if len(y["views"]) > 1 else "STOP") for x, y in zip(a, b)]
    return {
        "shift": shift, "method": method, "pairs": len(keys),
        "task_success_normal": sum(x["task_success"] for x in a), "task_success_shift": sum(y["task_success"] for y in b),
        "task_success_difference": float(np.mean([d for _, d in diff("task_success")])),
        "task_success_difference_ci95": object_bootstrap(diff("task_success"), samples, seed),
        "success_to_failure": sum(bool(x["task_success"] and not y["task_success"]) for x, y in zip(a, b)),
        "failure_to_success": sum(bool(not x["task_success"] and y["task_success"]) for x, y in zip(a, b)),
        "belief_accuracy_difference": float(np.mean([d for _, d in diff("belief_correct_at_end")])),
        "first_view_accuracy_difference": float(np.mean([d for _, d in diff("first_view_correct")])),
        "first_view_p_true_difference": float(np.mean([d for _, d in diff("first_view_p_true")])),
        "first_view_p_true_difference_ci95": object_bootstrap(diff("first_view_p_true"), samples, seed),
        "first_view_entropy_difference": float(np.mean([d for _, d in diff("first_view_entropy")])),
        "first_view_entropy_difference_ci95": object_bootstrap(diff("first_view_entropy"), samples, seed),
        "mean_views_difference": float(np.mean([d for _, d in diff("num_views")])),
        "robot_sim_time_difference_s": float(np.mean([d for _, d in diff("robot_sim_time_s")])),
        "robot_sim_time_difference_ci95": object_bootstrap(diff("robot_sim_time_s"), samples, seed),
        "same_view_sequence": same_sequence, "different_view_sequence": len(keys) - same_sequence,
        "same_second_action": sum(p == q for p, q in second), "different_second_action": sum(p != q for p, q in second),
    }


def attribute(row: dict, others_correct: bool) -> str:
    """Why an episode did not succeed. Geometric and control failures are kept apart from recognition."""
    if row["status"] == "failed":
        kind = row["motion_failure"] or "execution_error"
        if "infeasible_viewpoint" in kind:
            return "infeasible_viewpoint"
        if "planning" in kind or "planned_path" in kind:
            return "planning_failure"
        if "physx_contact" in kind or "executed_path_in_collision" in kind:
            return "physx_collision"
        return "execution_failure"
    if row["method"] == "front_only":
        return "single_view_recognition_error"
    if row["termination_reason"] == "policy_stop":
        return "premature_learned_stop"
    if row["termination_reason"] == "confidence_threshold":
        return "confident_wrong_recognition"
    return "poor_viewpoint_choice" if others_correct else "recognition_error"


def figures(directory: Path, cells: dict, stage: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    colors = {"normal": "#3b6fb6", "low_light": "#6b4fa0", "partial_occlusion": "#e0a030"}
    x, width = np.arange(len(METHODS)), 0.27
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for k, condition in enumerate(CONDITIONS):
        axes[0].bar(x + (k - 1) * width, [cells[(condition, m)]["task_success_rate"] for m in METHODS], width, color=colors[condition], label=TITLES[condition])
        axes[1].bar(x + (k - 1) * width, [cells[(condition, m)]["mean_views"] for m in METHODS], width, color=colors[condition])
        axes[2].bar(x + (k - 1) * width, [cells[(condition, m)]["robot_sim_time_s"] for m in METHODS], width, color=colors[condition])
    for ax, label in zip(axes, ("task success rate (all scheduled episodes)", "mean views", "mean robot motion time (simulation s)")):
        ax.set_xticks(x, [TITLES[m] for m in METHODS], rotation=15)
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Stage 2 ({stage}): task success, views and robot motion time by condition")
    fig.tight_layout()
    fig.savefig(directory / "success_views_time.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    markers = {"front_only": "o", "random": "s", "fixed_sequence": "^", "bc_full": "D", "ppo_bc_nostop": "P"}
    for condition in CONDITIONS:
        for m in METHODS:
            c = cells[(condition, m)]
            ax.scatter(c["robot_sim_time_s"], c["task_success_rate"], s=90, marker=markers[m], color=colors[condition],
                       label=f"{TITLES[m]}" if condition == "normal" else None, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("mean robot motion time per episode (simulation s)")
    ax.set_ylabel("task success rate (all scheduled episodes)")
    handles, labels = ax.get_legend_handles_labels()
    from matplotlib.patches import Patch

    ax.legend(handles + [Patch(color=colors[c]) for c in CONDITIONS], labels + [TITLES[c] for c in CONDITIONS], fontsize=8)
    ax.set_title("Accuracy-cost trade-off")
    fig.tight_layout()
    fig.savefig(directory / "accuracy_cost.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    parts = (("learned_stop", "learned STOP", "#2e9e5b"), ("confidence_stop", "confidence stop", "#3b6fb6"),
             ("budget_exhausted", "budget exhausted", "#8a8f98"), ("motion_failure", "motion failure", "#d04a4a"))
    for ax, condition in zip(axes, CONDITIONS):
        bottom = np.zeros(len(METHODS))
        for key, label, color in parts:
            values = np.array([cells[(condition, m)][key] for m in METHODS], dtype=float)
            ax.bar(x, values, bottom=bottom, color=color, label=label)
            bottom += values
        ax.set_xticks(x, [TITLES[m] for m in METHODS], rotation=15)
        ax.set_title(TITLES[condition])
    axes[0].set_ylabel("episodes")
    axes[0].legend(fontsize=8)
    fig.suptitle("How episodes ended")
    fig.tight_layout()
    fig.savefig(directory / "terminations.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=tuple(STAGES), default="extended")
    parser.add_argument("--publish-results", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    out, starts = args.output, STAGES[args.stage]
    target = out / "analysis" / args.stage
    episodes = load_episodes(out, starts)
    rows = [episode_row(e) for e in episodes.values()]
    by_key = {(r["condition"], r["instance_id"], r["start_index"], r["method"]): r for r in rows}
    objects = sorted({r["instance_id"] for r in rows})
    scheduled = len(CONDITIONS) * len(objects) * len(starts) * len(METHODS)
    cells = {(c, m): summarize([r for r in rows if r["condition"] == c and r["method"] == m]) for c in CONDITIONS for m in METHODS}

    summary_rows = [{"condition": c, "method": m, **{k: v for k, v in cells[(c, m)].items()}} for c in CONDITIONS for m in METHODS]
    paired_rows = [paired(by_key, shift, m, args.bootstrap_samples, 0) for shift in SHIFTS for m in METHODS]

    per_class, confusion = [], []
    for c in CONDITIONS:
        for m in METHODS:
            group = [r for r in rows if r["condition"] == c and r["method"] == m]
            for name in CLASS_NAMES:
                sel = [r for r in group if r["class_name"] == name]
                per_class.append({"condition": c, "method": m, "class_name": name, "episodes": len(sel),
                                  "task_success": sum(r["task_success"] for r in sel), "failed": sum(r["status"] == "failed" for r in sel),
                                  "first_view_correct": sum(bool(r["first_view_correct"]) for r in sel)})
                counts = Counter(r["predicted_class"] for r in sel if r["status"] == "completed")
                confusion.append({"condition": c, "method": m, "true_class": name, **{f"pred_{p}": counts.get(p, 0) for p in CLASS_NAMES},
                                  "motion_failure": sum(r["status"] == "failed" for r in sel)})

    # ---- view selection
    selection, sequences = [], []
    for c in CONDITIONS:
        for m in METHODS:
            group = [r for r in rows if r["condition"] == c and r["method"] == m]
            later = Counter(v for r in group for v in r["views"][1:])
            second = Counter(r["views"][1] if len(r["views"]) > 1 else ("STOP" if r["status"] == "completed" else f"FAILED:{episodes[(c, r['instance_id'], r['start_index'], m)]['steps'][0]['action']}")
                             for r in group)
            selection.append({"condition": c, "method": m, **{f"visited_{v}": later.get(v, 0) for v in VIEW_IDS[1:]},
                              "second_action": dict(second)})
            for sequence, count in Counter("-".join(r["views"]) + ("" if r["status"] == "completed" else " (failed)") for r in group).most_common():
                sequences.append({"condition": c, "method": m, "sequence": sequence, "episodes": count})

    # ---- requested actions including the ones that failed (the view the policy asked for)
    requested_rows = []
    for (c, i, s, m), e in episodes.items():
        for step in e["steps"]:
            if step["move"] is not None:
                requested_rows.append({"condition": c, "method": m, "instance_id": i, "class_name": e["class_name"], "start_index": s,
                                       "step": step["index"], "from_view": step["view_id"], "requested_view": step["move"]["target"],
                                       "success": bool(step["move"].get("success")), "failure_reasons": step["move"].get("failure_reasons")})

    # ---- observations (single-image predictions from the verify replay)
    observations, front_rows, view_rows = [], [], []
    obs_path = out / "observations.json"
    if obs_path.exists():
        observations = [o for o in json.loads(obs_path.read_text(encoding="utf-8")) if o["start_index"] in starts and o["condition"] in CONDITIONS]
        fronts = {(o["condition"], o["instance_id"], o["start_index"]): o for o in observations if o["method"] == "front_only" and o["step"] == 0}
        for c in CONDITIONS:
            sel = [o for (cc, _, _), o in fronts.items() if cc == c]
            for name in (*CLASS_NAMES, "ALL"):
                g = [o for o in sel if name == "ALL" or o["class_name"] == name]
                entry = {"condition": c, "class_name": name, "images": len(g), "accuracy": mean([float(o["single_correct"]) for o in g]),
                         "mean_p_true": mean([o["single_p_true"] for o in g]), "mean_entropy": mean([o["single_entropy"] for o in g]),
                         "share_entropy_le_0.7": mean([float(o["single_entropy"] <= THRESHOLD) for o in g])}
                if c != "normal":
                    pairs = [(o, fronts[("normal", o["instance_id"], o["start_index"])]) for o in g if ("normal", o["instance_id"], o["start_index"]) in fronts]
                    entry.update(pairs=len(pairs), p_true_difference=mean([a["single_p_true"] - b["single_p_true"] for a, b in pairs]),
                                 entropy_difference=mean([a["single_entropy"] - b["single_entropy"] for a, b in pairs]),
                                 correct_to_incorrect=sum(bool(b["single_correct"] and not a["single_correct"]) for a, b in pairs),
                                 incorrect_to_correct=sum(bool(a["single_correct"] and not b["single_correct"]) for a, b in pairs),
                                 p_true_difference_ci95=object_bootstrap([(a["instance_id"], a["single_p_true"] - b["single_p_true"]) for a, b in pairs],
                                                                         args.bootstrap_samples, 0) if name == "ALL" else None)
                front_rows.append(entry)
        # Per view: every single image of that view in a condition, and the scenes seen in both conditions.
        per_scene = defaultdict(list)
        for o in observations:
            per_scene[(o["condition"], o["instance_id"], o["start_index"], o["view_id"])].append(o)
        scene_mean = {k: {"p_true": float(np.mean([o["single_p_true"] for o in v])), "entropy": float(np.mean([o["single_entropy"] for o in v])),
                          "correct": float(np.mean([o["single_correct"] for o in v])), "instance_id": k[1]} for k, v in per_scene.items()}
        for c in CONDITIONS:
            for view in VIEW_IDS:
                keys = [k for k in scene_mean if k[0] == c and k[3] == view]
                entry = {"condition": c, "view_id": view, "scenes": len(keys), "images": sum(len(per_scene[k]) for k in keys),
                         "accuracy": mean([scene_mean[k]["correct"] for k in keys]), "mean_p_true": mean([scene_mean[k]["p_true"] for k in keys]),
                         "mean_entropy": mean([scene_mean[k]["entropy"] for k in keys])}
                if c != "normal":
                    both = [(k, ("normal", *k[1:])) for k in keys if ("normal", *k[1:]) in scene_mean]
                    entry.update(matched_scenes=len(both),
                                 p_true_difference=mean([scene_mean[a]["p_true"] - scene_mean[b]["p_true"] for a, b in both]),
                                 entropy_difference=mean([scene_mean[a]["entropy"] - scene_mean[b]["entropy"] for a, b in both]),
                                 accuracy_difference=mean([scene_mean[a]["correct"] - scene_mean[b]["correct"] for a, b in both]))
                view_rows.append(entry)

    # ---- Partial Occlusion: does the selected next view show more of the object than FRONT?
    occlusion_rows, occlusion_summary = [], []
    occlusion_csv = out / "validation" / "occlusion" / "occlusion_views.csv"
    placement = None
    if occlusion_csv.exists():
        import yaml

        placement = yaml.safe_load((ROOT / "configs" / "r2_phase3_stage2_visual_shift.yaml").read_text(encoding="utf-8"))["occluder"]["vertical_placement"]
        with open(occlusion_csv, newline="", encoding="utf-8") as handle:
            measured = {(r["instance_id"], int(r["start_index"]), r["view_id"]): float(r["occlusion_fraction"])
                        for r in csv.DictReader(handle) if r["variant"] == placement and r["occlusion_fraction"] != ""}
        for r in requested_rows:
            if r["condition"] != "partial_occlusion" or r["step"] != 0:
                continue
            front, chosen = measured.get((r["instance_id"], r["start_index"], "FRONT")), measured.get((r["instance_id"], r["start_index"], r["requested_view"]))
            occlusion_rows.append({**r, "front_occlusion_fraction": front, "requested_view_occlusion_fraction": chosen,
                                   "visibility_gain": None if chosen is None or front is None else front - chosen})
        for m in METHODS:
            g = [r for r in occlusion_rows if r["method"] == m]
            known = [r for r in g if r["visibility_gain"] is not None]
            occlusion_summary.append({"method": m, "second_views_requested": len(g), "with_measured_occlusion": len(known),
                                      "more_visible_than_front": sum(r["visibility_gain"] > 0.05 for r in known),
                                      "unoccluded_view": sum(r["requested_view_occlusion_fraction"] < 0.01 for r in known),
                                      "requested_closer": sum(r["requested_view"] == "CLOSER" for r in g),
                                      "mean_front_occlusion": mean([r["front_occlusion_fraction"] for r in known]),
                                      "mean_requested_view_occlusion": mean([r["requested_view_occlusion_fraction"] for r in known])})

    # ---- failure attribution
    attribution_rows = []
    for r in rows:
        if r["task_success"]:
            continue
        others = any(by_key[(r["condition"], r["instance_id"], r["start_index"], m)]["task_success"] for m in METHODS
                     if m != r["method"] and (r["condition"], r["instance_id"], r["start_index"], m) in by_key)
        attribution_rows.append({k: r[k] for k in ("condition", "method", "class_name", "instance_id", "start_index", "views", "termination_reason",
                                                   "motion_failure", "predicted_class", "final_entropy", "first_view_correct")}
                                | {"attribution": attribute(r, others), "another_method_succeeded_on_this_scene": others})
    attribution_counts = [{"condition": c, "method": m, **Counter(a["attribution"] for a in attribution_rows if a["condition"] == c and a["method"] == m)}
                          for c in CONDITIONS for m in METHODS]

    write_csv(target / "summary.csv", summary_rows)
    write_csv(target / "paired_vs_normal.csv", paired_rows)
    write_csv(target / "per_class.csv", per_class)
    write_csv(target / "confusion.csv", confusion)
    write_csv(target / "view_selection.csv", selection)
    write_csv(target / "view_sequences.csv", sequences)
    write_csv(target / "requested_moves.csv", requested_rows)
    write_csv(target / "episodes.csv", rows)
    write_csv(target / "front_view_recognition.csv", front_rows)
    write_csv(target / "per_view_recognition.csv", view_rows)
    write_csv(target / "occlusion_next_view.csv", occlusion_rows)
    write_csv(target / "occlusion_next_view_summary.csv", occlusion_summary)
    write_csv(target / "failure_attribution.csv", attribution_rows)
    write_csv(target / "failure_attribution_counts.csv", attribution_counts)
    if observations:
        write_csv(target / "observations.csv", observations)
    payload = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": args.stage, "starts": starts, "objects": len(objects),
               "scheduled_episodes": scheduled, "episodes_found": len(rows), "missing_episodes": scheduled - len(rows),
               "occluder_placement": placement,
               "summary": summary_rows, "paired_vs_normal": paired_rows, "front_view_recognition": front_rows, "per_view_recognition": view_rows,
               "occlusion_next_view_summary": occlusion_summary, "failure_attribution_counts": attribution_counts,
               "definitions": {
                   "task_success_rate": "correct final class and no motion failure, over all scheduled episodes",
                   "accuracy_completed": "correct final class among episodes without a motion failure",
                   "learned_stop": "the policy chose STOP (termination policy_stop)",
                   "confidence_stop": "automatic stop: fused entropy <= 0.7 nats after at least two views",
                   "wrong_learned_stop_rate": "episodes ended by a learned STOP with a wrong class, over all scheduled episodes",
                   "robot_sim_time_s": "simulated seconds of executed robot motion per episode; wall-clock columns are separate"}}
    target.mkdir(parents=True, exist_ok=True)
    (target / "analysis.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    figures(target / "figures", cells, args.stage)

    print(f"stage {args.stage}: scheduled {scheduled}, found {len(rows)}, missing {scheduled - len(rows)}")
    for c in CONDITIONS:
        for m in METHODS:
            s = cells[(c, m)]
            print(f"{c:18s} {m:14s} success {s['task_success']:2d}/{s['episodes']} completed-acc {s['accuracy_completed'] if s['accuracy_completed'] is None else round(s['accuracy_completed'], 3)} "
                  f"failed {s['failed']:2d} views {s['mean_views']:.2f} sim {s['robot_sim_time_s']:.2f}s stops L{s['learned_stop']}/C{s['confidence_stop']}/B{s['budget_exhausted']} "
                  f"wrongL {s['wrong_learned_stop']} wrongC {s['wrong_confidence_stop']} contacts {s['physx_contacts']} infeasible {s['infeasible_viewpoint_requests']}")
    for p in paired_rows:
        print(f"{p['shift']:18s} {p['method']:14s} d_success {p['task_success_difference']:+.3f} CI {p['task_success_difference_ci95']} "
              f"s->f {p['success_to_failure']} f->s {p['failure_to_success']} d_views {p['mean_views_difference']:+.2f} d_time {p['robot_sim_time_difference_s']:+.2f} "
              f"diff_seq {p['different_view_sequence']}/{p['pairs']}")
    if args.publish_results:
        publish = args.publish_results / args.stage
        publish.mkdir(parents=True, exist_ok=True)
        for path in target.glob("*.*"):
            shutil.copy(path, publish / path.name)
        shutil.copytree(target / "figures", publish / "figures", dirs_exist_ok=True)
        for name in ("verification.json", "episode_log_checksums.json", "provenance.json"):
            if (out / name).exists():
                shutil.copy(out / name, args.publish_results / name)
        print(f"Published to {publish}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
