"""R2 Phase 3, stage 3C: tables and figures from the stored episodes (CPU, no model is loaded).

    python scripts/r2_phase3_stage3c_analysis.py

Reads ``outputs/r2_phase3_stage3c/{pilot,extend,c6dev,eval,repeat,matrix}``, the screening record and the
frozen experiment manifest, and (historical reference only) the stage-3B evaluation table. Writes the
consolidated results to ``docs/results/r2_phase3_stage3c``. Stages that have not been run are left out;
nothing is invented.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POOLED = "pooled"
LABEL = {"c0_fixed": "C0 Fixed Sequence", "c1_bc": "C1 BC move-only", "c3_robot_cost_bc": "C3 Robot-Cost BC", "c4_ppo": "C4 PPO-BC-NoSTOP",
         "c6_ppo_robot_cost": "C6 Robot-Cost PPO", "c7_cheapest": "C7 Cheapest feasible view"}
# Validated categorical slots (dataviz reference palette), one per selector family.
COLOR = {"fixed_sequence": "#1baf7a", "bc_move_only": "#2a78d6", "robot_cost_bc": "#7a5bd6", "ppo_bc_nostop": "#eb6834",
         "ppo_robot_cost": "#c2412d", "cheapest_feasible": "#6b6a63"}
STAGE3B_SAME = {"c0_fixed": "e4_fixed_risk_cost", "c1_bc": "shared_bc_moveonly_risk_cost", "c4_ppo": "e3_ppo_risk_cost"}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def label(name: str) -> str:
    if name in LABEL:
        return LABEL[name]
    prefix, weight = name.rsplit("_w", 1)
    return f"{'C2 BC' if prefix == 'c2_bc' else 'C5 PPO'} + reranking {float(weight):g}/s"


# --------------------------------------------------------------------------- per-episode quantities

def enrich(S, B3, e: dict, stage: str) -> dict:
    o = B3.outcome_from_episode(e)
    steps, truth = e["steps"], e["class_index"]
    config = e["selection_config"]
    decisions = [s for s in steps if s.get("proposed_move") is not None]
    comparable = [s for s in decisions if s.get("stop_changed") is not None]
    # First state at which the frozen rule would have stopped before the original view but went on to the reranked one.
    kept_going = next((s for s in comparable if s["original_stop"] and not s["external_stop"]), None)
    stopped_early = next((s for s in comparable if not s["original_stop"] and s["external_stop"]), None)
    moves = [s for s in steps if s.get("move") and s["move"].get("success")]
    preview_gap = [abs(s["move"]["planned_duration_s"] - (s.get("candidate_costs") or {}).get(s["move"]["target"], s.get("planned_time_s")))
                   for s in moves if (s.get("candidate_costs") or {}).get(s["move"]["target"], s.get("planned_time_s")) is not None]
    one_step_saving = [s["original_planned_time_s"] - s["candidate_costs"][s["proposed_move"]] for s in decisions
                       if s.get("candidate_costs") and s.get("original_planned_time_s") is not None and s["candidate_costs"].get(s["proposed_move"]) is not None]
    o.update(stage=stage, split=e["split"], selector=config["selector"], move_weight=config["move_weight"],
             front_correct=bool(steps[0]["prediction"] == truth) if steps else None,
             decisions=len(decisions), actions_changed=sum(bool(s.get("action_changed")) for s in decisions),
             first_action_changed=bool(decisions and decisions[0].get("action_changed")),
             stop_comparable_decisions=len(comparable), stops_changed=sum(bool(s["stop_changed"]) for s in comparable),
             continued_where_original_would_stop=sum(bool(s["original_stop"] and not s["external_stop"]) for s in comparable),
             stopped_where_original_would_continue=sum(bool(not s["original_stop"] and s["external_stop"]) for s in comparable),
             belief_correct_when_original_would_stop=None if kept_going is None else bool(kept_going["prediction"] == truth),
             belief_correct_at_extra_early_stop=None if stopped_early is None else bool(stopped_early["prediction"] == truth),
             one_step_planned_saving_s=float(sum(one_step_saving)) if one_step_saving else 0.0,
             cost_fallbacks=sum(bool(s.get("cost_fallback")) for s in decisions),
             candidate_plans=e.get("candidate_plans", 0),
             candidate_plan_failures=sum(not p["success"] for s in steps for p in s.get("previews", [])),
             wrong_risk_cost_stop=bool(e["termination_reason"] == "risk_cost_stop" and not e["correct"]),
             budget_exhausted_error=bool(e["termination_reason"] == "budget_exhausted" and not e["correct"]),
             cost_estimation_wall_s=e.get("preplanning_wall_s", 0.0), execution_planning_wall_s=e.get("planning_wall_s", 0.0),
             inference_wall_s=e.get("inference_wall_s", 0.0), render_wall_s=e.get("render_wall_s", 0.0),
             execution_wall_s=e.get("execution_wall_s", 0.0), task_wall_s=e.get("task_wall_s"),
             physx_contacts=e.get("physx_contacts", 0),
             min_world_clearance_m=min((s["move"]["executed_min_world_clearance_m"] for s in moves), default=None),
             max_preview_plan_gap_s=max(preview_gap) if preview_gap else None,
             planned_vs_executed_s=float(sum(s["move"]["sim_execution_time_s"] - s["move"]["planned_duration_s"] for s in moves)))
    o["planning_wall_s"] = o["cost_estimation_wall_s"] + o["execution_planning_wall_s"]
    return o


def stage3b_reference(conditions: list[str]) -> list[dict]:
    """The stage-3B evaluation episodes of the three zero-weight controls (earlier session): historical context only."""
    path = ROOT / "docs" / "results" / "r2_phase3_stage3b" / "episode_results.csv"
    names = {v: k for k, v in STAGE3B_SAME.items()}
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["stage"] != "evaluation" or r["method"] not in names or r["condition"] not in conditions:
                continue
            rows.append({"stage": "stage3b_evaluation", "condition": r["condition"], "instance_id": r["instance_id"], "class_name": r["class_name"],
                         "start_index": int(r["start_index"]), "method": names[r["method"]], "num_views": int(r["num_views"]), "views": r["views"],
                         "task_success": r["task_success"] == "True", "belief_correct_at_end": r["belief_correct_at_end"] == "True",
                         "status": r["status"], "termination_reason": r["termination_reason"], "motion_failure": r["motion_failure"] or None,
                         "unresolved_termination": r["unresolved_termination"] == "True", "motion_time_s": float(r["motion_time_s"]),
                         "failed": r["status"] == "failed", "front_correct": r["front_correct"] == "True"})
    return rows


# --------------------------------------------------------------------------- tables

def summary_row(A, B3, boot, stage: str, method: str, condition: str, outcomes: list[dict]) -> dict:
    base = B3.summarize(outcomes)
    _, table = A.per_object(outcomes, (lambda o: 1, lambda o: o["task_success"], lambda o: o["motion_time_s"]))
    success = boot.interval(table, lambda s: s[:, 1] / s[:, 0])
    cost = boot.interval(table, lambda s: s[:, 2] / s[:, 0])
    per_success = boot.interval(table, lambda s: s[:, 2] / s[:, 1])
    reasons = Counter(o["termination_reason"] for o in outcomes)
    front_wrong = [o for o in outcomes if o.get("front_correct") is False]
    first = outcomes[0]
    return {"stage": stage, "method": method, "label": label(method), "selector": first.get("selector"), "move_weight": first.get("move_weight"),
            "condition": condition, "objects": len({o["instance_id"] for o in outcomes}), **base,
            "task_success_ci_low": success[0], "task_success_ci_high": success[1],
            "mean_motion_time_ci_low": cost[0], "mean_motion_time_ci_high": cost[1],
            "cost_per_successful_task_ci_low": per_success[0], "cost_per_successful_task_ci_high": per_success[1],
            "wrong_risk_cost_stops": sum(bool(o.get("wrong_risk_cost_stop")) for o in outcomes) if "wrong_risk_cost_stop" in first else None,
            "budget_exhausted_errors": sum(bool(o.get("budget_exhausted_error")) for o in outcomes) if "budget_exhausted_error" in first else None,
            "front_wrong": len(front_wrong), "front_wrong_recovered": sum(o["task_success"] for o in front_wrong),
            "termination_reasons": json.dumps(dict(sorted(reasons.items())))}


def paired(A, boot, kind: str, stage: str, a_name: str, b_name: str, condition: str, a: list[dict], b: list[dict]) -> dict | None:
    row = A.paired_row(boot, kind, stage, a_name, b_name, condition, a, b)
    if row is None:
        return None
    key = lambda o: (o["condition"], o["instance_id"], o["start_index"])   # noqa: E731
    index = {key(o): o for o in b}
    pairs = [(o, index[key(o)]) for o in a if key(o) in index]
    row.update(mean_views=float(np.mean([x["num_views"] for x, _ in pairs])), reference_mean_views=float(np.mean([y["num_views"] for _, y in pairs])),
               method_cheaper_scenes=sum(x["motion_time_s"] < y["motion_time_s"] - 1e-9 for x, y in pairs),
               method_costlier_scenes=sum(x["motion_time_s"] > y["motion_time_s"] + 1e-9 for x, y in pairs))
    return row


def diagnostics_row(stage: str, method: str, condition: str, outcomes: list[dict]) -> dict:
    n = len(outcomes)
    kept = [o for o in outcomes if o["belief_correct_when_original_would_stop"] is not None]
    early = [o for o in outcomes if o["belief_correct_at_extra_early_stop"] is not None]
    decisions = sum(o["decisions"] for o in outcomes)
    return {"stage": stage, "method": method, "label": label(method), "condition": condition, "episodes": n, "decisions": decisions,
            "actions_changed": sum(o["actions_changed"] for o in outcomes),
            "actions_changed_share": sum(o["actions_changed"] for o in outcomes) / decisions if decisions else None,
            "episodes_with_changed_action": sum(o["actions_changed"] > 0 for o in outcomes),
            "episodes_with_changed_first_action": sum(o["first_action_changed"] for o in outcomes),
            "stop_comparable_decisions": sum(o["stop_comparable_decisions"] for o in outcomes),
            "stop_decisions_changed": sum(o["stops_changed"] for o in outcomes),
            "continued_where_original_view_would_stop": sum(o["continued_where_original_would_stop"] for o in outcomes),
            "stopped_where_original_view_would_continue": sum(o["stopped_where_original_would_continue"] for o in outcomes),
            # Episodes that went on only because the reranked view was cheaper: what the belief was then, and how they ended.
            "episodes_continued_only_by_cheaper_view": len(kept),
            "of_those_belief_already_correct": sum(o["belief_correct_when_original_would_stop"] for o in kept),
            "of_those_correct_at_end": sum(o["task_success"] for o in kept),
            "of_those_wrong_then_recovered": sum((not o["belief_correct_when_original_would_stop"]) and o["task_success"] for o in kept),
            "of_those_correct_then_lost": sum(o["belief_correct_when_original_would_stop"] and not o["task_success"] for o in kept),
            "episodes_with_extra_early_stop": len(early),
            "of_those_belief_correct": sum(o["belief_correct_at_extra_early_stop"] for o in early),
            "mean_views": float(np.mean([o["num_views"] for o in outcomes])),
            "mean_one_step_planned_saving_s": float(np.mean([o["one_step_planned_saving_s"] for o in outcomes])),
            "mean_motion_time_s": float(np.mean([o["motion_time_s"] for o in outcomes])),
            "wrong_risk_cost_stops": sum(o["wrong_risk_cost_stop"] for o in outcomes),
            "budget_exhausted_errors": sum(o["budget_exhausted_error"] for o in outcomes),
            "cost_fallbacks": sum(o["cost_fallbacks"] for o in outcomes)}


def overhead_row(stage: str, method: str, outcomes: list[dict], control: list[dict] | None) -> dict:
    mean = lambda k, rows=outcomes: float(np.mean([o[k] or 0.0 for o in rows]))   # noqa: E731
    row = {"stage": stage, "method": method, "label": label(method), "episodes": len(outcomes),
           "mean_motion_sim_s": mean("motion_time_s"), "mean_candidate_plans": mean("candidate_plans"),
           "mean_cost_estimation_wall_s": mean("cost_estimation_wall_s"), "mean_execution_planning_wall_s": mean("execution_planning_wall_s"),
           "mean_inference_wall_s": mean("inference_wall_s"), "mean_render_wall_s": mean("render_wall_s"),
           "mean_execution_wall_s": mean("execution_wall_s"), "mean_task_wall_s": mean("task_wall_s"),
           "motion_failures": sum(o["failed"] for o in outcomes), "unresolved_terminations": sum(o["unresolved_termination"] for o in outcomes),
           "physx_contacts": sum(o["physx_contacts"] or 0 for o in outcomes),
           "min_world_clearance_m": min((o["min_world_clearance_m"] for o in outcomes if o["min_world_clearance_m"] is not None), default=None),
           "candidate_plan_failures": sum(o["candidate_plan_failures"] for o in outcomes), "cost_fallbacks": sum(o["cost_fallbacks"] for o in outcomes),
           "max_preview_plan_gap_s": max((o["max_preview_plan_gap_s"] for o in outcomes if o["max_preview_plan_gap_s"] is not None), default=None),
           "mean_executed_minus_planned_s": mean("planned_vs_executed_s")}
    if control:
        saved = mean("motion_time_s", control) - row["mean_motion_sim_s"]
        added = row["mean_cost_estimation_wall_s"] - mean("cost_estimation_wall_s", control)
        row.update(control_mean_motion_sim_s=mean("motion_time_s", control), motion_sim_saved_s=saved, cost_estimation_wall_added_s=added,
                   # Simulated motion seconds and planning wall seconds are different clocks; the sum is the saving
                   # if one simulated second of motion costs one real second.
                   net_saving_if_motion_runs_real_time_s=saved - added,
                   task_wall_difference_s=row["mean_task_wall_s"] - mean("task_wall_s", control))
    return row


def ppo_training_record(output: Path, manifest: dict | None) -> dict | None:
    """The conditional PPO experiment: both runs and their offline policy_val episodes (v3 training termination)."""
    runs = {"robot_cost_reward": output / "ppo_robot_cost" / "seed_11", "original_reward_reproduction": output / "ppo_original_reproduction" / "seed_11"}
    if manifest is None or not all((d / "frozen.json").exists() for d in runs.values()):
        return None
    pairs = manifest["cost_matrix"]["pairs"]
    record = {"gate": manifest["ppo_training_gate"], "runs": {}}
    for name, directory in runs.items():
        frozen = json.loads((directory / "frozen.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (directory / "validation_episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        offline = {}
        for update, key in ((0, "bc_initialization"), (frozen["selected_update"], "selected_checkpoint")):
            subset = [r for r in rows if r["update"] == update]
            seconds = [sum(pairs[f"{a['view_id']}>{b['view_id']}"]["mean_s"] for a, b in zip(r["trace"][:-1], r["trace"][1:])) for r in subset]
            offline[key] = {"update": update, "policy_val_scenes": len(subset),
                            "accuracy": float(np.mean([r["prediction"] == r["class_index"] for r in subset])),
                            "mean_views": float(np.mean([r["num_views"] for r in subset])),
                            "mean_normalized_euclidean_cost": float(np.mean([r["total_cost_normalized"] for r in subset])),
                            "mean_matrix_seconds": float(np.mean(seconds))}
        record["runs"][name] = {**{k: frozen[k] for k in ("reward", "seed", "sha256", "minutes", "selected_update", "weights_bit_identical_to_frozen_ppo_bc_nostop",
                                                           "bc_initialization_sha256", "train_groups", "val_groups", "config", "protocol", "identity")},
                                "offline_policy_val_v3_entropy_stop": offline}
    return record


# --------------------------------------------------------------------------- figures

def figures(out: Path, summary: list[dict], names: list[str], conditions: list[str], titles: dict, reference: dict, objects: int, note: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, grid = "#1f1f1d", "#6b6a63", "#e4e2da"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "text.color": ink, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    rows = {(r["method"], r["condition"]): r for r in summary if r["stage"] == "evaluation"}
    names = [n for n in names if (n, POOLED) in rows]
    if not names:
        return
    panels = [*conditions, POOLED]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.6), sharey=True)
    for ax, condition in zip(axes, panels):
        for index, name in enumerate(names):
            r = rows[(name, condition)]
            color, marker = COLOR[r["selector"]], ("D" if (r["move_weight"] or 0) > 0 else "o")
            ax.errorbar(r["mean_motion_time_s"], r["task_success"],
                        xerr=[[r["mean_motion_time_s"] - r["mean_motion_time_ci_low"]], [r["mean_motion_time_ci_high"] - r["mean_motion_time_s"]]],
                        yerr=[[r["task_success"] - r["task_success_ci_low"]], [r["task_success_ci_high"] - r["task_success"]]],
                        fmt="none", ecolor=color, elinewidth=0.8, alpha=0.45, zorder=3)
            ax.scatter(r["mean_motion_time_s"], r["task_success"], s=62, color=color, marker=marker, edgecolors="white", linewidths=1.0, zorder=4)
            ax.annotate(str(index + 1), (r["mean_motion_time_s"], r["task_success"]), xytext=((5, 5), (5, -12), (-12, 5), (-12, -12))[index % 4],
                        textcoords="offset points", fontsize=8, color=ink, zorder=5)
        if condition == "normal":
            ax.axhline(reference["normal_task_success_min"], color=muted, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
            ax.text(0.02, reference["normal_task_success_min"] + 0.004, "reference 0.95", transform=ax.get_yaxis_transform(), fontsize=7.5, color=muted)
        ax.set_title(titles.get(condition, "All three conditions"), fontsize=10, loc="left")
        ax.set_xlabel("Mean simulated motion time per scheduled episode (s)")
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Task success (correct class and no motion failure)")
    low = min(r["task_success_ci_low"] for (m, c), r in rows.items() if m in names and r["task_success_ci_low"] is not None)
    axes[0].set_ylim(max(0.0, low - 0.03), 1.012)
    used = list(dict.fromkeys(rows[(n, POOLED)]["selector"] for n in names))
    family = {"fixed_sequence": "Fixed Sequence", "bc_move_only": "Original BC (move-only)", "robot_cost_bc": "Robot-Cost BC", "ppo_bc_nostop": "Original PPO-BC-NoSTOP",
              "ppo_robot_cost": "Robot-Cost PPO", "cheapest_feasible": "Cheapest feasible view"}
    handles = [Line2D([], [], marker="o", linestyle="none", color=COLOR[k], label=family[k], markersize=7) for k in used]
    if any((rows[(n, POOLED)]["move_weight"] or 0) > 0 for n in names):
        handles += [Line2D([], [], marker="o", linestyle="none", color=muted, label="frozen selector", markersize=7),
                    Line2D([], [], marker="D", linestyle="none", color=muted, label="with robot-time reranking", markersize=7)]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 6), frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    key = "    ".join(f"{i + 1} {label(n)}" for i, n in enumerate(names))
    fig.text(0.5, 0.012, key + f"\nAll methods: endpoint feasibility mask and the frozen risk-cost STOP. Bars: object-clustered 95% bootstrap intervals ({objects} objects). {note}",
             ha="center", va="bottom", fontsize=7.5, color=muted, wrap=True)
    fig.tight_layout(rect=(0, 0.075, 1, 0.92))
    fig.savefig(out / "task_success_motion_cost.png", dpi=170, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8.0, 1.35 * len(names) + 2.5), 4.4))
    width = 0.8 / len(panels)
    shades = {"normal": 1.0, "low_light": 0.72, "partial_occlusion": 0.48, POOLED: 0.26}
    top = 0.0
    for j, condition in enumerate(panels):
        for i, name in enumerate(names):
            r = rows[(name, condition)]
            value = r["cost_per_successful_task_s"]
            if value is None:
                continue
            x = i + (j - (len(panels) - 1) / 2) * width
            ax.bar(x, value, width=width * 0.9, color=COLOR[r["selector"]], alpha=shades[condition], zorder=3)
            high = value
            if r["cost_per_successful_task_ci_low"] is not None:
                ax.errorbar(x, value, yerr=[[value - r["cost_per_successful_task_ci_low"]], [r["cost_per_successful_task_ci_high"] - value]],
                            fmt="none", ecolor=ink, elinewidth=0.7, alpha=0.6, zorder=4)
                high = r["cost_per_successful_task_ci_high"]
            top = max(top, high)
            if condition == POOLED:
                ax.text(x, high + 0.06, f"{value:.2f}", ha="center", va="bottom", fontsize=7.5, color=ink)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([label(n).replace(" ", "\n", 1) for n in names], fontsize=8)
    ax.set_ylabel("Total simulated motion time / successful tasks (s)")
    ax.grid(True, axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    shade_handles = [plt.Rectangle((0, 0), 1, 1, color=muted, alpha=shades[c], label=titles.get(c, "All three conditions")) for c in panels]
    ax.set_ylim(0, top * 1.25)
    ax.legend(handles=shade_handles, ncol=4, frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Cost per successful task (all executed motion, failed episodes included, over the successful tasks)", fontsize=10, loc="left")
    fig.text(0.5, 0.01, f"Bars: object-clustered 95% bootstrap intervals ({objects} objects). Number: all three conditions. {note}", ha="center", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "cost_per_successful_task.png", dpi=170, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main

def run(args) -> int:
    S, B3, A = load_script("r2_phase3_stage3c_cost_aware_selection"), load_script("r2_phase3_stage3b_adaptive_stop"), load_script("r2_phase3_stage3b_analysis")
    cfg = S.load_config(args.config)
    conditions, reference = cfg["conditions"], cfg["reliability_reference"]
    boot = A.Bootstrap(int(cfg["bootstrap"]["samples"]), int(cfg["bootstrap"]["seed"]))
    out = args.results
    out.mkdir(parents=True, exist_ok=True)
    dev = cfg["development"]
    folders = {"pilot": "development_pilot", "extend": "development_extension", "c6dev": "development_c6", "eval": "evaluation", "repeat": "evaluation_repeat"}
    raw, provenance, counts = {}, {}, {}
    for folder, stage in folders.items():
        path = args.output / folder
        if not path.exists():
            continue
        episodes = S.load_episodes(path)
        split = dev["split"] if folder in ("pilot", "extend", "c6dev") else cfg["evaluation"]["split"]
        if any(e["split"] != split for e in episodes):
            raise SystemExit(f"{folder}: an episode is not from {split}")
        raw[folder] = episodes
        provenance[folder] = json.loads((path / "provenance.json").read_text(encoding="utf-8"))
        manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.glob("run_manifest_*.json"))]
        counts[folder] = {"episodes": len(episodes), "run_errors": sum(len(m["errors"]) for m in manifests),
                          "invocations": [{k: m.get(k) for k in ("started", "finished", "conditions", "episodes_run", "episodes_reused")} for m in manifests]}
    outcomes = [enrich(S, B3, e, folders[f]) for f, episodes in raw.items() for e in episodes]
    # Development on all 216 scenes: pilot + extension (+ C6) for the methods that have every scene.
    dev_all = [dict(o, stage="development_216") for o in outcomes if o["stage"] in ("development_pilot", "development_extension", "development_c6")]
    expected = len(conditions) * len(S.split_objects(load_script("r2_robot_baselines"), dev["split"])) * (len(dev["pilot_starts"]) + len(dev["extension_starts"]))
    complete = {m for m, n in Counter(o["method"] for o in dev_all).items() if n == expected}
    dev_all = [o for o in dev_all if o["method"] in complete]
    history = stage3b_reference(conditions)
    tables = {"development_pilot": [o for o in outcomes if o["stage"] == "development_pilot"], "development_216": dev_all,
              "evaluation": [o for o in outcomes if o["stage"] == "evaluation"], "evaluation_repeat": [o for o in outcomes if o["stage"] == "evaluation_repeat"]}
    order = lambda names: sorted(names, key=lambda n: (n[:2], n))   # noqa: E731

    summary, pairs, diagnostics, overhead = [], [], [], []
    for stage, rows in tables.items():
        methods = order({o["method"] for o in rows})
        by = {m: [o for o in rows if o["method"] == m] for m in methods}
        for m in methods:
            for c in [*conditions, POOLED]:
                subset = [o for o in by[m] if c == POOLED or o["condition"] == c]
                if subset:
                    summary.append(summary_row(A, B3, boot, stage, m, c, subset))
                    diagnostics.append(diagnostics_row(stage, m, c, subset))
            control = next((v for k, (p, v) in S.RERANKED.items() if m.startswith(p + "_w")), None)
            control = {"c3_robot_cost_bc": "c1_bc", "c6_ppo_robot_cost": "c4_ppo", "c7_cheapest": "c0_fixed"}.get(m, control)
            overhead.append(overhead_row(stage, m, by[m], by.get(control)))
        comparisons = []
        for m in methods:
            if m.startswith("c2_bc_w"):
                comparisons += [("reranking_vs_frozen_selector", m, "c1_bc"), ("robot_cost_bc_vs_reranked_bc", "c3_robot_cost_bc", m)]
            if m.startswith("c5_ppo_w"):
                comparisons += [("reranking_vs_frozen_selector", m, "c4_ppo"), ("robot_cost_ppo_vs_reranked_ppo", "c6_ppo_robot_cost", m)]
            if m != "c0_fixed":
                comparisons.append(("selector_vs_fixed_sequence", m, "c0_fixed"))
            if m not in ("c7_cheapest", "c0_fixed"):
                comparisons.append(("selector_vs_cheapest_view", m, "c7_cheapest"))
        comparisons += [("robot_cost_bc_vs_original_bc", "c3_robot_cost_bc", "c1_bc"), ("robot_cost_ppo_vs_original_ppo", "c6_ppo_robot_cost", "c4_ppo"),
                        ("ppo_vs_bc", "c4_ppo", "c1_bc")]
        for kind, a, b in comparisons:
            if a in by and b in by:
                for c in [*conditions, POOLED]:
                    row = paired(A, boot, kind, stage, a, b, c, [o for o in by[a] if c == POOLED or o["condition"] == c],
                                 [o for o in by[b] if c == POOLED or o["condition"] == c])
                    if row:
                        pairs.append(row)
    # Repeat run against the first run, and the first run against the stage-3B session (zero-weight controls only).
    first, again = tables["evaluation"], tables["evaluation_repeat"]
    for m in order({o["method"] for o in again}):
        for c in [*conditions, POOLED]:
            row = paired(A, boot, "repeat_run_vs_first_run", "evaluation_repeat", m, m, c, [o for o in again if o["method"] == m and (c == POOLED or o["condition"] == c)],
                         [o for o in first if o["method"] == m and (c == POOLED or o["condition"] == c)])
            if row:
                pairs.append(row)
    for m in STAGE3B_SAME:
        for c in [*conditions, POOLED]:
            row = paired(A, boot, "this_session_vs_stage3b_session_historical", "evaluation", m, f"stage3b:{STAGE3B_SAME[m]}", c,
                         [o for o in first if o["method"] == m and (c == POOLED or o["condition"] == c)],
                         [o for o in history if o["method"] == m and (c == POOLED or o["condition"] == c)])
            if row:
                pairs.append(row)

    # ---- cost estimator diagnostics
    estimator = []
    matrix = S.matrix_table(args.output)
    pr17 = {}
    with open(ROOT / "docs" / "results" / "r2" / "transitions_isaac.csv", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            pr17[f"{r['source']}>{r['target']}"] = {"mean_s": float(r["sim_execution_time_s"])}
    for folder, episodes in raw.items():
        moves = [s["move"] for e in episodes for s in e["steps"] if s.get("move") and s["move"].get("success")]
        if not moves:
            continue
        planned, executed = np.array([m["planned_duration_s"] for m in moves]), np.array([m["sim_execution_time_s"] for m in moves])
        row = {"stage": folders[folder], "executed_moves": len(moves), "mean_planned_s": float(planned.mean()), "mean_executed_sim_s": float(executed.mean()),
               "mean_executed_minus_planned_s": float((executed - planned).mean()), "max_executed_minus_planned_s": float((executed - planned).max()),
               "spearman_planned_vs_executed": S.spearman(planned, executed),
               "candidate_plans": sum(len(s.get("previews", [])) for e in episodes for s in e["steps"]),
               "candidate_plan_failures": sum(not p["success"] for e in episodes for s in e["steps"] for p in s.get("previews", [])),
               "cost_fallbacks": sum(bool(s.get("cost_fallback")) for e in episodes for s in e["steps"]),
               "max_preview_vs_executed_plan_gap_s": max((o["max_preview_plan_gap_s"] for o in outcomes if o["stage"] == folders[folder] and o["max_preview_plan_gap_s"] is not None), default=None)}
        for name, table in (("training_object_matrix", matrix), ("pr17_r2_placement_matrix", pr17 and {"pairs": pr17})):
            if table and table["pairs"]:
                v = S.matrix_validation(table, episodes)
                row.update({f"{name}_spearman_vs_planned": v["spearman"], f"{name}_mean_abs_error_s": v["mean_abs_error_s"], f"{name}_p95_abs_error_s": v.get("p95_abs_error_s")})
        estimator.append(row)
    matrix_rows = [{"source": k.split(">")[0], "target": k.split(">")[1], "training_objects_mean_planned_s": v["mean_s"], "training_objects_sd_s": v["sd_s"],
                    "scenes": v["n"], "pr17_r2_placement_executed_s": pr17.get(k, {}).get("mean_s")} for k, v in matrix["pairs"].items()]

    episode_columns = ("stage", "split", "condition", "class_name", "instance_id", "start_index", "method", "selector", "move_weight", "views", "num_views",
                       "task_success", "belief_correct_at_end", "front_correct", "status", "termination_reason", "motion_failure", "unresolved_termination",
                       "motion_time_s", "planned_motion_time_s", "final_entropy", "final_margin", "final_risk", "decisions", "actions_changed",
                       "stop_comparable_decisions", "stops_changed", "continued_where_original_would_stop", "stopped_where_original_would_continue",
                       "belief_correct_when_original_would_stop", "one_step_planned_saving_s", "cost_fallbacks", "candidate_plans", "candidate_plan_failures",
                       "wrong_risk_cost_stop", "budget_exhausted_error", "decisions_with_masked_view", "infeasible_views", "cost_estimation_wall_s",
                       "execution_planning_wall_s", "inference_wall_s", "render_wall_s", "execution_wall_s", "task_wall_s", "physx_contacts",
                       "min_world_clearance_m", "max_preview_plan_gap_s")
    A.write_csv(out / "episode_results.csv", [{k: o.get(k) for k in episode_columns} for o in outcomes])
    A.write_csv(out / "method_condition_summary.csv", summary)
    A.write_csv(out / "paired_comparisons.csv", pairs)
    A.write_csv(out / "rerank_stop_diagnostics.csv", diagnostics)
    A.write_csv(out / "overhead_and_safety.csv", overhead)
    A.write_csv(out / "cost_estimator_diagnostics.csv", estimator)
    if matrix_rows:
        A.write_csv(out / "cost_matrix_training_objects.csv", matrix_rows)

    manifest = json.loads(S.MANIFEST_FILE.read_text(encoding="utf-8")) if S.MANIFEST_FILE.exists() else None
    stage2_cfg = load_script("r2_phase3_stage2_visual_shift").vs.load_stage2_config(ROOT / S.load_config(ROOT / cfg["stage3b_config"])["stage2_config"])
    titles = {c: stage2_cfg["conditions"][c]["title"] for c in conditions}
    training = ppo_training_record(args.output, manifest)
    if training:
        (out / "ppo_training.json").write_text(json.dumps(training, indent=1), encoding="utf-8")
    if manifest and tables["evaluation"]:
        names = [n for n in manifest["run_methods"]]
        figures(out, summary, names, conditions, titles, reference, len({o["instance_id"] for o in tables["evaluation"]}), "Exploratory dev_test objects.")
    (out / "provenance.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_sha256": S.text_sha(args.config),
        "manifest_sha256": S.text_sha(S.MANIFEST_FILE) if manifest else None,
        "stages": {f: {"fingerprint": p["fingerprint"], "git": p.get("git"), "details": p["details"], **counts[f]} for f, p in provenance.items()},
        "matrix_scenes": matrix["scenes"], "bootstrap": cfg["bootstrap"], "final_test_read": False}, indent=1), encoding="utf-8")
    for stage in tables:
        print(f"--- {stage}")
        for r in summary:
            if r["stage"] == stage and r["condition"] == POOLED:
                f = lambda v: "-" if v is None else f"{v:.2f}"   # noqa: E731
                print(f"  {r['label']:32s} n={r['scheduled']:3d} success {r['task_successes']:3d} ({r['task_success']:.3f})  time {r['mean_motion_time_s']:.2f}s "
                      f"[{f(r['mean_motion_time_ci_low'])},{f(r['mean_motion_time_ci_high'])}]  per success {f(r['cost_per_successful_task_s'])}s  "
                      f"views {r['mean_views']:.2f}  fail {r['motion_failures']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r2_phase3_stage3c_cost_aware_selection.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase3_stage3c")
    parser.add_argument("--results", type=Path, default=ROOT / "docs" / "results" / "r2_phase3_stage3c")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
