"""R2 Phase 3, stage 3B: tables and figures from the stored episodes (CPU, no model is loaded).

    python scripts/r2_phase3_stage3b_analysis.py

Reads ``outputs/r2_phase3_stage3b/{dev,devcheck,eval,repeat}``, the frozen
``docs/results/r2_phase3_stage3b/selected_stop_config.json`` and, as a historical reference only, the
stage-3A table of the stage-2 episodes. Writes the consolidated results to
``docs/results/r2_phase3_stage3b``. Stages that have not been run are left out; nothing is invented.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.adaptive_stop import NO_FEASIBLE_VIEW, POLICY_STOP, StopConfig  # noqa: E402
from policy.stop_rules import signals_from_fused  # noqa: E402
from simulation.camera_views import VIEW_IDS  # noqa: E402

POOLED = "pooled"
EXTERNAL = ("confidence_threshold", "margin_stop", "risk_cost_stop")
STAGE2_METHODS = {"bc_full": "stage2_bc_full", "ppo_bc_nostop": "stage2_ppo_bc_nostop", "fixed_sequence": "stage2_fixed_sequence"}
SELECTOR_LABEL = {"bc_full": "Full BC", "ppo_bc_nostop": "PPO-BC-NoSTOP", "fixed_sequence": "Fixed Sequence"}
SELECTOR_COLOR = {"bc_full": "#2a78d6", "ppo_bc_nostop": "#eb6834", "fixed_sequence": "#1baf7a"}   # validated categorical slots 1-3


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else (f"{v:.6g}" if isinstance(v, float) else v)) for k, v in row.items()})


def stop_label(config: dict) -> str:
    rule = config["external_rule"]
    text = {"entropy": f"entropy <= {config['threshold']:.2f}", "margin": f"margin >= {config['threshold']:.2f}",
            "risk_cost": f"risk <= {config['threshold']:g}/s x planned time", "none": "no external stop"}[rule]
    if rule != "none" and config["min_views"] != 2:
        text += f" from view {config['min_views']}"
    if config["mover"] == "bc_full":
        gate = config.get("gate_margin")
        text += {"accept": " + learned STOP", "gate": f" + learned STOP gated at margin {gate if gate is not None else 0:.2f}",
                 "mask": " (learned STOP masked)"}[config["learned_stop"]]
    return text


# --------------------------------------------------------------------------- enrichment

def rejection_fields(steps: list[dict], class_index: int) -> dict:
    """What happened after the first refused learned STOP (closed-loop episodes only)."""
    index = next((i for i, s in enumerate(steps) if s.get("learned_stop_accepted") is False), None)
    if index is None:
        return {"first_rejection_views": None, "belief_correct_at_first_rejection": None, "views_after_first_rejection": None,
                "motion_time_after_first_rejection_s": None}
    later = [s["move"] for s in steps[index:] if s.get("move")]
    return {"first_rejection_views": index + 1, "belief_correct_at_first_rejection": bool(steps[index]["prediction"] == class_index),
            "views_after_first_rejection": len(steps) - 1 - index,
            "motion_time_after_first_rejection_s": float(sum(m.get("sim_execution_time_s", 0.0) for m in later))}


def closed_outcome(S, e: dict, stage: str) -> dict:
    o = S.outcome_from_episode(e)
    steps = e["steps"]
    o.update(stage=stage, front_correct=bool(steps[0]["prediction"] == e["class_index"]) if steps else None,
             **rejection_fields(steps, e["class_index"]))
    return o


def replay_outcome(S, e: dict, method: str, config: StopConfig, risk_model, stage: str) -> dict:
    o = S.outcome_from_replay(e, method, config, risk_model)
    o.update(stage=stage, front_correct=bool(e["steps"][0]["prediction"] == e["class_index"]),
             **rejection_fields([], e["class_index"]))
    return o


def stage2_reference(conditions: list[str]) -> list[dict]:
    """The stage-2 episodes of the three selectors (no mask, another session): historical reference only."""
    path = ROOT / "docs" / "results" / "r2_phase3_stage3a" / "episode_outcomes.csv"
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["method"] not in STAGE2_METHODS or r["condition"] not in conditions:
                continue
            failed = r["execution_status"] != "completed"
            rows.append({"stage": "stage2_reference", "condition": r["condition"], "instance_id": r["instance_id"], "class_name": r["class_name"],
                         "start_index": int(r["start_index"]), "method": STAGE2_METHODS[r["method"]], "num_views": int(r["num_observations"]),
                         "views": "-".join(json.loads(r["views"])), "task_success": r["task_success"] == "True",
                         "belief_correct_at_end": r["last_observed_correct"] == "True", "status": "failed" if failed else "completed",
                         "termination_reason": r["termination_reason"], "motion_failure": r["failure_kind"] or None, "unresolved_termination": False,
                         "motion_time_s": float(r["c_motion_sim_s"]), "front_correct": r["first_correct"] == "True", "failed": failed,
                         "learned_stops_proposed": int(r["termination_reason"] == "policy_stop"), "learned_stops_rejected": 0,
                         "decisions": None, "decisions_with_masked_view": None, "mask_changed_choice": None, "infeasible_views": None})
    return rows


# --------------------------------------------------------------------------- statistics

class Bootstrap:
    """Object-clustered percentile bootstrap; the same resampled objects are used for every statistic of a group size."""

    def __init__(self, samples: int, seed: int) -> None:
        self.samples, self.seed, self.cache = samples, seed, {}

    def indices(self, count: int) -> np.ndarray:
        if count not in self.cache:
            self.cache[count] = np.random.default_rng(self.seed).integers(0, count, size=(self.samples, count))
        return self.cache[count]

    def interval(self, per_object: np.ndarray, statistic) -> tuple[float | None, float | None]:
        """``per_object`` is [objects, columns] of sums; ``statistic`` maps [samples, columns] sums to [samples] values."""
        if len(per_object) < 2:
            return None, None
        sums = per_object[self.indices(len(per_object))].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = statistic(sums)
        values = values[np.isfinite(values)]
        if not len(values):
            return None, None
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)


def per_object(outcomes: list[dict], columns) -> tuple[list[str], np.ndarray]:
    table = defaultdict(lambda: np.zeros(len(columns)))
    for o in outcomes:
        table[o["instance_id"]] += np.array([float(c(o)) for c in columns])
    ids = sorted(table)
    return ids, np.array([table[i] for i in ids])


def summary_row(S, boot: Bootstrap, stage: str, method: str, condition: str, outcomes: list[dict], config: dict | None) -> dict:
    base = S.summarize(outcomes)
    _, table = per_object(outcomes, (lambda o: 1, lambda o: o["task_success"], lambda o: o["motion_time_s"]))
    success = boot.interval(table, lambda s: s[:, 1] / s[:, 0])
    cost = boot.interval(table, lambda s: s[:, 2] / s[:, 0])
    per_success = boot.interval(table, lambda s: s[:, 2] / s[:, 1])
    front_wrong = [o for o in outcomes if o["front_correct"] is False]
    reasons = Counter(o["termination_reason"] for o in outcomes)
    return {"stage": stage, "method": method, "selector": None if config is None else config["mover"],
            "stopping": "stage-2 protocol, no feasibility mask" if config is None else stop_label(config),
            "condition": condition, "objects": len({o["instance_id"] for o in outcomes}), **base,
            "task_success_ci_low": success[0], "task_success_ci_high": success[1],
            "mean_motion_time_ci_low": cost[0], "mean_motion_time_ci_high": cost[1],
            "cost_per_successful_task_ci_low": per_success[0], "cost_per_successful_task_ci_high": per_success[1],
            "motion_failure_rate": base["motion_failures"] / base["scheduled"], "unresolved_termination_rate": base["unresolved_terminations"] / base["scheduled"],
            "front_wrong": len(front_wrong), "front_wrong_recovered": sum(o["task_success"] for o in front_wrong),
            "recognition_recovery_rate": (sum(o["task_success"] for o in front_wrong) / len(front_wrong)) if front_wrong else None,
            "termination_reasons": json.dumps(dict(sorted(reasons.items())))}


def paired_row(boot: Bootstrap, kind: str, stage: str, a_name: str, b_name: str, condition: str, a: list[dict], b: list[dict]) -> dict | None:
    key = lambda o: (o["condition"], o["instance_id"], o["start_index"])   # noqa: E731
    index = {key(o): o for o in b}
    pairs = [(o, index[key(o)]) for o in a if key(o) in index]
    if not pairs:
        return None
    merged = [{"instance_id": x["instance_id"], "sa": x["task_success"], "sb": y["task_success"], "ta": x["motion_time_s"], "tb": y["motion_time_s"]} for x, y in pairs]
    _, table = per_object(merged, (lambda o: 1, lambda o: o["sa"], lambda o: o["sb"], lambda o: o["ta"], lambda o: o["tb"]))
    n, sa, sb, ta, tb = table.sum(axis=0)
    d_success = boot.interval(table, lambda s: (s[:, 1] - s[:, 2]) / s[:, 0])
    d_time = boot.interval(table, lambda s: (s[:, 3] - s[:, 4]) / s[:, 0])
    relative = boot.interval(table, lambda s: s[:, 3] / s[:, 4] - 1.0)
    return {"comparison": kind, "stage": stage, "method": a_name, "reference": b_name, "condition": condition, "paired_scenes": int(n),
            "objects": len(table), "task_success": sa / n, "reference_task_success": sb / n, "task_success_difference": (sa - sb) / n,
            "task_success_difference_ci_low": d_success[0], "task_success_difference_ci_high": d_success[1],
            "method_only_success": sum(x["task_success"] and not y["task_success"] for x, y in pairs),
            "reference_only_success": sum(y["task_success"] and not x["task_success"] for x, y in pairs),
            "mean_motion_time_s": ta / n, "reference_mean_motion_time_s": tb / n, "motion_time_difference_s": (ta - tb) / n,
            "motion_time_difference_ci_low": d_time[0], "motion_time_difference_ci_high": d_time[1],
            "relative_motion_time_difference": (ta / tb - 1.0) if tb > 0 else None,
            "relative_motion_time_difference_ci_low": relative[0], "relative_motion_time_difference_ci_high": relative[1],
            "cost_per_successful_task_s": ta / sa if sa else None, "reference_cost_per_successful_task_s": tb / sb if sb else None,
            "same_view_sequence": sum(x["views"] == y["views"] for x, y in pairs),
            "same_termination_reason": sum(x["termination_reason"] == y["termination_reason"] for x, y in pairs),
            "same_task_success": sum(x["task_success"] == y["task_success"] for x, y in pairs),
            "mean_abs_motion_time_difference_s": float(np.mean([abs(x["motion_time_s"] - y["motion_time_s"]) for x, y in pairs]))}


def stop_row(stage: str, method: str, condition: str, outcomes: list[dict]) -> dict:
    n = len(outcomes)
    reasons = Counter(o["termination_reason"] for o in outcomes)
    learned = [o for o in outcomes if o["termination_reason"] == POLICY_STOP]
    external = [o for o in outcomes if o["termination_reason"] in EXTERNAL]
    budget = [o for o in outcomes if o["termination_reason"] == "budget_exhausted"]
    rejected = [o for o in outcomes if o.get("first_rejection_views") is not None]
    wrong_then = [o for o in rejected if o["belief_correct_at_first_rejection"] is False]
    right_then = [o for o in rejected if o["belief_correct_at_first_rejection"] is True]
    rate = lambda part, whole: (len(part) / len(whole)) if whole else None   # noqa: E731
    return {"stage": stage, "method": method, "condition": condition, "scheduled": n,
            **{f"ended_{r}": reasons.get(r, 0) for r in ("policy_stop", *EXTERNAL, "budget_exhausted", NO_FEASIBLE_VIEW, "motion_failure")},
            "accepted_learned_stops": len(learned), "accepted_learned_stops_wrong": sum(not o["belief_correct_at_end"] for o in learned),
            "incorrect_learned_stop_rate": rate([o for o in learned if not o["belief_correct_at_end"]], learned),
            "external_stops": len(external), "external_stops_wrong": sum(not o["belief_correct_at_end"] for o in external),
            "incorrect_external_stop_rate": rate([o for o in external if not o["belief_correct_at_end"]], external),
            "budget_stops": len(budget), "budget_stops_wrong": sum(not o["belief_correct_at_end"] for o in budget),
            "episodes_with_refused_learned_stop": len(rejected),
            "refused_while_wrong": len(wrong_then), "refused_while_wrong_then_task_success": sum(o["task_success"] for o in wrong_then),
            "refused_while_right": len(right_then), "refused_while_right_then_task_success": sum(o["task_success"] for o in right_then),
            "mean_views_after_refusal": float(np.mean([o["views_after_first_rejection"] for o in rejected])) if rejected else None,
            "mean_motion_time_after_refusal_s": float(np.mean([o["motion_time_after_first_rejection_s"] for o in rejected])) if rejected else None,
            "mean_views": float(np.mean([o["num_views"] for o in outcomes]))}


def feasibility_row(stage: str, method: str, condition: str, outcomes: list[dict]) -> dict:
    kinds = Counter(o["motion_failure"] for o in outcomes if o["failed"])
    known = [o for o in outcomes if o["decisions"] is not None]
    decisions = sum(o["decisions"] for o in known)
    return {"stage": stage, "method": method, "condition": condition, "scheduled": len(outcomes),
            "scenes_with_infeasible_view": sum(bool(o["infeasible_views"]) for o in known) if known else None,
            "selection_decisions": decisions if known else None,
            "decisions_with_a_masked_view": sum(o["decisions_with_masked_view"] for o in known) if known else None,
            "decisions_changed_by_the_mask": sum(o["mask_changed_choice"] for o in known) if known else None,
            "share_of_decisions_changed": (sum(o["mask_changed_choice"] for o in known) / decisions) if decisions else None,
            "no_feasible_view_terminations": sum(o["termination_reason"] == NO_FEASIBLE_VIEW for o in outcomes),
            "motion_failures": sum(o["failed"] for o in outcomes),
            "infeasible_viewpoint_requests": kinds.get("infeasible_viewpoint", 0) + kinds.get("unreachable_endpoint", 0),
            "motion_failure_kinds": json.dumps(dict(sorted(kinds.items())))}


def scene_census(folder: Path, stage: str) -> list[dict]:
    rows = []
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/scenes/*/start_*.json"))]
    for condition in sorted({r["condition"] for r in records}):
        scenes = [r for r in records if r["condition"] == condition]
        counts = Counter(v for r in scenes for v in r["infeasible_views"])
        rows.append({"stage": stage, "method": "scene_census", "condition": condition, "scheduled": len(scenes),
                     "scenes_with_infeasible_view": sum(bool(r["infeasible_views"]) for r in scenes),
                     "objects_with_infeasible_view": len({r["instance_id"] for r in scenes if r["infeasible_views"]}),
                     **{f"infeasible_{v}": counts.get(v, 0) for v in VIEW_IDS},
                     "planner_world_margin_m": scenes[0]["planner_margins_m"]["world"], "planner_self_margin_m": scenes[0]["planner_margins_m"]["self"]})
    return rows


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    positive, negative = scores[labels], scores[~labels]
    if not len(positive) or not len(negative):
        return None
    greater = (positive[:, None] > negative[None, :]).sum() + 0.5 * (positive[:, None] == negative[None, :]).sum()
    return float(greater / (len(positive) * len(negative)))


def risk_rows(risk_model, episodes: list[dict], stage: str, conditions: list[str]) -> list[dict]:
    """Calibration of the R3 risk estimate on the states of the robot episodes (all steps)."""
    states = []
    for e in episodes:
        fused = []
        for s in e["steps"]:
            fused.append(np.asarray(s["probabilities"], dtype=float))
            states.append({"condition": e["condition"], "views": len(fused), "risk": risk_model.predict(signals_from_fused(fused)),
                           "wrong": s["prediction"] != e["class_index"], "confidence": float(max(s["probabilities"]))})
    rows = []
    for condition in [*conditions, POOLED]:
        for views in ("all", 1, 2, 3, 4):
            part = [s for s in states if (condition == POOLED or s["condition"] == condition) and (views == "all" or s["views"] == views)]
            if not part:
                continue
            risk, wrong = np.array([s["risk"] for s in part]), np.array([s["wrong"] for s in part])
            bins = np.clip((risk * 10).astype(int), 0, 9)
            ece = sum(abs(risk[bins == b].mean() - wrong[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
            rows.append({"stage": stage, "condition": condition, "views": views, "states": len(part), "wrong_states": int(wrong.sum()),
                         "error_rate": float(wrong.mean()), "mean_risk": float(risk.mean()), "risk_minus_error_rate": float(risk.mean() - wrong.mean()),
                         "auroc": auroc(risk, wrong), "ece_10_bins": float(ece), "brier": float(np.mean((risk - wrong) ** 2)),
                         "one_minus_confidence_mean": float(np.mean([1 - s["confidence"] for s in part])),
                         "auroc_of_one_minus_confidence": auroc(np.array([1 - s["confidence"] for s in part]), wrong)})
    return rows


# --------------------------------------------------------------------------- figures

MARKERS = {"entropy": "o", "margin": "s", "risk_cost": "D", "none": "x"}


def marker_for(config: dict) -> str:
    if config["mover"] == "bc_full" and config["learned_stop"] == "gate":
        return "^"
    return MARKERS[config["external_rule"]]


def short_label(name: str) -> str:
    return (name.replace("control_", "C: ").replace("e1_", "E1: ").replace("e2_", "E2: ").replace("e3_", "E3: ").replace("e4_", "E4: ")
            .replace("shared_", "S: ").replace("ablation_", "A: ").replace("_", " "))


def figures(out: Path, summary: list[dict], methods: dict, conditions: list[str], titles: dict, reference: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, grid = "#1f1f1d", "#6b6a63", "#e4e2da"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "text.color": ink, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    rows = {(r["method"], r["condition"]): r for r in summary if r["stage"] == "evaluation"}
    history = {(r["method"], r["condition"]): r for r in summary if r["stage"] == "stage2_reference"}
    names = [n for n in methods if (n, POOLED) in rows]
    if not names:
        return
    panels = [*conditions, POOLED]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.6), sharey=True)
    for ax, condition in zip(axes, panels):
        for (method, c), r in history.items():
            if c == condition:
                selector = next(k for k, v in STAGE2_METHODS.items() if v == method)
                ax.scatter(r["mean_motion_time_s"], r["task_success"], s=46, facecolors="none", edgecolors=SELECTOR_COLOR[selector], linewidths=1.2, marker="o", zorder=2)
        for index, name in enumerate(names):
            r, config = rows[(name, condition)], methods[name]
            color = SELECTOR_COLOR[config["mover"]]
            ax.errorbar(r["mean_motion_time_s"], r["task_success"],
                        xerr=[[r["mean_motion_time_s"] - r["mean_motion_time_ci_low"]], [r["mean_motion_time_ci_high"] - r["mean_motion_time_s"]]],
                        yerr=[[r["task_success"] - r["task_success_ci_low"]], [r["task_success_ci_high"] - r["task_success"]]],
                        fmt="none", ecolor=color, elinewidth=0.8, alpha=0.45, zorder=3)
            ax.scatter(r["mean_motion_time_s"], r["task_success"], s=62, color=color, marker=marker_for(config), edgecolors="white", linewidths=1.0, zorder=4)
            ax.annotate(str(index + 1), (r["mean_motion_time_s"], r["task_success"]), xytext=((5, 5), (5, -12), (-12, 5), (-12, -12))[index % 4], textcoords="offset points", fontsize=8, color=ink, zorder=5)
        if condition == "normal":
            ax.axhline(reference["normal_task_success_min"], color=muted, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
            ax.text(0.02, reference["normal_task_success_min"] + 0.004, "reference 0.95", transform=ax.get_yaxis_transform(), fontsize=7.5, color=muted)
        ax.set_title(titles.get(condition, "All three conditions"), fontsize=10, loc="left")
        ax.set_xlabel("Mean simulated motion time per scheduled episode (s)")
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Task success (correct class and no motion failure)")
    low = min([r["task_success_ci_low"] for (m, c), r in rows.items() if m in names and r["task_success_ci_low"] is not None]
              + [r["task_success"] for r in history.values()])
    axes[0].set_ylim(max(0.0, low - 0.03), 1.012)
    handles = [Line2D([], [], marker="o", linestyle="none", color=SELECTOR_COLOR[k], label=SELECTOR_LABEL[k], markersize=7) for k in SELECTOR_COLOR]
    kinds = {"o": "entropy stop (frozen rule)", "s": "margin stop", "D": "risk-cost stop", "^": "learned STOP with margin gate"}
    used = {marker_for(methods[n]) for n in names}
    handles += [Line2D([], [], marker=m, linestyle="none", color=muted, label=t, markersize=7) for m, t in kinds.items() if m in used]
    handles.append(Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor=muted, label="stage 2 (no mask, earlier session)", markersize=7))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    key = "    ".join(f"{i + 1} {short_label(n)}" for i, n in enumerate(names))
    fig.text(0.5, 0.012, key + "\nBars: object-clustered 95% bootstrap intervals (12 objects). Exploratory dev_test objects.",
             ha="center", va="bottom", fontsize=7.5, color=muted, wrap=True)
    fig.tight_layout(rect=(0, 0.075, 1, 0.9))
    fig.savefig(out / "task_success_motion_cost.png", dpi=170, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8.0, 1.25 * len(names) + 2.5), 4.4))
    width = 0.8 / len(panels)
    shades = {"normal": 1.0, "low_light": 0.72, "partial_occlusion": 0.48, POOLED: 0.26}
    for j, condition in enumerate(panels):
        for i, name in enumerate(names):
            r, config = rows[(name, condition)], methods[name]
            value = r["cost_per_successful_task_s"]
            if value is None:
                continue
            x = i + (j - (len(panels) - 1) / 2) * width
            ax.bar(x, value, width=width * 0.9, color=SELECTOR_COLOR[config["mover"]], alpha=shades[condition], zorder=3)
            if r["cost_per_successful_task_ci_low"] is not None:
                ax.errorbar(x, value, yerr=[[value - r["cost_per_successful_task_ci_low"]], [r["cost_per_successful_task_ci_high"] - value]],
                            fmt="none", ecolor=ink, elinewidth=0.7, alpha=0.6, zorder=4)
            if condition == POOLED:
                ax.text(x, r["cost_per_successful_task_ci_high"] + 0.08 if r["cost_per_successful_task_ci_high"] else value + 0.08, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=7.5, color=ink)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([short_label(n).replace(": ", ":\n", 1) for n in names], fontsize=8)
    ax.set_ylabel("Total simulated motion time / successful tasks (s)")
    ax.grid(True, axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    shade_handles = [plt.Rectangle((0, 0), 1, 1, color=muted, alpha=shades[c], label=titles.get(c, "All three conditions")) for c in panels]
    color_handles = [plt.Rectangle((0, 0), 1, 1, color=SELECTOR_COLOR[k], label=SELECTOR_LABEL[k]) for k in SELECTOR_COLOR]
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.legend(handles=color_handles + shade_handles, ncol=7, frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Cost per successful task (all executed motion, failed episodes included, over the successful tasks)", fontsize=10, loc="left")
    fig.text(0.5, 0.01, "Bars: object-clustered 95% bootstrap intervals (12 objects). Number: all three conditions.", ha="center", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "cost_per_successful_task.png", dpi=170, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main

def pareto(rows: list[dict]) -> set[str]:
    """Methods not dominated in (higher task success, lower mean motion time) among ``rows``."""
    keep = set()
    for r in rows:
        dominated = any((o["task_success"] >= r["task_success"] and o["mean_motion_time_s"] <= r["mean_motion_time_s"])
                        and (o["task_success"] > r["task_success"] or o["mean_motion_time_s"] < r["mean_motion_time_s"]) for o in rows)
        if not dominated:
            keep.add(r["method"])
    return keep


def run(args) -> int:
    S = load_script("r2_phase3_stage3b_adaptive_stop")
    s2 = S.load_script("r2_phase3_stage2_visual_shift")
    cfg = S.load_config(args.config)
    stage2_cfg = s2.vs.load_stage2_config(ROOT / cfg["stage2_config"])
    conditions = cfg["conditions"]
    titles = {c: stage2_cfg["conditions"][c]["title"] for c in conditions}
    risk_model = S.load_risk_model(cfg)
    selected = json.loads(S.SELECTED.read_text(encoding="utf-8"))
    methods = selected["methods"]
    boot = Bootstrap(int(cfg["bootstrap"]["samples"]), int(cfg["bootstrap"]["seed"]))
    out = args.results
    raw = {stage: S.load_episodes(args.output / stage) for stage in ("dev", "devcheck", "eval", "repeat")}
    stages: dict[str, list[dict]] = {}
    rollouts = {m: [e for e in raw["dev"] if e["method"] == f"rollout_{m}"] for m in cfg["development"]["rollouts"]}
    stages["development_replay"] = [replay_outcome(S, e, name, StopConfig.from_dict(config), risk_model, "development_replay")
                                    for name, config in methods.items() for e in rollouts[config["mover"]]]
    stages["development_rollout"] = [closed_outcome(S, e, "development_rollout") for e in raw["dev"]]
    stages["development_closed_loop"] = [closed_outcome(S, e, "development_closed_loop") for e in raw["devcheck"]]
    stages["evaluation"] = [closed_outcome(S, e, "evaluation") for e in raw["eval"]]
    stages["evaluation_repeat"] = [closed_outcome(S, e, "evaluation_repeat") for e in raw["repeat"]]
    stages["stage2_reference"] = stage2_reference(conditions)

    def cell(stage, method, condition):
        return [o for o in stages[stage] if o["method"] == method and (condition == POOLED or o["condition"] == condition)]

    rollout_configs = {name: config.to_dict() for name, config in S.rollout_methods(cfg).items()}
    config_of = lambda name: methods.get(name) or rollout_configs.get(name)   # noqa: E731
    summary, stops, feasibility = [], [], []
    for stage, outcomes in stages.items():
        for method in dict.fromkeys(o["method"] for o in outcomes):
            for condition in [*conditions, POOLED]:
                part = cell(stage, method, condition)
                if not part:
                    continue
                summary.append(summary_row(S, boot, stage, method, condition, part, config_of(method)))
                if stage != "stage2_reference":
                    stops.append(stop_row(stage, method, condition, part))
                if stage in ("evaluation", "development_rollout", "development_closed_loop", "stage2_reference"):
                    feasibility.append(feasibility_row(stage, method, condition, part))
    for stage in ("development_replay", "evaluation"):
        cells = {m: {c: r for r in summary if r["stage"] == stage and r["method"] == m for c in [r["condition"]]} for m in methods}
        pooled = [r for r in summary if r["stage"] == stage and r["condition"] == POOLED]
        front = pareto(pooled)
        for r in summary:
            if r["stage"] == stage and r["condition"] == POOLED and r["method"] in cells and all(c in cells[r["method"]] for c in conditions):
                r["meets_reference_point_estimate"] = S.meets_reference({c: cells[r["method"]][c] for c in conditions}, cfg["reliability_reference"])
                r["on_empirical_pareto_front"] = r["method"] in front
    census = scene_census(args.output / "dev", "development") + scene_census(args.output / "eval", "evaluation")

    controls = {"bc_full": "control_bc_full", "ppo_bc_nostop": "control_ppo_entropy", "fixed_sequence": "control_fixed_entropy"}
    comparisons = []

    def add(kind, stage, a_name, b_name, b_stage=None):
        for condition in [*conditions, POOLED]:
            row = paired_row(boot, kind, stage, a_name, b_name, condition, cell(stage, a_name, condition), cell(b_stage or stage, b_name, condition))
            if row:
                comparisons.append(row)

    shared = selected["shared_stop"]["methods"]
    secondary = selected["shared_stop"].get("secondary_methods") or {}
    for stage in ("evaluation", "development_replay"):
        for name, config in methods.items():
            if name not in controls.values():
                add("candidate_vs_matched_control", stage, name, controls[config["mover"]])
        for a, b in (("ppo", "fixed"), ("bc_moveonly", "fixed"), ("ppo", "bc_moveonly")):
            add("shared_stop_selector_comparison", stage, shared[a], shared[b])
            if secondary:
                add("secondary_shared_stop_selector_comparison", stage, secondary[a], secondary[b])
    for mover, control in controls.items():
        add("control_with_mask_vs_stage2_without_mask_historical", "evaluation", control, STAGE2_METHODS[mover], "stage2_reference")
    for name in methods:
        add("repeat_run_vs_first_run_same_method", "evaluation_repeat", name, name, "evaluation")
        add("closed_loop_vs_replay_same_method_development", "development_closed_loop", name, name, "development_replay")

    episode_rows = [o for stage in ("development_rollout", "development_closed_loop", "evaluation", "evaluation_repeat") for o in stages[stage]]
    columns = ["stage", "condition", "class_name", "instance_id", "start_index", "method", "views", "num_views", "task_success", "belief_correct_at_end",
               "front_correct", "status", "termination_reason", "motion_failure", "unresolved_termination", "motion_time_s", "planned_motion_time_s",
               "final_entropy", "final_margin", "final_risk", "final_confidence", "learned_stops_proposed", "learned_stops_rejected",
               "first_rejection_views", "belief_correct_at_first_rejection", "views_after_first_rejection", "motion_time_after_first_rejection_s",
               "decisions", "decisions_with_masked_view", "mask_changed_choice", "infeasible_views", "planning_wall_s", "inference_wall_s"]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episode_results.csv", [{c: o.get(c) for c in columns} for o in episode_rows])
    write_csv(out / "method_condition_summary.csv", summary)
    write_csv(out / "paired_comparisons.csv", comparisons)
    write_csv(out / "stop_diagnostics.csv", stops)
    write_csv(out / "feasibility_diagnostics.csv", census + feasibility)
    calibration = risk_rows(risk_model, raw["dev"], "development_rollout", conditions) + risk_rows(risk_model, raw["eval"], "evaluation", conditions)
    write_csv(out / "risk_calibration.csv", calibration)
    figures(out, summary, methods, conditions, titles, cfg["reliability_reference"])
    fingerprints = {}
    for stage in raw:
        record = args.output / stage / "provenance.json"
        if record.exists():
            saved = json.loads(record.read_text(encoding="utf-8"))
            manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.output / stage).glob("run_manifest_*.json"))]
            fingerprints[stage] = {"fingerprint": saved["fingerprint"], "created": saved["created"], "git": saved["git"],
                                   "stage2_fingerprint": saved["details"]["stage2_fingerprint"],
                                   "stage3b_files_sha256": saved["details"]["stage3b_files_sha256"], "episodes": len(raw[stage]),
                                   "run_errors": sum(len(m["errors"]) for m in manifests),
                                   "runs": [{"conditions": m["conditions"], "started": m["started"], "finished": m.get("finished"), "episodes_run": m["episodes_run"]} for m in manifests],
                                   "episode_fingerprints_match": all(e.get("provenance_fingerprint") == saved["fingerprint"] for e in raw[stage])}
    base = S.load_script("r2_robot_baselines")
    models = base.frozen_models()
    (out / "provenance.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_sha256": S.text_sha(args.config), "selected_stop_config_sha256": S.text_sha(S.SELECTED),
        "risk_model_sha256": cfg["risk_model"]["sha256"],
        "models_sha256": {"recognizer": base.sha(base.V3 / "recognizer" / "best.pt"), "calibration": base.sha(base.V3 / "recognizer" / "calibration.json"),
                          **{k: v["sha256"] for k, v in models.items()}},
        "stages": fingerprints, "bootstrap": cfg["bootstrap"], "final_test_accessed": False}, indent=1), encoding="utf-8")
    for r in summary:
        if r["condition"] == POOLED and r["stage"] in ("evaluation", "development_replay", "stage2_reference"):
            print(f"{r['stage']:20s} {r['method']:32s} n={r['scheduled']:3d} success {r['task_success']:.3f}  time {r['mean_motion_time_s']:.2f}s  "
                  f"per success {r['cost_per_successful_task_s']:.2f}s  views {r['mean_views']:.2f}  fail {r['motion_failures']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r2_phase3_stage3b_adaptive_stop.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase3_stage3b")
    parser.add_argument("--results", type=Path, default=ROOT / "docs" / "results" / "r2_phase3_stage3b")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
