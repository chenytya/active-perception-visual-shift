"""R2 Phase 3, stage 3D: tables and figures from the stored episodes (CPU, no model is loaded).

    python scripts/r2_phase3_stage3d_analysis.py

Reads ``outputs/r2_phase3_stage3d/{dev,eval}``, the matrix decision and the frozen final manifest, and writes the
consolidated results to ``docs/results/r2_phase3_stage3d``. The per-episode quantities, the summaries, the
object-clustered bootstrap and the paired comparisons are the stage-3B/3C functions. The final-test episodes
are read only if the frozen manifest exists and they carry its fingerprint; nothing is invented for a stage
that has not been run.
"""

from __future__ import annotations

import argparse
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
LABEL = {"fixed_risk_cost": "Fixed Sequence + Risk-Cost STOP", "ppo_entropy": "PPO-BC-NoSTOP + Entropy STOP",
         "ppo_risk_cost": "PPO-BC-NoSTOP + Risk-Cost STOP", "ppo_online_rerank": "PPO + Online Reranking + Risk-Cost STOP",
         "ppo_matrix_rerank": "PPO + Matrix Reranking + Risk-Cost STOP"}
STOPS = ("risk_cost_stop", "confidence_threshold")
# Validated categorical slots of the stage-3C figures: one per selector family.
COLOR = {"fixed_sequence": "#1baf7a", "ppo_bc_nostop": "#eb6834"}
MARKER = {"fixed_risk_cost": "o", "ppo_entropy": "s", "ppo_risk_cost": "o", "ppo_online_rerank": "D", "ppo_matrix_rerank": "D"}
DEV_COMPARISONS = (("matrix_vs_online_reranking", "ppo_matrix_rerank", "ppo_online_rerank"),
                   ("matrix_reranking_vs_original_ppo", "ppo_matrix_rerank", "ppo_risk_cost"),
                   ("online_reranking_vs_original_ppo", "ppo_online_rerank", "ppo_risk_cost"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def enrich(A3, S3, B3, e: dict, stage: str) -> dict:
    o = A3.enrich(S3, B3, e, stage)
    config = e["selection_config"]
    stopped = e["termination_reason"] in STOPS
    o.update(rank_cost=config.get("rank_cost"), stop_rule=config.get("stop_rule"),
             external_stop=bool(stopped), wrong_stop=bool(stopped and not e["correct"]),
             matrix_ranked_decisions=sum(s.get("rank_costs") is not None for s in e["steps"]))
    return o


def subset(rows: list[dict], condition: str) -> list[dict]:
    return [o for o in rows if condition == POOLED or o["condition"] == condition]


def diagnostics_row(stage: str, role: str, method: str, condition: str, outcomes: list[dict]) -> dict:
    n = len(outcomes)
    reasons = Counter(o["termination_reason"] for o in outcomes)
    front_wrong = [o for o in outcomes if o["front_correct"] is False]
    decisions = sum(o["decisions"] for o in outcomes)
    return {"stage": stage, "role": role, "method": method, "label": LABEL[method], "condition": condition, "episodes": n,
            "task_successes": sum(o["task_success"] for o in outcomes), "final_accuracy": sum(o["belief_correct_at_end"] for o in outcomes) / n,
            "mean_views": float(np.mean([o["num_views"] for o in outcomes])),
            "stopped_by_rule": sum(o["external_stop"] for o in outcomes), "wrong_stops": sum(o["wrong_stop"] for o in outcomes),
            "budget_exhausted": reasons.get("budget_exhausted", 0), "budget_exhausted_errors": sum(o["budget_exhausted_error"] for o in outcomes),
            "motion_failures": sum(o["failed"] for o in outcomes), "unresolved_terminations": sum(o["unresolved_termination"] for o in outcomes),
            "front_wrong": len(front_wrong), "front_wrong_recovered": sum(o["task_success"] for o in front_wrong),
            "front_correct_then_lost": sum(o["front_correct"] is True and not o["belief_correct_at_end"] for o in outcomes),
            "decisions": decisions, "actions_changed_by_reranking": sum(o["actions_changed"] for o in outcomes),
            "episodes_with_changed_action": sum(o["actions_changed"] > 0 for o in outcomes),
            "matrix_ranked_decisions": sum(o["matrix_ranked_decisions"] for o in outcomes), "cost_fallbacks": sum(o["cost_fallbacks"] for o in outcomes),
            "episodes_with_infeasible_view": sum(bool(o["infeasible_views"]) for o in outcomes),
            "termination_reasons": json.dumps(dict(sorted(reasons.items())))}


def figures(out: Path, summary: list[dict], overhead: list[dict], roles: dict, conditions: list[str], titles: dict, reference: dict, objects: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, grid = "#1f1f1d", "#6b6a63", "#e4e2da"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "text.color": ink, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    rows = {(r["method"], r["condition"]): r for r in summary if r["stage"] == "final_evaluation"}
    panels = [*conditions, POOLED]
    offsets = {"F0": (7, 6), "F1": (7, -12), "F2": (-18, 6), "F3": (-18, -12)}
    note = f"Final-test objects ({objects}), one orientation each, one run. Bars: object-clustered 95% bootstrap intervals."

    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.5), sharey=True)
    for ax, condition in zip(axes, panels):
        for role, name in roles.items():
            r = rows[(name, condition)]
            color, hollow = COLOR[r["selector"]], r["stop_rule"] == "entropy"
            if r["task_success_ci_low"] is not None:
                ax.errorbar(r["mean_motion_time_s"], r["task_success"],
                            xerr=[[r["mean_motion_time_s"] - r["mean_motion_time_ci_low"]], [r["mean_motion_time_ci_high"] - r["mean_motion_time_s"]]],
                            yerr=[[r["task_success"] - r["task_success_ci_low"]], [r["task_success_ci_high"] - r["task_success"]]],
                            fmt="none", ecolor=color, elinewidth=0.8, alpha=0.45, zorder=3)
            ax.scatter(r["mean_motion_time_s"], r["task_success"], s=66, marker=MARKER[name], zorder=4, linewidths=1.6 if hollow else 1.0,
                       facecolors="white" if hollow else color, edgecolors=color if hollow else "white")
            ax.annotate(role, (r["mean_motion_time_s"], r["task_success"]), xytext=offsets[role], textcoords="offset points", fontsize=8.5, color=ink, zorder=5)
        if condition == "normal":
            ax.axhline(reference["normal_task_success_min"], color=muted, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
            ax.text(0.02, reference["normal_task_success_min"] + 0.004, "reference 0.95", transform=ax.get_yaxis_transform(), fontsize=7.5, color=muted)
        ax.set_title(titles.get(condition, "All three conditions"), fontsize=10, loc="left")
        ax.set_xlabel("Mean simulated motion time per scheduled episode (s)")
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Task success (correct class and no motion failure)")
    low = min(r["task_success_ci_low"] if r["task_success_ci_low"] is not None else r["task_success"] for r in rows.values())
    axes[0].set_ylim(max(0.0, low - 0.03), 1.012)
    handles = [Line2D([], [], marker="o", linestyle="none", color=COLOR["fixed_sequence"], label="Fixed Sequence", markersize=7),
               Line2D([], [], marker="o", linestyle="none", color=COLOR["ppo_bc_nostop"], label="PPO-BC-NoSTOP", markersize=7),
               Line2D([], [], marker="s", linestyle="none", markerfacecolor="white", markeredgecolor=muted, markeredgewidth=1.6, label="Entropy STOP", markersize=7),
               Line2D([], [], marker="o", linestyle="none", color=muted, label="Risk-Cost STOP", markersize=7),
               Line2D([], [], marker="D", linestyle="none", color=muted, label="Risk-Cost STOP + robot-time reranking", markersize=7)]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    key = "    ".join(f"{role} {LABEL[name]}" for role, name in roles.items())
    fig.text(0.5, 0.012, f"{key}\n{note}", ha="center", va="bottom", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.075, 1, 0.92))
    fig.savefig(out / "task_success_motion_cost.png", dpi=170, facecolor="white")
    plt.close(fig)

    wall = {r["method"]: r for r in overhead if r["stage"] == "final_evaluation"}
    measures = (("Simulated motion time per episode (s)", lambda n: rows[(n, POOLED)]["mean_motion_time_s"],
                 lambda n: (rows[(n, POOLED)]["mean_motion_time_ci_low"], rows[(n, POOLED)]["mean_motion_time_ci_high"]), "{:.2f}"),
                ("Views per episode", lambda n: rows[(n, POOLED)]["mean_views"], None, "{:.2f}"),
                ("Planner calls before the move, per episode", lambda n: wall[n]["mean_candidate_plans"], None, "{:.1f}"),
                ("Task wall-clock time per episode (s)", lambda n: wall[n]["mean_task_wall_s"], None, "{:.2f}"))
    fig, axes = plt.subplots(1, len(measures), figsize=(3.7 * len(measures), 0.62 * len(roles) + 1.9), sharey=True)
    positions = list(range(len(roles)))[::-1]
    for ax, (title, value, interval, fmt) in zip(axes, measures):
        top = 0.0
        for y, (role, name) in zip(positions, roles.items()):
            v = value(name)
            ax.barh(y, v, height=0.56, color=COLOR[rows[(name, POOLED)]["selector"]], zorder=3)
            high = v
            if interval is not None and interval(name)[0] is not None:
                lo, hi = interval(name)
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=ink, elinewidth=0.8, alpha=0.6, zorder=4)
                high = hi
            top = max(top, high)
            ax.text(high, y, "  " + fmt.format(v), va="center", ha="left", fontsize=8.5, color=ink)
        ax.set_xlim(0, top * 1.22 if top else 1)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(True, axis="x", color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([f"{role}  {LABEL[name].replace(' + Risk-Cost STOP', '').replace('PPO-BC-NoSTOP', 'PPO')}" + ("" if "Entropy" in LABEL[name] else " + Risk-Cost")
                             for role, name in roles.items()], fontsize=8.5)
    fig.text(0.5, 0.01, f"All three conditions. {note} Simulated seconds and wall-clock seconds are different clocks.", ha="center", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "motion_views_overhead.png", dpi=170, facecolor="white")
    plt.close(fig)


def run(args) -> int:
    S = load_script("r2_phase3_stage3d_final_evaluation")
    S3, B3 = load_script("r2_phase3_stage3c_cost_aware_selection"), load_script("r2_phase3_stage3b_adaptive_stop")
    A, A3 = load_script("r2_phase3_stage3b_analysis"), load_script("r2_phase3_stage3c_analysis")
    A3.LABEL.update(LABEL)
    cfg = S.load_config(args.config)
    conditions, reference = cfg["conditions"], cfg["reliability_reference"]
    boot = A.Bootstrap(int(cfg["bootstrap"]["samples"]), int(cfg["bootstrap"]["seed"]))
    out = args.results
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(S.MANIFEST_FILE.read_text(encoding="utf-8")) if S.MANIFEST_FILE.exists() else None
    folders = {"dev": ("development_check", cfg["development"]["split"]), "eval": ("final_evaluation", cfg["final"]["split"])}
    raw, provenance, counts = {}, {}, {}
    for folder, (stage, split) in folders.items():
        path = args.output / folder
        if not path.exists() or (folder == "eval" and manifest is None):
            continue
        episodes = S3.load_episodes(path)
        if any(e["split"] != split for e in episodes):
            raise SystemExit(f"{folder}: an episode is not from {split}")
        provenance[folder] = json.loads((path / "provenance.json").read_text(encoding="utf-8"))
        if folder == "eval" and provenance[folder]["details"]["frozen_record_sha256"] != S.text_sha(S.MANIFEST_FILE):
            raise SystemExit("The final episodes were not produced under the frozen manifest")
        raw[folder] = episodes
        manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.glob("run_manifest_*.json"))]
        counts[folder] = {"episodes": len(episodes), "run_errors": sum(len(m["errors"]) for m in manifests),
                          "invocations": [{k: m.get(k) for k in ("started", "finished", "conditions", "episodes_run", "episodes_reused", "git")} for m in manifests]}
    outcomes = [enrich(A3, S3, B3, e, folders[f][0]) for f, episodes in raw.items() for e in episodes]
    roles = dict(manifest["roles"]) if manifest else {}
    role_of = {v: k for k, v in roles.items()}
    stage_methods = {"development_check": list(cfg["development"]["methods"]), "final_evaluation": list(roles.values())}

    summary, pairs, diagnostics, overhead, reliability = [], [], [], [], []
    for stage, names in stage_methods.items():
        rows = [o for o in outcomes if o["stage"] == stage]
        by = {m: [o for o in rows if o["method"] == m] for m in names if any(o["method"] == m for o in rows)}
        final = stage == "final_evaluation"
        for m, mine in by.items():
            role = role_of.get(m, "") if final else ""
            for c in [*conditions, POOLED]:
                part = subset(mine, c)
                if part:
                    row = A3.summary_row(A, B3, boot, stage, m, c, part)
                    row.update(role=role, rank_cost=part[0]["rank_cost"], stop_rule=part[0]["stop_rule"],
                               final_accuracy=sum(o["belief_correct_at_end"] for o in part) / len(part),
                               wrong_stops=sum(o["wrong_stop"] for o in part))
                    summary.append(row)
                    diagnostics.append(diagnostics_row(stage, role, m, c, part))
            control = {"ppo_matrix_rerank": "ppo_risk_cost", "ppo_online_rerank": "ppo_risk_cost", "ppo_risk_cost": "ppo_entropy"}.get(m)
            overhead.append({"role": role, **A3.overhead_row(stage, m, mine, by.get(control))})
            by_condition = {c: B3.summarize(subset(mine, c)) for c in conditions if subset(mine, c)}
            if len(by_condition) == len(conditions):
                normal = by_condition["normal"]["task_success"]
                reliability.append({"stage": stage, "role": role, "method": m, "label": LABEL[m], "scenes_per_condition": by_condition["normal"]["scheduled"],
                                    **{f"{c}_task_success": by_condition[c]["task_success"] for c in conditions},
                                    "normal_at_least_0.95": bool(normal >= reference["normal_task_success_min"] - 1e-12),
                                    **{f"{c}_drop_below_normal": normal - by_condition[c]["task_success"] for c in conditions if c != "normal"},
                                    "reference_met": B3.meets_reference(by_condition, reference)})
        comparisons = [(k, roles[a], roles[b]) for k, (a, b) in manifest["comparisons"].items()] if final and manifest else list(DEV_COMPARISONS) if not final else []
        for kind, a, b in comparisons:
            if a in by and b in by:
                for c in [*conditions, POOLED]:
                    row = A3.paired(A, boot, kind, stage, a, b, c, subset(by[a], c), subset(by[b], c))
                    if row:
                        row.update(method_role=role_of.get(a, "") if final else "", reference_role=role_of.get(b, "") if final else "",
                                   relative_views_difference=row["mean_views"] / row["reference_mean_views"] - 1.0)
                        pairs.append(row)

    columns = ("stage", "split", "condition", "class_name", "instance_id", "start_index", "method", "selector", "move_weight", "rank_cost", "stop_rule",
               "views", "num_views", "task_success", "belief_correct_at_end", "front_correct", "status", "termination_reason", "motion_failure",
               "unresolved_termination", "wrong_stop", "budget_exhausted_error", "motion_time_s", "planned_motion_time_s", "final_entropy", "final_risk",
               "decisions", "actions_changed", "matrix_ranked_decisions", "cost_fallbacks", "candidate_plans", "candidate_plan_failures",
               "decisions_with_masked_view", "infeasible_views", "cost_estimation_wall_s", "execution_planning_wall_s", "inference_wall_s", "render_wall_s",
               "execution_wall_s", "task_wall_s", "physx_contacts", "min_world_clearance_m", "max_preview_plan_gap_s")
    A.write_csv(out / "episode_results.csv", [{k: o.get(k) for k in columns} for o in outcomes])
    for name, rows in (("method_condition_summary.csv", summary), ("paired_comparisons.csv", pairs), ("stop_and_reranking_diagnostics.csv", diagnostics),
                       ("overhead_and_safety.csv", overhead), ("reliability_reference.csv", reliability)):
        if rows:
            A.write_csv(out / name, rows)
    final_rows = [o for o in outcomes if o["stage"] == "final_evaluation"]
    expected = manifest["scenes"]["scheduled_episodes"] if manifest else None
    complete = bool(manifest and len(final_rows) == expected)
    if complete:
        stage2_cfg = load_script("r2_phase3_stage2_visual_shift").vs.load_stage2_config(
            ROOT / S3.load_config(ROOT / S3.load_config(ROOT / cfg["stage3c_config"])["stage3b_config"])["stage2_config"])
        figures(out, summary, overhead, roles, conditions, {c: stage2_cfg["conditions"][c]["title"] for c in conditions}, reference,
                len({o["instance_id"] for o in final_rows}))
    (out / "provenance.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_sha256": S.text_sha(args.config),
        "final_manifest_sha256": S.text_sha(S.MANIFEST_FILE) if manifest else None,
        "stages": {f: {"fingerprint": p["fingerprint"], "git": p.get("git"), "details": p["details"], **counts[f]} for f, p in provenance.items()},
        "final_evaluation": {"scheduled": expected, "episodes": len(final_rows), "complete": complete},
        "bootstrap": cfg["bootstrap"], "final_test_read": bool(final_rows)}, indent=1), encoding="utf-8")
    for stage in stage_methods:
        print(f"--- {stage}")
        for r in summary:
            if r["stage"] == stage and r["condition"] == POOLED:
                f = lambda v: "-" if v is None else f"{v:.2f}"   # noqa: E731
                print(f"  {r['role']:2s} {r['label']:42s} n={r['scheduled']:3d} success {r['task_successes']:3d} ({r['task_success']:.3f}) [{f(r['task_success_ci_low'])},{f(r['task_success_ci_high'])}]"
                      f"  time {r['mean_motion_time_s']:.2f}s [{f(r['mean_motion_time_ci_low'])},{f(r['mean_motion_time_ci_high'])}]  per success {f(r['cost_per_successful_task_s'])}s"
                      f"  views {r['mean_views']:.2f}  fail {r['motion_failures']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r2_phase3_stage3d_final_evaluation.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase3_stage3d")
    parser.add_argument("--results", type=Path, default=ROOT / "docs" / "results" / "r2_phase3_stage3d")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
