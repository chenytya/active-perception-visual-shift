"""R2 Phase 3 stage 3A: cost-benefit diagnosis of the stage-2 robot episodes (CPU, analysis only).

    C:\\Users\\PC\\miniconda3\\python.exe scripts\\r2_phase3_stage3a_diagnosis.py

Reads (never writes) the 720 stage-2 episode logs in ``outputs/r2_phase3_stage2/`` and the published tables in
``docs/results/r2_phase3_stage2/``; writes ``docs/results/r2_phase3_stage3a/``. No model is loaded, nothing is retrained,
no threshold is selected, and no new episode is run. Definitions (docs/r2_phase3_stage3a_cost_benefit_diagnosis.md):

  task success      correct final classification and the scheduled robot episode completed without a motion failure
  C_motion          sum of the simulated execution time of every attempted move of the episode (simulation seconds).
                    A move that was rejected before execution (infeasible view, planning failure) executed nothing: 0 s.
  recognition label first observation x last observed prediction: CC, CW, WC, WW; execution status is a separate axis
  R_completed       initially wrong, completed, finally correct / initially wrong, completed
  R_task            initially wrong, task success / initially wrong, scheduled
  uncertainty       percentile bootstrap over the 12 objects (starts of one object are not independent)

Everything here is retrospective: ground truth is used for evaluation only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "r2_phase3_stage2"
PUBLISHED = ROOT / "docs" / "results" / "r2_phase3_stage2"
OUTPUT = ROOT / "docs" / "results" / "r2_phase3_stage3a"
CONDITIONS = ("normal", "low_light", "partial_occlusion")
METHODS = ("front_only", "random", "fixed_sequence", "bc_full", "ppo_bc_nostop")
TITLES = {"front_only": "FRONT only", "random": "Random", "fixed_sequence": "Fixed Sequence", "bc_full": "Full BC", "ppo_bc_nostop": "PPO-BC-NoSTOP"}
CONDITION_TITLES = {"normal": "Normal", "low_light": "Low Light", "partial_occlusion": "Partial Occlusion"}
CLASSES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
VIEWS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
ENTROPY_THRESHOLD = 0.7000000000000001    # frozen v3 automatic confidence stop (>= 2 views); never changed here
MAX_VIEWS, MIN_VIEWS_CONFIDENCE = 4, 2
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 2000, 20261124


# --------------------------------------------------------------------------- pure helpers (tested)

def entropy(p) -> float:
    p = np.asarray(p, dtype=float)
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def margin(p) -> float:
    top = np.sort(np.asarray(p, dtype=float))[::-1]
    return float(top[0] - top[1])


def recognition_label(first_correct: bool, last_correct: bool) -> str:
    return ("C" if first_correct else "W") + ("C" if last_correct else "W")


def transition_class(correct_before: bool, correct_after: bool, delta_p_true: float) -> str:
    """Observed effect of one acquired view on the fused belief."""
    if not correct_before and correct_after:
        return "wrong_to_correct"
    if correct_before and not correct_after:
        return "correct_to_wrong"
    side = "correct" if correct_after else "wrong"
    return f"{side}_unchanged_p_true_{'up' if delta_p_true > 0 else 'not_up'}"


def rate(numerator: int, denominator: int):
    """None (undefined) when the denominator is zero."""
    return None if denominator == 0 else numerator / denominator


def recovery_rates(rows: list[dict]) -> dict:
    wrong = [r for r in rows if not r["first_correct"]]
    completed = [r for r in wrong if r["execution_status"] == "completed"]
    out = {"initial_wrong_scheduled": len(wrong), "initial_wrong_completed": len(completed),
           "initial_wrong_completed_final_correct": sum(r["last_observed_correct"] for r in completed),
           "initial_wrong_task_success": sum(r["task_success"] for r in wrong)}
    out["R_completed"] = rate(out["initial_wrong_completed_final_correct"], out["initial_wrong_completed"])
    out["R_task"] = rate(out["initial_wrong_task_success"], out["initial_wrong_scheduled"])
    return out


def cluster_bootstrap(rows: list[dict], statistic, *, key: str = "instance_id", samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED):
    """95 % percentile interval of ``statistic(rows)``, resampling whole clusters (objects). None if it is undefined in every sample."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    names = sorted(groups)
    if not names:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        chosen = rng.integers(0, len(names), len(names))
        value = statistic([r for i in chosen for r in groups[names[i]]])
        if value is not None:
            values.append(value)
    if not values:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def calibration(confidence, correct, bins: int = 10) -> dict:
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return {"n": int(len(confidence)), "accuracy": float(correct.mean()), "mean_confidence": float(confidence.mean()), "ece_10_bins": float(ece)}


def risk_coverage(signal, correct) -> dict:
    """Selective risk when the most confident predictions (largest ``signal``) are kept. AURC = mean risk over all coverages."""
    order = np.argsort(-np.asarray(signal, dtype=float), kind="stable")
    wrong = 1.0 - np.asarray(correct, dtype=float)[order]
    risks = np.cumsum(wrong) / np.arange(1, len(wrong) + 1)
    out = {"n": int(len(wrong)), "errors": int(wrong.sum()), "aurc": float(risks.mean())}
    for coverage in (0.5, 0.8, 0.9, 1.0):
        out[f"risk_at_coverage_{coverage:g}"] = float(risks[max(0, int(np.ceil(coverage * len(wrong))) - 1)])
    return out


def auroc(signal, positive):
    """Probability that a positive (here: a wrong prediction) has a larger signal than a negative; ties count half. None if one class is empty."""
    signal, positive = np.asarray(signal, dtype=float), np.asarray(positive, dtype=bool)
    pos, neg = signal[positive], signal[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def fuse(single: np.ndarray, rule: str) -> np.ndarray:
    """Fusion of single-view probability vectors (rows). ``mean`` is the frozen stage-2 rule; the others are fixed, untuned comparisons."""
    single = np.asarray(single, dtype=float)
    if rule == "mean":
        return single.mean(axis=0)
    if rule == "geometric_mean":           # normalized product of experts with equal weights
        log = np.log(np.clip(single, 1e-12, 1.0)).mean(axis=0)
        p = np.exp(log - log.max())
        return p / p.sum()
    if rule == "entropy_weighted_mean":    # weight = 1 - H / ln K, no parameter
        weights = np.array([max(1e-6, 1.0 - entropy(p) / np.log(single.shape[1])) for p in single])
        return (single * weights[:, None]).sum(axis=0) / weights.sum()
    if rule in ("r1_conf_lin_beta8", "r1_conf_log_beta4"):
        # R1 (origin/feature/r1-evidence-fusion, policy/r1_fusion.py ConfidenceFuser + _pool), re-implemented from its formula:
        # w_i = exp(-beta (H_i - min H)), normalized; linear or logarithmic opinion pool. beta is R1's value selected on
        # Normal policy_val (docs/results/r1/selection_frozen.json); it was not chosen or changed here.
        h = np.array([entropy(p) for p in single])
        beta = 8.0 if rule == "r1_conf_lin_beta8" else 4.0
        weights = np.exp(-beta * (h - h.min()))
        weights = weights / weights.sum()
        if rule == "r1_conf_lin_beta8":
            p = weights @ single
            return p / p.sum()
        log = weights @ np.log(np.clip(single, 1e-12, 1.0))
        p = np.exp(log - log.max())
        return p / p.sum()
    if rule == "most_confident_view":
        return single[int(np.argmax(single.max(axis=1)))]
    if rule == "last_view_only":
        return single[-1]
    raise ValueError(rule)


FUSION_RULES = ("mean", "geometric_mean", "r1_conf_lin_beta8", "r1_conf_log_beta4", "entropy_weighted_mean", "most_confident_view", "last_view_only")
# R3 (origin/feature/r3-stop-diagnostics, docs/results/r3_stopping/selection_frozen.json): values selected there on shifted policy_val.
# The gate was selected for and evaluated on PPO policies only; applying it to Full BC is a transfer check, not a result.
R3_FROZEN = {"gate_margin_ppo_bc": 0.25, "rule_entropy": 1.0, "rule_entropy_agreement": 1.2}


# --------------------------------------------------------------------------- loading and source audit

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in row.items()})


def load_sources() -> tuple[dict, dict, dict]:
    """Episode logs keyed (condition, instance, start, method), the published single-view probabilities, and the source audit."""
    checksums = json.loads((PUBLISHED / "episode_log_checksums.json").read_text(encoding="utf-8"))["episode_json_sha256"]
    episodes, mismatched = {}, []
    for condition in CONDITIONS:
        for path in sorted((SOURCE / condition / "episodes").glob("*/start_*/*/episode.json")):
            raw = path.read_bytes()
            e = json.loads(raw.decode("utf-8"))
            if checksums.get(e["episode_id"]) not in (hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()):
                mismatched.append(e["episode_id"])
            episodes[(condition, e["instance_id"], e["start_index"], e["method"])] = e
    single = {}
    for row in read_csv(PUBLISHED / "extended" / "observations.csv"):
        single[(row["condition"], row["instance_id"], int(row["start_index"]), row["method"], int(row["step"]))] = json.loads(row["single_probabilities"])
    fused_gap = 0.0
    for key, e in episodes.items():
        for k, s in enumerate(e["steps"]):
            mean = np.mean([single[(*key, i)] for i in range(k + 1)], axis=0)
            fused_gap = max(fused_gap, float(np.max(np.abs(mean - np.asarray(s["probabilities"])))))
    provenance = json.loads((PUBLISHED / "provenance.json").read_text(encoding="utf-8"))
    verification = json.loads((PUBLISHED / "verification.json").read_text(encoding="utf-8"))
    audit = {
        "episode_logs": len(episodes), "episode_logs_expected": len(checksums), "episode_logs_checksum_mismatch": mismatched,
        "single_view_probability_rows": len(single), "observations_in_logs": sum(len(e["steps"]) for e in episodes.values()),
        "max_abs_difference_logged_fused_vs_mean_of_published_single_view": fused_gap,
        "stage2_provenance_fingerprint": provenance["fingerprint"], "stage2_model_sha256": provenance["details"]["phase2"]["models_sha256"],
        "stage2_protocol": provenance["details"]["phase2"]["protocol"], "stage2_verification_passed": verification.get("passed"),
        "stage2_git_commits_in_logs": sorted({e["git_commit"] for e in episodes.values()}),
        "published_file_sha256": {name: sha256(PUBLISHED / "extended" / name) for name in ("episodes.csv", "observations.csv", "summary.csv", "requested_moves.csv")},
    }
    return episodes, single, audit


# --------------------------------------------------------------------------- per-episode and per-observation tables

def move_status(move: dict | None) -> str | None:
    if move is None:
        return None
    if move.get("success"):
        return "executed_ok"
    reasons = move.get("failure_reasons") or []
    if "infeasible_viewpoint" in reasons:
        return "unreachable_endpoint"          # no collision-free configuration for the view exists: nothing planned
    if "planning_failed" in reasons or "planned_path_in_collision" in reasons:
        return "planner_failure"               # the view is reachable, no path from the current state
    return "unsafe_or_failed_execution"        # executed, failed a check (contact, limit, pose, settling)


def episode_cost(e: dict) -> float:
    return float(sum(s["move"].get("sim_execution_time_s", 0.0) for s in e["steps"] if s["move"]))


def build_tables(episodes: dict, single: dict):
    outcome_rows, observation_rows, move_rows, stop_rows = [], [], [], []
    for key, e in sorted(episodes.items(), key=lambda kv: (CONDITIONS.index(kv[0][0]), kv[0][1], kv[0][2], METHODS.index(kv[0][3]))):
        condition, instance, start, method = key
        true, steps = e["class_index"], e["steps"]
        correct = [s["prediction"] == true for s in steps]
        p_true = [s["probabilities"][true] for s in steps]
        singles = [np.asarray(single[(*key, k)]) for k in range(len(steps))]
        failed = e["status"] == "failed"
        last_move = steps[-1]["move"]
        events = [transition_class(correct[k - 1], correct[k], p_true[k] - p_true[k - 1]) for k in range(1, len(steps))]
        first_correct_step = next((k for k, c in enumerate(correct) if c), None)
        executed = [s["move"] for s in steps if s["move"] and "sim_execution_time_s" in s["move"]]
        after = [m for k, m in enumerate(s["move"] for s in steps) if first_correct_step is not None and k >= first_correct_step
                 and m and "sim_execution_time_s" in m]
        task_success = bool(e["correct"]) and not failed
        base = {"condition": condition, "method": method, "class_name": e["class_name"], "instance_id": instance, "start_index": start}
        outcome_rows.append({
            **base, "execution_status": "failed" if failed else "completed",
            "failure_stage_step": len(steps) - 1 if failed else None,
            "failure_from_view": last_move.get("source") if failed and last_move else None,
            "failure_requested_view": last_move.get("target") if failed and last_move else None,
            "failure_kind": move_status(last_move) if failed else None,
            "num_observations": len(steps), "views": e["views"],
            "first_correct": correct[0], "last_observed_correct": correct[-1], "recognition_label": recognition_label(correct[0], correct[-1]),
            "final_result_available": not failed,     # after an aborted episode there is no final classification result
            "task_success": task_success, "termination_reason": e["termination_reason"],
            "wrong_to_correct_events": events.count("wrong_to_correct"), "correct_to_wrong_events": events.count("correct_to_wrong"),
            "first_correct_observation": None if first_correct_step is None else first_correct_step + 1,
            "first_p_true": p_true[0], "last_p_true": p_true[-1], "first_entropy": steps[0]["entropy"], "last_entropy": steps[-1]["entropy"],
            "moves_attempted": sum(1 for s in steps if s["move"]), "moves_executed": len(executed),
            "c_motion_sim_s": episode_cost(e), "planned_motion_time_s": float(sum(m["planned_duration_s"] for m in executed)),
            "joint_path_length_rad": float(sum(m["joint_path_length_rad"] for m in executed)),
            "planning_wall_s": float(sum(m.get("planning_wall_s", 0.0) for m in executed)),
            "inference_wall_s": float(sum(s["inference_wall_s"] for s in steps)), "render_wall_s": float(sum(s["render_wall_s"] for s in steps)),
            "moves_after_first_correct": len(after), "c_motion_after_first_correct_sim_s": float(sum(m["sim_execution_time_s"] for m in after)),
            "physx_contacts": int(sum(m.get("physx_robot_scene_contacts", 0) for m in executed)),
        })
        for k, s in enumerate(steps):
            move_in = steps[k - 1]["move"] if k else None
            p = np.asarray(s["probabilities"])
            single_pred = int(np.argmax(singles[k]))
            observation_rows.append({
                **base, "step": k, "view_id": s["view_id"], "view_history": e["views"][:k + 1],
                "fused_prediction": CLASSES[s["prediction"]], "fused_correct": correct[k], "fused_p_true": p_true[k], "fused_entropy": s["entropy"],
                "fused_margin": margin(p), "fused_confidence": float(p.max()),
                "single_prediction": CLASSES[single_pred], "single_correct": single_pred == true, "single_p_true": float(singles[k][true]),
                "single_entropy": entropy(singles[k]),
                "delta_p_true": None if k == 0 else p_true[k] - p_true[k - 1],
                "delta_entropy_reduction": None if k == 0 else steps[k - 1]["entropy"] - s["entropy"],
                "transition_class": None if k == 0 else events[k - 1],
                "acquisition_cost_sim_s": None if k == 0 else move_in["sim_execution_time_s"],
                "acquired_from_view": None if k == 0 else move_in["source"],
                "action_after": s["action"], "termination_reason": s["termination_reason"],
                "execution_status_of_episode": "failed" if failed else "completed",
            })
            if s["move"]:
                m = s["move"]
                status = move_status(m)
                nxt = k + 1 < len(steps)
                move_rows.append({
                    **base, "step": k, "source_view": m.get("source"), "target_view": m.get("target"), "feasibility_status": status,
                    "plan_method": m.get("plan_method"), "n_waypoints": m.get("n_waypoints"),
                    "planned_duration_s": m.get("planned_duration_s"), "sim_execution_time_s": m.get("sim_execution_time_s", 0.0 if status != "executed_ok" else None),
                    "executed": "sim_execution_time_s" in m,
                    "joint_path_length_rad": m.get("joint_path_length_rad"), "camera_path_length_m": m.get("camera_path_length_m"),
                    "planning_wall_s": m.get("planning_wall_s"), "physx_contacts": m.get("physx_robot_scene_contacts"),
                    "planned_min_world_clearance_m": m.get("planned_min_world_clearance_m"),
                    "executed_min_world_clearance_m": m.get("executed_min_world_clearance_m"),
                    "failure_reasons": m.get("failure_reasons"), "failure_message": (m.get("error") or "")[:300] or None,
                    "observed_delta_p_true": p_true[k + 1] - p_true[k] if nxt else None,
                    "observed_transition_class": events[k] if nxt else None,
                    "fused_correct_before": correct[k], "fused_correct_after": correct[k + 1] if nxt else None,
                })
            # one row per decision: what the method did after this observation, and what it was allowed to do
            terminal = k == len(steps) - 1
            if terminal and failed:
                decision = "move_failed"
            elif not terminal:
                decision = "move"
            else:
                decision = {"policy_stop": "scripted_stop" if method == "front_only" else "learned_stop", "confidence_threshold": "confidence_stop",
                            "budget_exhausted": "budget_end"}[e["termination_reason"]]
            agree = len({int(np.argmax(v)) for v in singles[:k + 1]}) == 1
            stop_rows.append({
                **base, "step": k, "num_views": k + 1, "decision": decision, "terminal": terminal,
                "learned_stop_permitted": method == "bc_full", "confidence_stop_permitted": k + 1 >= MIN_VIEWS_CONFIDENCE,
                "budget_reached": k + 1 >= MAX_VIEWS,
                "fused_correct": correct[k], "fused_confidence": float(p.max()), "fused_margin": margin(p), "fused_entropy": s["entropy"],
                "entropy_below_threshold": s["entropy"] < ENTROPY_THRESHOLD, "fused_p_true": p_true[k],
                "single_views_agree": agree, "views": e["views"][:k + 1],
                "wrong_stop": terminal and not failed and not correct[k],
                "stop_asymmetry_note": ("Full BC may stop after 1 view; PPO-BC-NoSTOP cannot" if method in ("bc_full", "ppo_bc_nostop") else ""),
            })
    return outcome_rows, observation_rows, move_rows, stop_rows


# --------------------------------------------------------------------------- aggregates

def cell_summary(rows: list[dict]) -> dict:
    n = len(rows)
    cost = np.array([r["c_motion_sim_s"] for r in rows])
    success = [r for r in rows if r["task_success"]]
    labels = Counter(r["recognition_label"] for r in rows)
    out = {"episodes": n, "completed": sum(r["execution_status"] == "completed" for r in rows), "failed": sum(r["execution_status"] == "failed" for r in rows),
           "task_success": len(success), "task_success_rate": len(success) / n,
           "task_success_rate_ci95": cluster_bootstrap(rows, lambda x: float(np.mean([r["task_success"] for r in x]))),
           "CC": labels["CC"], "CW": labels["CW"], "WC": labels["WC"], "WW": labels["WW"],
           "mean_observations": float(np.mean([r["num_observations"] for r in rows])),
           "mean_c_motion_sim_s": float(cost.mean()), "mean_c_motion_sim_s_ci95": cluster_bootstrap(rows, lambda x: float(np.mean([r["c_motion_sim_s"] for r in x]))),
           "median_c_motion_sim_s": float(np.median(cost)), "p90_c_motion_sim_s": float(np.percentile(cost, 90)), "max_c_motion_sim_s": float(cost.max()),
           "mean_c_motion_successful_episodes_sim_s": float(np.mean([r["c_motion_sim_s"] for r in success])) if success else None,
           "moves_attempted": sum(r["moves_attempted"] for r in rows), "moves_executed": sum(r["moves_executed"] for r in rows),
           "episodes_with_correct_to_wrong_event": sum(r["correct_to_wrong_events"] > 0 for r in rows),
           "episodes_with_wrong_to_correct_event": sum(r["wrong_to_correct_events"] > 0 for r in rows),
           "moves_after_first_correct": sum(r["moves_after_first_correct"] for r in rows),
           "mean_c_motion_after_first_correct_sim_s": float(np.mean([r["c_motion_after_first_correct_sim_s"] for r in rows])),
           **recovery_rates(rows)}
    out["R_completed_ci95"] = cluster_bootstrap(rows, lambda x: recovery_rates(x)["R_completed"])
    out["R_task_ci95"] = cluster_bootstrap(rows, lambda x: recovery_rates(x)["R_task"])
    return out


def reproduce(outcomes: list[dict], episodes: dict) -> list[dict]:
    """Recompute the published stage-2 cell values from the logs and compare with summary.csv."""
    published = {(r["condition"], r["method"]): r for r in read_csv(PUBLISHED / "extended" / "summary.csv")}
    rows = []
    for condition in CONDITIONS:
        for method in METHODS:
            mine = [r for r in outcomes if r["condition"] == condition and r["method"] == method]
            logs = [e for k, e in episodes.items() if k[0] == condition and k[3] == method]
            reasons = Counter(e["termination_reason"] for e in logs)
            recomputed = {"episodes": len(mine), "completed": sum(r["execution_status"] == "completed" for r in mine),
                          "failed": sum(r["execution_status"] == "failed" for r in mine), "task_success": sum(r["task_success"] for r in mine),
                          "mean_views": float(np.mean([r["num_observations"] for r in mine])),
                          "robot_sim_time_s": float(np.mean([r["c_motion_sim_s"] for r in mine])),
                          "learned_stop": reasons["policy_stop"], "confidence_stop": reasons["confidence_threshold"],
                          "budget_exhausted": reasons["budget_exhausted"], "motion_failure": reasons["motion_failure"],
                          "wrong_learned_stop": sum(e["termination_reason"] == "policy_stop" and not e["correct"] for e in logs),
                          "moves_requested": sum(r["moves_attempted"] for r in mine), "moves_planned": sum(r["moves_executed"] for r in mine),
                          "wrong_first_view": sum(not r["first_correct"] for r in mine)}
            p = published[(condition, method)]
            for name, value in recomputed.items():
                reference = float(p[name])
                rows.append({"condition": condition, "method": method, "quantity": name, "recomputed": value, "published": reference,
                             "match": abs(value - reference) < 1e-9})
    return rows


def paired_differences(outcomes: list[dict]) -> list[dict]:
    index = {(r["condition"], r["instance_id"], r["start_index"], r["method"]): r for r in outcomes}
    rows = []
    for condition in CONDITIONS:
        scenes = sorted({(k[1], k[2]) for k in index if k[0] == condition})
        for i, a in enumerate(METHODS):
            for b in METHODS[i + 1:]:
                pairs = [{"instance_id": s[0], "ds": int(index[(condition, *s, a)]["task_success"]) - int(index[(condition, *s, b)]["task_success"]),
                          "dc": index[(condition, *s, a)]["c_motion_sim_s"] - index[(condition, *s, b)]["c_motion_sim_s"]} for s in scenes]
                rows.append({"condition": condition, "method_a": a, "method_b": b, "pairs": len(pairs),
                             "task_success_rate_difference_a_minus_b": float(np.mean([p["ds"] for p in pairs])),
                             "task_success_rate_difference_ci95": cluster_bootstrap(pairs, lambda x: float(np.mean([p["ds"] for p in x]))),
                             "a_succeeds_b_fails": sum(p["ds"] > 0 for p in pairs), "b_succeeds_a_fails": sum(p["ds"] < 0 for p in pairs),
                             "c_motion_difference_a_minus_b_sim_s": float(np.mean([p["dc"] for p in pairs])),
                             "c_motion_difference_ci95": cluster_bootstrap(pairs, lambda x: float(np.mean([p["dc"] for p in x])))})
    return rows


def pareto(cells: list[dict]) -> None:
    """Mark the cells no other tested method of the same condition beats on both success and cost. Among five tested policies only."""
    for condition in CONDITIONS:
        group = [c for c in cells if c["condition"] == condition]
        for c in group:
            c["on_empirical_frontier_of_tested_methods"] = not any(
                o is not c and o["task_success_rate"] >= c["task_success_rate"] and o["mean_c_motion_sim_s"] <= c["mean_c_motion_sim_s"]
                and (o["task_success_rate"] > c["task_success_rate"] or o["mean_c_motion_sim_s"] < c["mean_c_motion_sim_s"]) for o in group)


def failure_taxonomy(outcomes: list[dict]) -> list[dict]:
    rows = []
    for r in outcomes:
        if r["task_success"]:
            continue
        if r["execution_status"] == "failed":
            category, evidence = f"motion:{r['failure_kind']}", "confirmed (logged failure reason)"
        elif r["method"] == "front_only":
            category, evidence = "recognition:single_view_error", "descriptive (one view by design)"
        elif r["termination_reason"] == "policy_stop":
            category, evidence = "stopping:wrong_learned_stop", "descriptive (stopped while the belief was wrong; a later view was not observed)"
        elif r["termination_reason"] == "confidence_threshold":
            category, evidence = "stopping:wrong_confidence_stop", "descriptive"
        else:
            category, evidence = "recognition_or_fusion:wrong_at_budget", "descriptive (four views used, belief still wrong)"
        rows.append({k: r[k] for k in ("condition", "method", "class_name", "instance_id", "start_index", "views", "recognition_label",
                                       "termination_reason", "failure_requested_view", "last_observed_correct")} | {"category": category, "evidence_level": evidence})
    return rows


def stop_summaries(stop_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    terminal = [r for r in stop_rows if r["terminal"] and r["decision"] != "move_failed"]
    summary = []
    for condition in CONDITIONS + ("all",):
        for method in METHODS:
            for decision in ("scripted_stop", "learned_stop", "confidence_stop", "budget_end"):
                for views in (1, 2, 3, 4):
                    rows = [r for r in terminal if (condition == "all" or r["condition"] == condition) and r["method"] == method
                            and r["decision"] == decision and r["num_views"] == views]
                    if rows:
                        summary.append({"condition": condition, "method": method, "stop_type": decision, "num_views": views, "stops": len(rows),
                                        "wrong": sum(r["wrong_stop"] for r in rows), "mean_entropy": float(np.mean([r["fused_entropy"] for r in rows])),
                                        "mean_margin": float(np.mean([r["fused_margin"] for r in rows])),
                                        "mean_confidence": float(np.mean([r["fused_confidence"] for r in rows])),
                                        "single_views_disagree": sum(not r["single_views_agree"] for r in rows)})
    signals = []
    for scope, rows in [("all completed final predictions, " + TITLES[m], [r for r in terminal if r["method"] == m]) for m in METHODS] + \
                       [("Full BC learned STOP", [r for r in terminal if r["method"] == "bc_full" and r["decision"] == "learned_stop"]),
                        ("Full BC learned STOP after 1 view", [r for r in terminal if r["method"] == "bc_full" and r["decision"] == "learned_stop" and r["num_views"] == 1]),
                        ("all completed final predictions, 4 multi-view methods", [r for r in terminal if r["method"] != "front_only"])]:
        correct = [r["fused_correct"] for r in rows]
        for name, values in (("confidence", [r["fused_confidence"] for r in rows]), ("margin", [r["fused_margin"] for r in rows]),
                             ("negative_entropy", [-r["fused_entropy"] for r in rows])):
            signals.append({"scope": scope, "signal": name, **risk_coverage(values, correct),
                            "auroc_wrong_has_lower_signal": auroc([-v for v in values], [not c for c in correct])})
    return summary, signals


def run(args) -> int:
    episodes, single, audit = load_sources()
    if audit["episode_logs"] != 720 or audit["episode_logs_checksum_mismatch"] or audit["observations_in_logs"] != audit["single_view_probability_rows"]:
        raise SystemExit(f"Source audit failed: {json.dumps({k: audit[k] for k in ('episode_logs', 'episode_logs_checksum_mismatch', 'observations_in_logs', 'single_view_probability_rows')})}")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    outcomes, observations, moves, stops = build_tables(episodes, single)

    reproduction = reproduce(outcomes, episodes)
    audit["reproduction_quantities"] = len(reproduction)
    audit["reproduction_mismatches"] = [r for r in reproduction if not r["match"]]
    audit["totals"] = {"scheduled": len(outcomes), "completed": sum(r["execution_status"] == "completed" for r in outcomes),
                       "failed": sum(r["execution_status"] == "failed" for r in outcomes), "task_success": sum(r["task_success"] for r in outcomes),
                       "observations": len(observations), "moves_attempted": len(moves), "moves_executed": sum(m["executed"] for m in moves),
                       "moves_executed_ok": sum(m["feasibility_status"] == "executed_ok" for m in moves),
                       "physx_contacts": sum(r["physx_contacts"] for r in outcomes)}
    write_csv(out / "reproduction_check.csv", reproduction)
    write_csv(out / "episode_outcomes.csv", outcomes)
    write_csv(out / "observation_value.csv", observations)
    write_csv(out / "motion_cost_analysis.csv", moves)
    write_csv(out / "stop_diagnostics.csv", stops)

    cells = []
    for condition in CONDITIONS:
        for method in METHODS:
            rows = [r for r in outcomes if r["condition"] == condition and r["method"] == method]
            cells.append({"condition": condition, "method": method, **cell_summary(rows)})
    pareto(cells)
    write_csv(out / "cost_success_by_method_condition.csv", cells)
    pooled = [{"condition": "all (pooled 3 conditions, equal weight per scheduled episode)", "method": m,
               **cell_summary([r for r in outcomes if r["method"] == m])} for m in METHODS]
    write_csv(out / "cost_success_pooled.csv", pooled)
    write_csv(out / "paired_method_differences.csv", paired_differences(outcomes))
    for name, keys in (("recovery_by_class.csv", ("condition", "method", "class_name")), ("recovery_by_object.csv", ("condition", "method", "instance_id"))):
        groups = defaultdict(list)
        for r in outcomes:
            groups[tuple(r[k] for k in keys)].append(r)
        write_csv(out / name, [{**dict(zip(keys, k)), "episodes": len(v), "task_success": sum(r["task_success"] for r in v),
                                **{label: sum(r["recognition_label"] == label for r in v) for label in ("CC", "CW", "WC", "WW")},
                                "failed": sum(r["execution_status"] == "failed" for r in v), **recovery_rates(v)} for k, v in sorted(groups.items())])
    taxonomy = failure_taxonomy(outcomes)
    write_csv(out / "failure_taxonomy.csv", taxonomy)
    counts = Counter((r["condition"], r["method"], r["category"]) for r in taxonomy)
    write_csv(out / "failure_taxonomy_counts.csv", [{"condition": c, "method": m, "category": k, "episodes": n} for (c, m, k), n in sorted(counts.items())])

    # observation value: per acquired view
    acquired = [o for o in observations if o["step"] > 0]
    value_rows = []
    for scope in ("by_method_condition", "by_method_condition_view", "by_condition_view", "by_method_condition_step"):
        keys = {"by_method_condition": ("method", "condition"), "by_method_condition_view": ("method", "condition", "view_id"),
                "by_condition_view": ("condition", "view_id"), "by_method_condition_step": ("method", "condition", "step")}[scope]
        groups = defaultdict(list)
        for o in acquired:
            groups[tuple(o[k] for k in keys)].append(o)
        for k, v in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            classes = Counter(o["transition_class"] for o in v)
            value_rows.append({"scope": scope, **{name: "" for name in ("method", "condition", "view_id", "step")}, **dict(zip(keys, k)),
                               "acquired_views": len(v), "mean_delta_p_true": float(np.mean([o["delta_p_true"] for o in v])),
                               "mean_entropy_reduction": float(np.mean([o["delta_entropy_reduction"] for o in v])),
                               "mean_acquisition_cost_sim_s": float(np.mean([o["acquisition_cost_sim_s"] for o in v])),
                               "wrong_to_correct": classes["wrong_to_correct"], "correct_to_wrong": classes["correct_to_wrong"],
                               "correct_unchanged_p_true_up": classes["correct_unchanged_p_true_up"],
                               "correct_unchanged_p_true_not_up": classes["correct_unchanged_p_true_not_up"],
                               "wrong_unchanged_p_true_up": classes["wrong_unchanged_p_true_up"],
                               "wrong_unchanged_p_true_not_up": classes["wrong_unchanged_p_true_not_up"],
                               "entropy_reduced_but_p_true_not_up": sum(o["delta_entropy_reduction"] > 0 and o["delta_p_true"] <= 0 for o in v),
                               "entropy_increased_but_p_true_up": sum(o["delta_entropy_reduction"] <= 0 and o["delta_p_true"] > 0 for o in v)})
    write_csv(out / "observation_value_summary.csv", value_rows)

    # stopping
    stop_summary, signals = stop_summaries(stops)
    write_csv(out / "stop_summary.csv", stop_summary)
    write_csv(out / "stop_risk_signals.csv", signals)
    extra = []
    for condition in CONDITIONS:
        for method in METHODS:
            eps = [r for r in outcomes if r["condition"] == condition and r["method"] == method]
            mv = [m for m in moves if m["condition"] == condition and m["method"] == method and m["executed"] and m["fused_correct_before"]
                  and m["observed_transition_class"] is not None]
            classes = Counter(m["observed_transition_class"] for m in mv)
            extra.append({"condition": condition, "method": method, "episodes": len(eps),
                          "executed_moves_from_a_correct_belief": len(mv), "sim_time_of_those_moves_s": float(sum(m["sim_execution_time_s"] for m in mv)),
                          "mean_sim_time_per_scheduled_episode_s": float(sum(m["sim_execution_time_s"] for m in mv) / len(eps)),
                          "kept_correct_p_true_up": classes["correct_unchanged_p_true_up"], "kept_correct_p_true_not_up": classes["correct_unchanged_p_true_not_up"],
                          "turned_wrong": classes["correct_to_wrong"],
                          "mean_delta_p_true": float(np.mean([m["observed_delta_p_true"] for m in mv])) if mv else None,
                          "share_of_all_executed_sim_time": rate_float(sum(m["sim_execution_time_s"] for m in mv),
                                                                       sum(m["sim_execution_time_s"] for m in moves if m["condition"] == condition
                                                                           and m["method"] == method and m["executed"]))})
    write_csv(out / "moves_from_correct_belief.csv", extra)

    # calibration on the robot images (single views and final fused beliefs), per condition
    calibration_rows = []
    for condition in CONDITIONS + ("all",):
        obs = [o for o in observations if condition == "all" or o["condition"] == condition]
        keyed = {(o["condition"], o["instance_id"], o["start_index"], o["method"], o["step"]): o for o in obs}
        probs = np.array([single[k] for k in keyed])
        truth = np.array([CLASSES.index(o["class_name"]) for o in keyed.values()])
        conf, correct = probs.max(axis=1), probs.argmax(axis=1) == truth
        calibration_rows.append({"condition": condition, "belief": "single view (all acquired images; scenes repeat across methods)", **calibration(conf, correct),
                                 "nll": float(-np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-12, 1)).mean()),
                                 "brier": float(((probs - np.eye(6)[truth]) ** 2).sum(axis=1).mean())})
        final = [r for r in stops if r["terminal"] and r["decision"] != "move_failed" and r["method"] != "front_only" and (condition == "all" or r["condition"] == condition)]
        calibration_rows.append({"condition": condition, "belief": "final fused belief, completed episodes of the 4 multi-view methods",
                                 **calibration([r["fused_confidence"] for r in final], [r["fused_correct"] for r in final]),
                                 "nll": float(-np.log(np.clip([r["fused_p_true"] for r in final], 1e-12, 1)).mean()), "brier": None})
    write_csv(out / "calibration_on_robot_images.csv", calibration_rows)

    # motion: transitions, feasibility
    transition_rows = []
    groups = defaultdict(list)
    for m in moves:
        groups[(m["source_view"], m["target_view"])].append(m)
    for (source, target), v in sorted(groups.items()):
        done = [m for m in v if m["executed"]]
        status = Counter(m["feasibility_status"] for m in v)
        transition_rows.append({"source_view": source, "target_view": target, "attempted": len(v), "executed_ok": status["executed_ok"],
                                "unreachable_endpoint": status["unreachable_endpoint"], "planner_failure": status["planner_failure"],
                                "unsafe_or_failed_execution": status["unsafe_or_failed_execution"],
                                "mean_sim_time_s": float(np.mean([m["sim_execution_time_s"] for m in done])) if done else None,
                                "min_sim_time_s": float(np.min([m["sim_execution_time_s"] for m in done])) if done else None,
                                "max_sim_time_s": float(np.max([m["sim_execution_time_s"] for m in done])) if done else None,
                                "mean_joint_path_rad": float(np.mean([m["joint_path_length_rad"] for m in done])) if done else None,
                                "rrt_connect_plans": sum(m["plan_method"] == "rrt_connect" for m in done),
                                "mean_observed_delta_p_true": float(np.mean([m["observed_delta_p_true"] for m in done if m["observed_delta_p_true"] is not None])) if done else None})
    write_csv(out / "transition_cost_matrix.csv", transition_rows)
    failed_moves = [m for m in moves if m["feasibility_status"] != "executed_ok"]
    write_csv(out / "failed_moves.csv", failed_moves)

    # fusion on the fixed, observed view sequences
    fusion_rows, fusion_summary = [], []
    for key, e in sorted(episodes.items(), key=lambda kv: (CONDITIONS.index(kv[0][0]), kv[0][1], kv[0][2], METHODS.index(kv[0][3]))):
        true = e["class_index"]
        singles = np.array([single[(*key, k)] for k in range(len(e["steps"]))])
        preds = singles.argmax(axis=1)
        row = {"condition": key[0], "method": key[3], "class_name": e["class_name"], "instance_id": key[1], "start_index": key[2],
               "views": e["views"], "num_observations": len(singles), "execution_status": e["status"],
               "single_view_predictions": [CLASSES[p] for p in preds], "single_views_conflict": len(set(preds.tolist())) > 1,
               "single_view_correct_count": int((preds == true).sum()), "first_single_correct": bool(preds[0] == true),
               "per_view_probabilities_available": True, "per_view_features_available": False,
               "source": f"outputs/r2_phase3_stage2/{key[0]}/episodes/{key[1]}/start_{key[2]:02d}/{key[3]}/episode.json + extended/observations.csv"}
        for rule in FUSION_RULES:
            p = fuse(singles, rule)
            row[f"{rule}_correct"] = bool(int(np.argmax(p)) == true)
            row[f"{rule}_p_true"] = float(p[true])
            row[f"{rule}_recovers_wrong_first_view"] = bool(preds[0] != true and int(np.argmax(p)) == true)
        fusion_rows.append(row)
    write_csv(out / "fusion_and_recovery.csv", fusion_rows)
    for condition in CONDITIONS + ("all",):
        for scope in ("all multi-observation sequences", "sequences with conflicting single-view predictions"):
            rows = [r for r in fusion_rows if (condition == "all" or r["condition"] == condition) and r["num_observations"] >= 2
                    and (scope.startswith("all") or r["single_views_conflict"])]
            if not rows:
                continue
            for rule in FUSION_RULES:
                fusion_summary.append({
                    "condition": condition, "scope": scope, "fusion": rule, "sequences": len(rows),
                    "accuracy": float(np.mean([r[f"{rule}_correct"] for r in rows])),
                    "accuracy_ci95": cluster_bootstrap(rows, lambda x, rule=rule: float(np.mean([r[f"{rule}_correct"] for r in x]))),
                    "correct": sum(r[f"{rule}_correct"] for r in rows),
                    "nll": float(-np.log(np.clip([r[f"{rule}_p_true"] for r in rows], 1e-12, 1)).mean()),
                    "wrong_first_view": sum(not r["first_single_correct"] for r in rows),
                    "recovered_wrong_first_view": sum(r[f"{rule}_recovers_wrong_first_view"] for r in rows),
                    "differs_from_mean_fusion": sum(r[f"{rule}_correct"] != r["mean_correct"] for r in rows),
                    "correct_where_mean_wrong": sum(r[f"{rule}_correct"] and not r["mean_correct"] for r in rows),
                    "wrong_where_mean_correct": sum(not r[f"{rule}_correct"] and r["mean_correct"] for r in rows)})
    write_csv(out / "fusion_summary.csv", fusion_summary)

    # counterfactual coverage: which single-view images exist for the same scene (any method), and which FRONT -> v costs
    coverage_rows, second_rows = [], []
    scenes = defaultdict(dict)
    front_cost = defaultdict(dict)
    for key, e in episodes.items():
        scene = (key[0], key[1], key[2])
        for k, s in enumerate(e["steps"]):
            scenes[scene].setdefault(s["view_id"], []).append(np.asarray(single[(*key, k)]))
            if s["move"] and s["move"].get("source") == "FRONT" and "sim_execution_time_s" in s["move"] and k == 0:
                front_cost[scene].setdefault(s["move"]["target"], []).append(s["move"]["sim_execution_time_s"])
    for scene, views in sorted(scenes.items()):
        e0 = episodes[(*scene, "front_only")]
        true = e0["class_index"]
        fronts = np.array(views["FRONT"])
        row = {"condition": scene[0], "class_name": e0["class_name"], "instance_id": scene[1], "start_index": scene[2],
               "views_with_an_image_from_any_method": sorted(views, key=VIEWS.index), "n_views_with_image": len(views),
               "views_never_observed": [v for v in VIEWS if v not in views],
               "second_views_with_measured_front_cost": sorted(front_cost[scene], key=VIEWS.index),
               "front_p_true_min_over_5_renders": float(fronts[:, true].min()), "front_p_true_max_over_5_renders": float(fronts[:, true].max()),
               "front_prediction_differs_between_renders": len({int(p.argmax()) for p in fronts}) > 1}
        coverage_rows.append(row)
        front = fronts.mean(axis=0)
        for view in VIEWS[1:]:
            if view not in views:
                continue
            candidate = np.mean(views[view], axis=0)
            fused = (front + candidate) / 2.0
            second_rows.append({"condition": scene[0], "class_name": e0["class_name"], "instance_id": scene[1], "start_index": scene[2], "candidate_second_view": view,
                                "images_of_candidate": len(views[view]), "front_p_true": float(front[true]), "front_correct": bool(front.argmax() == true),
                                "fused_p_true": float(fused[true]), "fused_correct": bool(fused.argmax() == true), "fused_entropy": entropy(fused),
                                "delta_log_p_true": float(np.log(max(fused[true], 1e-12)) - np.log(max(front[true], 1e-12))),
                                "front_to_view_cost_sim_s": float(np.mean(front_cost[scene][view])) if view in front_cost[scene] else None,
                                "cost_available": view in front_cost[scene],
                                "evidence_type": "privileged retrospective counterfactual (ground truth + images acquired by other episodes of the same scene)"})
    write_csv(out / "counterfactual_scene_coverage.csv", coverage_rows)
    write_csv(out / "counterfactual_second_view.csv", second_rows)
    write_csv(out / "counterfactual_second_view_summary.csv", second_view_summary(second_rows, coverage_rows))
    # learned STOPs of Full BC against the frozen automatic rule's own signal (no new threshold): was the belief confident when it stopped?
    learned = [r for r in stops if r["decision"] == "learned_stop"]
    gate_rows = []
    for condition in CONDITIONS + ("all",):
        for views in (1, 2, 3, "any"):
            rows = [r for r in learned if (condition == "all" or r["condition"] == condition) and (views == "any" or r["num_views"] == views)]
            if not rows:
                continue
            low = [r for r in rows if r["entropy_below_threshold"]]
            high = [r for r in rows if not r["entropy_below_threshold"]]
            gate_rows.append({"condition": condition, "num_views": views, "learned_stops": len(rows), "wrong": sum(r["wrong_stop"] for r in rows),
                              "entropy_below_0.70": len(low), "wrong_with_entropy_below_0.70": sum(r["wrong_stop"] for r in low),
                              "entropy_at_or_above_0.70": len(high), "wrong_with_entropy_at_or_above_0.70": sum(r["wrong_stop"] for r in high),
                              "correct_with_entropy_at_or_above_0.70": sum(not r["wrong_stop"] for r in high)})
    write_csv(out / "learned_stop_vs_frozen_entropy_threshold.csv", gate_rows)
    # R3's frozen signals on the robot's learned STOPs: which stops would a gate have refused, and were those stops wrong?
    # Retrospective only: a refused STOP leads to a view that was not observed, so the outcome after refusal is unknown.
    r3_rows = []
    tests = {"R3 margin gate, margin >= 0.25 (selected for ppo_bc)": lambda r: r["fused_margin"] >= R3_FROZEN["gate_margin_ppo_bc"],
             "R3 entropy rule, entropy <= 1.0": lambda r: r["fused_entropy"] <= R3_FROZEN["rule_entropy"],
             "R3 entropy_agreement rule, entropy <= 1.2 and all views agree": lambda r: r["fused_entropy"] <= R3_FROZEN["rule_entropy_agreement"] and r["single_views_agree"],
             "frozen v3 automatic stop signal, entropy <= 0.70": lambda r: r["fused_entropy"] <= ENTROPY_THRESHOLD}
    for condition in CONDITIONS + ("all",):
        rows = [r for r in learned if condition == "all" or r["condition"] == condition]
        for name, accept in tests.items():
            ok = [r for r in rows if accept(r)]
            no = [r for r in rows if not accept(r)]
            r3_rows.append({"condition": condition, "signal": name, "learned_stops": len(rows), "wrong_learned_stops": sum(r["wrong_stop"] for r in rows),
                            "stops_the_signal_accepts": len(ok), "wrong_among_accepted": sum(r["wrong_stop"] for r in ok),
                            "stops_the_signal_refuses": len(no), "wrong_among_refused": sum(r["wrong_stop"] for r in no),
                            "correct_among_refused": sum(not r["wrong_stop"] for r in no),
                            "refused_after_1_view": sum(r["num_views"] == 1 for r in no),
                            "outcome_after_refusal": "not observed (would need a new closed-loop run)"})
    write_csv(out / "r3_signals_on_full_bc_learned_stops.csv", r3_rows)

    figure(cells, out / "task_success_cost.png")
    (out / "source_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"totals": audit["totals"], "reproduction_mismatches": len(audit["reproduction_mismatches"]),
                      "fused_vs_mean_gap": audit["max_abs_difference_logged_fused_vs_mean_of_published_single_view"]}, indent=1))
    return 0 if not audit["reproduction_mismatches"] else 1


def second_view_summary(second_rows: list[dict], coverage_rows: list[dict]) -> list[dict]:
    """Privileged, retrospective: what the images acquired by other episodes of the same scene say about the second view."""
    by_scene = defaultdict(list)
    for r in second_rows:
        by_scene[(r["condition"], r["instance_id"], r["start_index"])].append(r)
    rows = []
    for condition in CONDITIONS:
        scenes = [v for k, v in by_scene.items() if k[0] == condition]
        coverage = [c for c in coverage_rows if c["condition"] == condition]
        wrong = [v for v in scenes if not v[0]["front_correct"]]
        fixable = [v for v in wrong if any(x["fused_correct"] for x in v)]
        costs = [min(x["front_to_view_cost_sim_s"] for x in v if x["fused_correct"] and x["cost_available"]) for v in fixable
                 if any(x["fused_correct"] and x["cost_available"] for x in v)]
        rows.append({"condition": condition, "scenes": len(coverage), "scenes_with_all_6_views_imaged": sum(c["n_views_with_image"] == 6 for c in coverage),
                     "mean_candidate_second_views_with_image": float(np.mean([len(v) for v in scenes])),
                     "candidate_second_views": sum(len(v) for v in scenes),
                     "candidate_second_views_with_measured_front_cost": sum(x["cost_available"] for v in scenes for x in v),
                     "scenes_front_prediction_differs_between_renders": sum(c["front_prediction_differs_between_renders"] for c in coverage),
                     "scenes_front_wrong_mean_of_renders": len(wrong), "of_those_some_imaged_second_view_gives_correct_fused": len(fixable),
                     "median_cheapest_correcting_front_move_sim_s": float(np.median(costs)) if costs else None,
                     "correcting_second_views_by_view": {v: f"{sum(x['fused_correct'] for s in wrong for x in s if x['candidate_second_view'] == v)}/"
                                                            f"{sum(1 for s in wrong for x in s if x['candidate_second_view'] == v)}" for v in VIEWS[1:]},
                     "evidence_type": "privileged retrospective counterfactual; not a deployable score and not achievable performance"})
    return rows


def rate_float(a: float, b: float):
    return None if b == 0 else float(a / b)


def figure(cells: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"front_only": "#7f7f7f", "random": "#9467bd", "fixed_sequence": "#2ca02c", "bc_full": "#1f77b4", "ppo_bc_nostop": "#ff7f0e"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        for c in (c for c in cells if c["condition"] == condition):
            x, y = c["mean_c_motion_sim_s"], c["task_success_rate"]
            xl, xh = c["mean_c_motion_sim_s_ci95"]
            yl, yh = c["task_success_rate_ci95"]
            ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt="o", ms=9, color=colors[c["method"]], capsize=3, lw=1.3,
                        mec="black" if c["on_empirical_frontier_of_tested_methods"] else colors[c["method"]], mew=1.8,
                        label=TITLES[c["method"]])
            dy = {"front_only": -14, "random": 9, "fixed_sequence": -14, "bc_full": 9, "ppo_bc_nostop": -14}[c["method"]]
            ax.annotate(f"{c['task_success']}/48", (x, y), textcoords="offset points", xytext=(7, dy), fontsize=9, color=colors[c["method"]])
        ax.set_title(f"{CONDITION_TITLES[condition]} (T2-Table)", fontsize=12)
        ax.set_xlabel("mean simulated robot motion time per scheduled episode (s)")
        ax.grid(alpha=0.3)
        ax.set_xlim(-0.4, 8.7)
    axes[0].set_ylabel("task success rate (correct and no motion failure, of 48)")
    axes[0].set_ylim(0.5, 1.03)
    axes[0].legend(loc="lower right", fontsize=9, title="black edge: not dominated\namong these 5 methods", title_fontsize=8)
    fig.suptitle("Observed task success vs robot motion cost, stage-2 episodes (12 dev_test objects x 4 starts). Bars: 95 % bootstrap over objects.\n"
                 "Five tested policies only: the lower-cost frontier here is empirical, not the optimal policy.", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
