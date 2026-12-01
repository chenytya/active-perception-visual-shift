"""R2 Phase 3 tabletop study: secondary analysis of the published result tables.

Reads the CSV files written by ``r2_phase3_tabletop_feasibility.py report`` and derives the numbers
quoted in ``docs/r2_phase3_tabletop_results.md``: per-environment safety and cost statistics, the
matched comparison with T0 split by what changed (planner method), per-view clearance, visibility
ranges, and a regression check of T0 against the Phase 2 move logs. It runs no simulation and does
not touch the raw logs::

    python scripts/r2_phase3_tabletop_analysis.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.camera_views import VIEW_IDS  # noqa: E402

DEFAULT_RESULTS = ROOT / "docs" / "results" / "r2_phase3_tabletop"
DEFAULT_PHASE2 = ROOT / "outputs" / "r2_phase2_baselines"
ENVIRONMENTS = ("T0", "T1_A", "T1_B", "T2")


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value):
    return float(value) if value not in ("", None) else None


def stats(values) -> dict:
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--phase2-output", type=Path, default=DEFAULT_PHASE2, help="Phase 2 move logs (read only)")
    args = parser.parse_args()
    transitions = read(args.results / "transition_summary.csv")
    views = read(args.results / "view_reachability.csv")
    objects = read(args.results / "objects.csv")
    captures = read(args.results / "captures.csv")
    key = lambda t: (t["instance_id"], t["source"], t["target"])   # noqa: E731
    reference = {key(t): t for t in transitions if t["env_id"] == "T0"}
    out: dict = {"environments": {}, "source": "published CSV tables; no simulation was run by this script"}

    for env_id in ENVIRONMENTS:
        rows = [t for t in transitions if t["env_id"] == env_id]
        planned = [t for t in rows if t["plan_valid"] == "True"]
        executed = [t for t in rows if t["execution_started"] == "True"]
        ok = [t for t in executed if t["success"] == "True"]
        env_views = [v for v in views if v["env_id"] == env_id]
        feasible = [v for v in env_views if v["feasible"] == "True"]
        env_objects = [o for o in objects if o["env_id"] == env_id]
        env_captures = [c for c in captures if c["env_id"] == env_id]
        groups = defaultdict(list)
        for t in planned:
            base = reference.get(key(t))
            if base is None or base["plan_valid"] != "True":
                continue
            label = f"{base['plan_method']} -> {t['plan_method']}"
            groups[label].append((float(t["joint_path_length_rad"]) - float(base["joint_path_length_rad"]),
                                  float(t["executed_duration_s"]) - float(base["executed_duration_s"]),
                                  float(t["planned_min_world_clearance_m"]) - float(base["planned_min_world_clearance_m"])))
        matched = {}
        for label, values in sorted(groups.items()):
            array = np.asarray(values)
            matched[label] = {"transitions": len(values), "identical_joint_path": int(np.sum(np.abs(array[:, 0]) < 1e-9)),
                              "joint_path_delta_rad_mean": float(array[:, 0].mean()), "joint_path_delta_rad_min": float(array[:, 0].min()),
                              "joint_path_delta_rad_max": float(array[:, 0].max()),
                              "executed_time_delta_s_mean": float(array[:, 1].mean()), "executed_time_delta_s_min": float(array[:, 1].min()),
                              "executed_time_delta_s_max": float(array[:, 1].max()),
                              "planned_world_clearance_delta_m_mean": float(array[:, 2].mean())}
        same_objects = {t["instance_id"] for t in ok}
        common = [t for t in ok if key(t) in reference]
        out["environments"][env_id] = {
            "transitions": len(rows), "planned": len(planned), "executed": len(executed), "executed_ok": len(ok),
            "logs_verified": sum(t["executed_log_verified"] == "True" for t in executed),
            "plan_methods": {m: sum(t["plan_method"] == m for t in planned) for m in ("direct", "rrt_connect")},
            "rrt_iterations": stats([number(t["rrt_iterations"]) for t in planned if t["plan_method"] == "rrt_connect"]),
            "planning_wall_s": stats([number(t["planning_wall_s"]) for t in planned]),
            "execution_wall_s": stats([number(t["execution_wall_s"]) for t in ok]),
            "joint_path_length_rad": stats([number(t["joint_path_length_rad"]) for t in ok]),
            "camera_path_length_m": stats([number(t["camera_path_length_m"]) for t in ok]),
            "end_effector_path_length_m": stats([number(t["end_effector_path_length_m"]) for t in ok]),
            "planned_duration_s": stats([number(t["planned_duration_s"]) for t in ok]),
            "executed_duration_s": stats([number(t["executed_duration_s"]) for t in ok]),
            "planned_min_world_clearance_m": stats([number(t["planned_min_world_clearance_m"]) for t in planned]),
            "executed_min_world_clearance_m": stats([number(t["executed_min_world_clearance_m"]) for t in executed]),
            "planned_min_self_clearance_m": stats([number(t["planned_min_self_clearance_m"]) for t in planned]),
            "executed_min_self_clearance_m": stats([number(t["executed_min_self_clearance_m"]) for t in executed]),
            "executed_minus_planned_world_clearance_m": stats([number(t["executed_min_world_clearance_m"]) - number(t["planned_min_world_clearance_m"])
                                                               for t in executed]),
            "transitions_with_executed_samples_below_planning_margin": sum(int(float(t["executed_samples_below_world_margin"])) > 0 for t in executed),
            "executed_closest_obstacle": {name: sum(t["executed_min_world_clearance_obstacle"] == name for t in executed)
                                          for name in sorted({t["executed_min_world_clearance_obstacle"] for t in executed})},
            "physx_contacts": int(sum(float(t["physx_contacts"]) for t in executed)),
            "max_tracking_error_rad": stats([number(t["max_tracking_error_rad"]) for t in executed]),
            "final_joint_error_rad": stats([number(t["final_joint_error_rad"]) for t in executed]),
            "final_camera_position_error_m": stats([number(t["final_camera_position_error_m"]) for t in executed]),
            "final_camera_orientation_error_deg": stats([number(t["final_camera_orientation_error_deg"]) for t in executed]),
            "usd_camera_position_error_m": stats([number(t["usd_camera_position_error_m"]) for t in executed]),
            "max_fk_hand_deviation_m": stats([number(t["max_fk_hand_deviation_m"]) for t in executed]),
            "executed_samples": int(sum(float(t["executed_samples"]) for t in executed)),
            "capture_position_error_m": stats([number(c["camera_position_error_m"]) for c in env_captures]),
            "capture_orientation_error_deg": stats([number(c["camera_orientation_error_deg"]) for c in env_captures]),
            "captures": len(env_captures),
            "view_min_world_clearance_m": {v: stats([number(r["min_world_clearance_m"]) for r in feasible if r["view_id"] == v]) for v in VIEW_IDS},
            "view_closest_obstacle": {v: sorted({r["closest_obstacle"] for r in feasible if r["view_id"] == v}) for v in VIEW_IDS},
            "view_ik_sources": {s: sum(r["ik_source"] == s for r in feasible) for s in sorted({r["ik_source"] for r in env_views if r.get("ik_source")})},
            "view_change_from_T0_rad_max": max((number(r["change_from_T0_rad"]) or 0.0 for r in feasible), default=None),
            "view_joint_limit_margin_rad_min": min((number(r["joint_limit_margin_rad"]) for r in feasible), default=None),
            "infeasible_views": [{"class_name": r["class_name"], "instance_id": r["instance_id"], "view_id": r["view_id"],
                                  "failure_type": r["failure_type"], "failure_reason": r["failure_reason"],
                                  "min_world_clearance_m": number(r["min_world_clearance_m"]), "closest_obstacle": r["closest_obstacle"],
                                  "kinematic_solutions": r["kinematic_solutions"]} for r in env_views if r["feasible"] != "True"],
            "visibility": {
                "passed": sum(r["visibility_status"] == "passed" for r in env_views), "checked": sum(r["visibility_status"] in ("passed", "failed") for r in env_views),
                "unobstructed_fraction": stats([number(r["unobstructed_fraction"]) for r in feasible]),
                "image_visible_fraction": stats([number(r["image_visible_fraction"]) for r in feasible]),
                "object_alone_visible_fraction": stats([number(r["object_alone_visible_fraction"]) for r in feasible]),
                "silhouette_fraction_in_image": stats([number(r["silhouette_fraction_in_image"]) for r in feasible]),
                "geometric_fraction_points_in_fov": stats([number(r["geometric_fraction_points_in_fov"]) for r in feasible]),
                "geometric_fraction_behind_table": stats([number(r["geometric_fraction_behind_table"]) for r in feasible]),
                "geometric_fraction_behind_robot_spheres": stats([number(r["geometric_fraction_behind_robot_spheres"]) for r in feasible]),
                "bbox_fully_in_fov": sum(r["geometric_bbox_fully_in_fov"] == "True" for r in feasible),
            },
            "support": {"supported": sum(o["supported"] == "True" for o in env_objects),
                        "support_margin_m": stats([number(o["support_margin_m"]) for o in env_objects]),
                        "footprint_margin_m": stats([number(o["footprint_margin_m"]) for o in env_objects]),
                        "support_margin_all_yaws_m": stats([number(o["support_margin_all_yaws_m"]) for o in env_objects]),
                        "objects_with_negative_all_yaw_margin": sum(number(o["support_margin_all_yaws_m"]) < 0 for o in env_objects),
                        "geometry_consistent": sum(o["geometry_consistent"] == "True" for o in env_objects)},
            "matched_with_T0_by_planner_method": matched,
            # Like-for-like cost: only transitions that also succeeded on T0, so a missing view does not shift the mean.
            "like_for_like_with_T0": {
                "transitions": len(common),
                "joint_path_length_rad_mean": float(np.mean([float(t["joint_path_length_rad"]) for t in common])) if common else None,
                "joint_path_length_rad_mean_T0": float(np.mean([float(reference[key(t)]["joint_path_length_rad"]) for t in common])) if common else None,
                "executed_duration_s_mean": float(np.mean([float(t["executed_duration_s"]) for t in common])) if common else None,
                "executed_duration_s_mean_T0": float(np.mean([float(reference[key(t)]["executed_duration_s"]) for t in common])) if common else None,
            },
            "objects_with_successful_transitions": len(same_objects),
        }

    # ---- T0 against the Phase 2 runs: same object, same directed move -> the same planned motion?
    phase2 = {"status": "phase 2 move logs not found", "folder": str(args.phase2_output)}
    move_files = sorted((args.phase2_output / "objects").glob("*_moves_*.json")) if (args.phase2_output / "objects").exists() else []
    if move_files:
        compared, path_delta, time_delta, methods_equal = 0, [], [], 0
        for path in move_files:
            instance = path.name.split("_moves_")[0]
            for move in json.loads(path.read_text(encoding="utf-8")):
                base = reference.get((instance, move.get("source"), move.get("target")))
                if base is None or not move.get("moved") or move.get("phase") != "episode":
                    continue
                compared += 1
                path_delta.append(float(move["joint_path_length_rad"]) - float(base["joint_path_length_rad"]))
                time_delta.append(float(move["sim_execution_time_s"]) - float(base["executed_duration_s"]))
                methods_equal += move["plan_method"] == base["plan_method"]
        phase2 = {"status": "compared", "moves_compared": compared, "same_planner_method": int(methods_equal),
                  "joint_path_abs_delta_rad": stats(np.abs(path_delta).tolist()),
                  "executed_time_abs_delta_s": stats(np.abs(time_delta).tolist()),
                  "note": "Phase 2 moves start from the measured joint state after the previous move and use other object yaws; "
                          "Phase 3 starts every transition at the view configuration, at yaw 0. The view configurations do not "
                          "depend on yaw, so matching path lengths confirm that T0 reproduces the Phase 2 planning problem."}
    out["t0_versus_phase2_moves"] = phase2
    (args.results / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for env_id, e in out["environments"].items():
        print(f"== {env_id}: planned {e['planned']}/{e['transitions']} executed ok {e['executed_ok']}/{e['executed']} logs {e['logs_verified']} "
              f"methods {e['plan_methods']} contacts {e['physx_contacts']} samples {e['executed_samples']}")
        print(f"   joint path mean {e['joint_path_length_rad']['mean']:.3f} median {e['joint_path_length_rad']['median']:.3f} rad; "
              f"exec time mean {e['executed_duration_s']['mean']:.3f} median {e['executed_duration_s']['median']:.3f} s; "
              f"planned time mean {e['planned_duration_s']['mean']:.3f} s; plan wall mean {e['planning_wall_s']['mean']:.3f} max {e['planning_wall_s']['max']:.2f} s")
        print(f"   clearance planned min {e['planned_min_world_clearance_m']['min']:.4f} executed min {e['executed_min_world_clearance_m']['min']:.4f} "
              f"(exec-planned min {e['executed_minus_planned_world_clearance_m']['min']:.5f}); self planned {e['planned_min_self_clearance_m']['min']:.4f} "
              f"executed {e['executed_min_self_clearance_m']['min']:.4f}; below-margin transitions {e['transitions_with_executed_samples_below_planning_margin']}; "
              f"closest {e['executed_closest_obstacle']}")
        print(f"   tracking max {e['max_tracking_error_rad']['max']:.4f} rad; final cam err max {e['final_camera_position_error_m']['max'] * 1000:.3f} mm / "
              f"{e['final_camera_orientation_error_deg']['max']:.3f} deg; capture err median {e['capture_position_error_m']['median'] * 1000:.3f} max "
              f"{e['capture_position_error_m']['max'] * 1000:.3f} mm / {e['capture_orientation_error_deg']['max']:.3f} deg ({e['captures']} captures); "
              f"FK-vs-sim hand max {e['max_fk_hand_deviation_m']['max'] * 1e6:.2f} um")
        print("   view clearance min: " + ", ".join(f"{v} {e['view_min_world_clearance_m'][v].get('min', float('nan')):.4f} {e['view_closest_obstacle'][v]}" for v in VIEW_IDS))
        print(f"   IK {e['view_ik_sources']} change from T0 max {e['view_change_from_T0_rad_max']}; limit margin min {e['view_joint_limit_margin_rad_min']:.3f}")
        v = e["visibility"]
        print(f"   visibility {v['passed']}/{v['checked']}; unobstructed min {v['unobstructed_fraction']['min']:.3f}; silhouette in image min "
              f"{v['silhouette_fraction_in_image']['min']:.3f}; bbox fully in FOV {v['bbox_fully_in_fov']}; behind table max "
              f"{v['geometric_fraction_behind_table']['max']:.3f}; behind robot spheres max {v['geometric_fraction_behind_robot_spheres']['max']:.3f}; "
              f"alone-visible min {v['object_alone_visible_fraction']['min']:.3f}")
        s = e["support"]
        print(f"   support {s['supported']}/12 margin min {s['support_margin_m']['min']:.4f} footprint min {s['footprint_margin_m']['min']:.4f} "
              f"all-yaw min {s['support_margin_all_yaws_m']['min']:.4f} (negative for {s['objects_with_negative_all_yaw_margin']}); consistent {s['geometry_consistent']}")
        for label, m in e["matched_with_T0_by_planner_method"].items():
            print(f"   vs T0 [{label}]: n {m['transitions']} identical {m['identical_joint_path']} path d mean {m['joint_path_delta_rad_mean']:+.3f} "
                  f"[{m['joint_path_delta_rad_min']:+.3f}, {m['joint_path_delta_rad_max']:+.3f}] rad; time d mean {m['executed_time_delta_s_mean']:+.3f} "
                  f"[{m['executed_time_delta_s_min']:+.3f}, {m['executed_time_delta_s_max']:+.3f}] s")
        print(f"   like-for-like with T0: {e['like_for_like_with_T0']}")
        for item in e["infeasible_views"]:
            print(f"   INFEASIBLE {item}")
    print("T0 vs Phase 2:", json.dumps(phase2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
