"""R2 Phase 1: six-view eye-in-hand Franka Panda demo and validation.

Solves IK for the six named views, then plans and (in Isaac Sim) executes all 30
directed transitions between distinct views, starting each one from the documented
joint configuration of its source view. Captures an RGB image at every reached view
and writes the motion-cost and transition-success matrices.

Isaac Sim (from the repository root)::

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\demo_panda_six_views.py

CPU planning only (no simulator; simulator columns are written as NOT RUN)::

    python scripts/demo_panda_six_views.py --cpu-only

``--publish-results DIR`` copies the small CSV/JSON results and the six view images
to DIR (for example ``docs/results/r2``). Large outputs (dense trajectories, every
transition image) stay in ``--output-dir``.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.camera_views import VIEW_IDS  # noqa: E402
from simulation.robot_arm.camera_pose import USD_TO_OPTICAL, make_transform, pose_error  # noqa: E402
from simulation.robot_arm.kinematics import IKSettings, PandaKinematics, select_consistent_configurations  # noqa: E402
from simulation.robot_arm.motion_planner import (  # noqa: E402
    CollisionChecker,
    MotionCostLog,
    MotionPlanner,
    PlannerSettings,
    TrajectoryExecutor,
    motion_metrics,
    obstacle_to_dict,
)
from simulation.robot_arm.panda_env import DEFAULT_SCENE_CONFIG, load_scene_config  # noqa: E402

NOT_RUN = "NOT RUN"
TRANSITION_COLUMNS = (
    "source", "target", "success", "failure_reason", "plan_success", "plan_method", "planning_time_s", "rrt_iterations",
    "n_waypoints", "planned_collision_free", "planned_min_world_clearance_m", "planned_min_self_clearance_m",
    "joint_path_length_rad", "joint_abs_travel_rad", "hand_path_length_m", "camera_path_length_m", "camera_rotation_deg",
    "camera_straight_line_m", "planned_duration_s",
    "sim_executed", "sim_execution_time_s", "sim_wall_time_s", "sim_settle_steps", "sim_max_tracking_error_rad",
    "sim_final_joint_error_rad", "sim_within_joint_limits", "sim_executed_collision_free",
    "sim_executed_min_world_clearance_m", "sim_physx_robot_scene_contacts", "sim_physx_min_separation_m",
    "sim_final_camera_position_error_m", "sim_final_camera_orientation_error_deg",
    "sim_usd_camera_position_error_m", "sim_usd_camera_orientation_error_deg",
    "sim_executed_joint_path_length_rad", "sim_executed_camera_path_length_m", "image",
)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def solve_views(config, kinematics, checker, targets, log) -> tuple[dict, str]:
    """Collision-free IK for every view -> the documented start configuration of each view.

    With ``views.start_configurations`` in the config, each documented configuration
    seeds a local IK refinement on the (possibly re-measured) target, which keeps its
    arm branch. Otherwise all collision-free IK solutions with enough clearance are
    collected and one per view is selected to minimize the summed pairwise joint
    distance, so the six configurations lie on one consistent arm branch.
    """
    ik = config.ik
    settings = IKSettings(position_tolerance_m=float(ik.get("position_tolerance_m", 1e-4)),
                          orientation_tolerance_deg=float(ik.get("orientation_tolerance_deg", 0.05)))
    min_clearance = float(ik.get("min_clearance_m", 0.03))
    min_margin = float(ik.get("min_joint_limit_margin_rad", 0.1))
    documented = (config.raw.get("views") or {}).get("start_configurations")

    def clearance(q):
        report = checker.check(q)
        return min(report.min_world_clearance_m, report.min_self_clearance_m)

    chosen = {}
    if documented:
        source = "config views.start_configurations (refined by local IK on the measured targets)"
        for view_id in VIEW_IDS:
            seed = np.asarray(documented[view_id], dtype=float)
            result = kinematics.solve_ik(targets[view_id].camera_pose_optical, seeds=[seed], random_seeds=0,
                                         settings=settings, is_valid=checker.is_valid)
            result.message += f"; max change from documented {float(np.max(np.abs(result.q - seed))):.2e} rad"
            chosen[view_id] = result
    else:
        source = "selected from all collision-free IK solutions (minimum summed pairwise joint distance)"
        candidates = {}
        for view_id in VIEW_IDS:
            candidates[view_id] = kinematics.collision_free_candidates(
                targets[view_id].camera_pose_optical,
                lambda q: checker.is_valid(q) and kinematics.limit_margin(q) >= min_margin,
                clearance=clearance, min_clearance_m=min_clearance,
                random_seeds=int(ik.get("random_seeds", 96)), rng_seed=int(ik.get("rng_seed", 0)), settings=settings)
            log(f"IK {view_id:6s}: {len(candidates[view_id])} collision-free solutions with clearance >= {min_clearance} m "
                f"and joint-limit margin >= {min_margin} rad")
        empty = [v for v in VIEW_IDS if not candidates[v]]
        for view_id in empty:
            chosen[view_id] = kinematics.solve_ik(targets[view_id].camera_pose_optical, random_seeds=int(ik.get("random_seeds", 96)),
                                                  rng_seed=int(ik.get("rng_seed", 0)), settings=settings, is_valid=checker.is_valid)
        if not empty:
            picks = select_consistent_configurations({v: [c.q for c in candidates[v]] for v in VIEW_IDS},
                                                     rng_seed=int(ik.get("rng_seed", 0)))
            chosen = {v: candidates[v][picks[v]] for v in VIEW_IDS}
    solutions = {}
    for view_id in VIEW_IDS:
        result, target = chosen[view_id], targets[view_id].camera_pose_optical
        report = checker.check(result.q)
        solutions[view_id] = {
            **result.as_dict(),
            "collision": report.as_dict(),
            "validation": kinematics.validate_pose(result.q, target),
            "manipulability": kinematics.manipulability(result.q),
            "joint_limit_margin_rad": kinematics.limit_margin(result.q),
            "ik_and_collision_ok": bool(result.success and report.valid),
            "target": targets[view_id].as_dict(),
        }
        log(f"IK {view_id:6s}: ok={result.success and report.valid} pos_err={result.position_error_m:.2e} m "
            f"rot_err={result.orientation_error_deg:.2e} deg clearance={report.min_world_clearance_m:.3f} m "
            f"self={report.min_self_clearance_m:.3f} m q={np.round(result.q, 4).tolist()}")
    return solutions, source


def physx_contact_positive_control(env, kinematics, checker, planner, q_start, log, samples: int = 4000) -> dict:
    """Execute a deliberately colliding straight motion (start valid, goal in the mug/table) under PhysX."""
    rng = np.random.default_rng(0)
    goal = None
    for _ in range(samples):
        q = np.clip(q_start + rng.normal(0.0, 0.35, 7), kinematics.lower + 0.05, kinematics.upper - 0.05)
        report = checker.check(q)
        if report.min_self_clearance_m > 0.0 and report.min_world_clearance_m < -0.03 and                 set(report.world_collisions) & {"mug", "table"} and "floor" not in report.world_collisions:
            goal = q
            break
    if goal is None:
        return {"status": "no colliding goal found", "detected": False}
    env.teleport(q_start, settle_steps=60)
    env.start_contact_monitor()
    TrajectoryExecutor(env, max_settle_steps=60).execute(planner.time_parameterize([q_start, goal]))
    contacts = env.stop_contact_monitor()
    touching = [c for c in contacts if c["min_separation_m"] <= 0.0]
    colliders = sorted({c["scene_collider"].split("/")[2] for c in touching if c["scene_collider"].count("/") >= 2})
    result = {"status": "run", "goal_q": goal.tolist(), "sphere_model_collisions": checker.check(goal).world_collisions,
              "sphere_model_min_clearance_m": checker.check(goal).min_world_clearance_m,
              "physx_contact_reports": len(contacts), "physx_touching_contacts": len(touching),
              "physx_scene_colliders": colliders, "detected": len(touching) > 0}
    log(f"PhysX contact positive control: sphere model {result['sphere_model_collisions']} "
        f"({result['sphere_model_min_clearance_m']:.3f} m); PhysX touching contacts {len(touching)} with {colliders}; "
        f"detected={result['detected']}")
    env.teleport(q_start, settle_steps=120)
    return result


def save_png(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_SCENE_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: outputs/r2_panda_six_views/<timestamp>")
    parser.add_argument("--cpu-only", action="store_true", help="plan without Isaac Sim; simulator results are NOT RUN")
    parser.add_argument("--gui", action="store_true", help="run Isaac Sim with a window instead of headless")
    parser.add_argument("--transitions", nargs="*", default=None, help="subset like FRONT:LEFT TOP:BACK (default: all 30)")
    parser.add_argument("--publish-results", type=Path, default=None, help="copy small CSV/JSON/PNG results here")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.output_dir or ROOT / "outputs" / "r2_panda_six_views" / (stamp + ("_cpu" if args.cpu_only else "_isaac"))
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "run.log", "w", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    config = load_scene_config(args.config)
    app = env = None
    exit_code = 0
    try:
        if not args.cpu_only:
            from isaacsim import SimulationApp

            app = SimulationApp({"headless": not args.gui})
            from simulation.robot_arm.panda_env import PandaSixViewEnv

            env = PandaSixViewEnv(app, config)
            log(f"Isaac scene ready; mug bounds {np.round(env.mug_bounds[0], 4).tolist()} .. {np.round(env.mug_bounds[1], 4).tolist()}")

        # ---- geometry: use the simulator's measured mug bounds when available
        mug_bounds = env.mug_bounds if env is not None else None
        center, radius = config.view_geometry(mug_bounds)
        targets = config.view_targets(center, radius)
        kinematics = PandaKinematics(world_to_base=config.world_to_base, mount=config.mount, finger_opening_m=config.finger_opening_m)
        planning = config.planning
        checker = CollisionChecker(kinematics, config.obstacles(mug_bounds),
                                   world_margin_m=float(planning.get("world_margin_m", 0.02)),
                                   self_margin_m=float(planning.get("self_margin_m", 0.005)))
        planner_settings = PlannerSettings(**{k: v for k, v in planning.items() if k in PlannerSettings.__dataclass_fields__})
        validation = config.validation
        pos_tol = float(validation.get("final_position_tolerance_m", 0.005))
        rot_tol = float(validation.get("final_orientation_tolerance_deg", 1.0))
        contact_tol = float(validation.get("physx_contact_separation_m", 0.0))
        log(f"Mug center {np.round(center, 4).tolist()}, view radius {radius:.5f} m, base {config.base_position_m}, "
            f"yaw {config.base_yaw_deg} deg, camera tilt {config.camera_tilt_deg} deg")

        if env is not None:
            base_error = pose_error(env.base_world_pose(), config.world_to_base)
            log(f"Robot base pose error vs config: {base_error[0]:.2e} m, {base_error[1]:.2e} deg")

        solutions, start_source = solve_views(config, kinematics, checker, targets, log)
        start_configs = {v: np.asarray(solutions[v]["q"]) for v in VIEW_IDS}
        log(f"Start configurations: {start_source}")
        with open(out / "start_configurations.yaml", "w", encoding="utf-8") as handle:
            handle.write("# paste under views: in configs/r2_robot_arm.yaml to document/freeze them\n  start_configurations:\n")
            for view_id in VIEW_IDS:
                values = ", ".join(f"{v:.6f}" for v in start_configs[view_id])
                handle.write(f"    {view_id}: [{values}]\n")

        # ---- per-view verification in the simulator
        view_records = {}
        images_dir = out / "images"
        for view_id in VIEW_IDS:
            record = {"view_id": view_id, "ik_and_collision_ok": solutions[view_id]["ik_and_collision_ok"]}
            if env is not None and record["ik_and_collision_ok"]:
                env.teleport(start_configs[view_id], settle_steps=120)
                q_sim = env.get_joint_positions()
                fk_pose = kinematics.camera_pose(q_sim)
                usd_pose = env.camera_world_pose_usd()
                usd_optical = make_transform(usd_pose[:3, :3] @ USD_TO_OPTICAL, usd_pose[:3, 3])
                target = targets[view_id].camera_pose_optical
                image = env.capture_rgb()
                save_png(images_dir / f"view_{view_id.lower()}.png", image)
                record.update({
                    "sim_q": q_sim.tolist(),
                    "sim_joint_error_rad": float(np.max(np.abs(q_sim - start_configs[view_id]))),
                    "sim_fk_camera_error": pose_error(fk_pose, target),
                    "sim_usd_camera_error": pose_error(usd_optical, target),
                    "image": f"images/view_{view_id.lower()}.png",
                    "image_mean_rgb": np.asarray(image).reshape(-1, 3).mean(axis=0).tolist(),
                })
                log(f"VIEW {view_id:6s}: joint err {record['sim_joint_error_rad']:.2e} rad; FK camera err "
                    f"{record['sim_fk_camera_error'][0]*1000:.2f} mm / {record['sim_fk_camera_error'][1]:.3f} deg; USD camera err "
                    f"{record['sim_usd_camera_error'][0]*1000:.2f} mm / {record['sim_usd_camera_error'][1]:.3f} deg")
            else:
                record["sim"] = NOT_RUN if env is None else "skipped: no valid IK"
            view_records[view_id] = record

        # ---- 30 directed transitions
        pairs = [(a, b) for a in VIEW_IDS for b in VIEW_IDS if a != b]
        if args.transitions:
            wanted = {tuple(item.split(":")) for item in args.transitions}
            pairs = [p for p in pairs if p in wanted]
        cost_log = MotionCostLog()
        planner = MotionPlanner(checker, planner_settings)
        trajectories = {}
        for source, target_view in pairs:
            row = {"source": source, "target": target_view, "success": False, "failure_reason": ""}
            if not (solutions[source]["ik_and_collision_ok"] and solutions[target_view]["ik_and_collision_ok"]):
                row["failure_reason"] = "no valid IK for source or target"
                cost_log.add(row)
                continue
            q_a, q_b = start_configs[source], start_configs[target_view]
            plan = planner.plan(q_a, q_b)
            row.update({"plan_success": plan.success, "plan_method": plan.method, "planning_time_s": plan.planning_time_s,
                        "rrt_iterations": plan.iterations, "n_waypoints": len(plan.path)})
            if not plan.success:
                row["failure_reason"] = "planning failed: " + plan.message
                cost_log.add(row)
                log(f"{source:>6s} -> {target_view:6s}: PLAN FAILED ({plan.message})")
                continue
            trajectory = planner.time_parameterize(plan.path)
            dense = checker.path_report(plan.path, planner_settings.resolution_rad)
            metrics = motion_metrics(kinematics, trajectory.positions, trajectory.times)
            row.update({"planned_collision_free": dense["collision_free"],
                        "planned_min_world_clearance_m": dense["min_world_clearance_m"],
                        "planned_min_self_clearance_m": dense["min_self_clearance_m"],
                        **{k: v for k, v in metrics.items() if k != "duration_s"}, "planned_duration_s": metrics["duration_s"]})
            trajectories[f"{source}_to_{target_view}_planned_t"] = trajectory.times
            trajectories[f"{source}_to_{target_view}_planned_q"] = trajectory.positions
            if env is None:
                row.update({k: NOT_RUN for k in TRANSITION_COLUMNS if k.startswith("sim_")})
                row["success"] = bool(dense["collision_free"])
                row["failure_reason"] = "" if row["success"] else "planned path in collision"
                row["image"] = NOT_RUN
            else:
                env.teleport(q_a, settle_steps=90)
                env.start_contact_monitor()
                execution = TrajectoryExecutor(env).execute(trajectory)
                contacts = env.stop_contact_monitor()
                touching = [c for c in contacts if c["min_separation_m"] <= contact_tol and not (
                    c["robot_actor"].endswith("panda_link0") and ("RobotMount" in c["scene_collider"] or "Floor" in c["scene_collider"]))]
                executed = checker.path_report(list(execution.measured[:: max(1, len(execution.measured) // 400)]) + [execution.measured[-1]],
                                               planner_settings.resolution_rad)
                q_final = execution.measured[-1]
                final_fk = pose_error(kinematics.camera_pose(q_final), targets[target_view].camera_pose_optical)
                usd_pose = env.camera_world_pose_usd()
                usd_error = pose_error(make_transform(usd_pose[:3, :3] @ USD_TO_OPTICAL, usd_pose[:3, 3]),
                                       targets[target_view].camera_pose_optical)
                limits_ok = bool(all(kinematics.within_limits(q, tolerance=1e-3) for q in execution.measured))
                executed_metrics = motion_metrics(kinematics, execution.measured[:: max(1, len(execution.measured) // 400)])
                image = env.capture_rgb()
                image_name = f"transitions/{source.lower()}_to_{target_view.lower()}.png"
                save_png(out / image_name, image)
                trajectories[f"{source}_to_{target_view}_sim_t"] = execution.times
                trajectories[f"{source}_to_{target_view}_sim_q"] = execution.measured
                row.update({
                    "sim_executed": True, "sim_execution_time_s": execution.sim_time_s, "sim_wall_time_s": execution.wall_time_s,
                    "sim_settle_steps": execution.settle_steps, "sim_max_tracking_error_rad": execution.max_tracking_error_rad,
                    "sim_final_joint_error_rad": execution.final_error_rad, "sim_within_joint_limits": limits_ok,
                    "sim_executed_collision_free": executed["collision_free"],
                    "sim_executed_min_world_clearance_m": executed["min_world_clearance_m"],
                    "sim_physx_robot_scene_contacts": len(touching),
                    "sim_physx_min_separation_m": min((c["min_separation_m"] for c in contacts), default=float("nan")),
                    "sim_final_camera_position_error_m": final_fk[0], "sim_final_camera_orientation_error_deg": final_fk[1],
                    "sim_usd_camera_position_error_m": usd_error[0], "sim_usd_camera_orientation_error_deg": usd_error[1],
                    "sim_executed_joint_path_length_rad": executed_metrics["joint_path_length_rad"],
                    "sim_executed_camera_path_length_m": executed_metrics["camera_path_length_m"],
                    "image": image_name, "physx_contacts": touching[:20],
                })
                reasons = []
                if not dense["collision_free"]:
                    reasons.append("planned path in collision")
                if not executed["collision_free"]:
                    reasons.append("executed path in collision (sphere model)")
                if touching:
                    reasons.append(f"{len(touching)} PhysX robot-scene contacts")
                if not limits_ok:
                    reasons.append("joint limit exceeded")
                if final_fk[0] > pos_tol or final_fk[1] > rot_tol:
                    reasons.append("final camera pose error above tolerance")
                if usd_error[0] > pos_tol or usd_error[1] > rot_tol:
                    reasons.append("USD camera pose error above tolerance")
                row["success"] = not reasons
                row["failure_reason"] = "; ".join(reasons)
            cost_log.add(row)
            log(f"{source:>6s} -> {target_view:6s}: success={row['success']} method={plan.method} "
                f"joint={row['joint_path_length_rad']:.3f} rad cam={row['camera_path_length_m']:.3f} m "
                f"T={row['planned_duration_s']:.2f} s plan={plan.planning_time_s:.2f} s "
                + ("" if env is None else f"exec={row['sim_execution_time_s']:.2f} s err={row['sim_final_camera_position_error_m']*1000:.2f} mm "
                   f"contacts={row['sim_physx_robot_scene_contacts']}") + (f" [{row['failure_reason']}]" if row["failure_reason"] else ""))

        # ---- PhysX contact positive control: drive the arm into the mug/table on purpose and
        # require the contact monitor to fire, so "0 contacts" above is a meaningful result.
        contact_control = NOT_RUN
        if env is not None:
            contact_control = physx_contact_positive_control(env, kinematics, checker, planner, start_configs["CLOSER"], log)

        # ---- outputs
        matrices_dir = out / "matrices"
        cost_log.write_matrix_csv(matrices_dir / "transition_success.csv", cost_log.success_matrix())
        cost_log.write_matrix_csv(matrices_dir / "plan_success.csv", cost_log.success_matrix("plan_success"))
        for metric in ("joint_path_length_rad", "camera_path_length_m", "hand_path_length_m", "camera_rotation_deg",
                       "planned_duration_s", "planning_time_s", "sim_execution_time_s", "sim_final_camera_position_error_m"):
            if env is None and metric.startswith("sim_"):
                continue
            cost_log.write_matrix_csv(matrices_dir / f"cost_{metric}.csv", cost_log.matrix(metric))
        cost_log.write_records_csv(out / "transitions.csv", TRANSITION_COLUMNS)
        np.savez_compressed(out / "trajectories.npz", **trajectories)
        successes = sum(bool(r.get("success")) for r in cost_log.records)
        summary = {
            "mode": "cpu_only" if env is None else "isaac_sim",
            "created": stamp,
            "git_commit": git_commit(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "config_file": str(args.config),
            "config": config.raw,
            "mug_center_m": np.asarray(center).tolist(),
            "view_radius_m": radius,
            "obstacles": [obstacle_to_dict(o) for o in checker.obstacles],
            "camera_mount_hand_to_optical": config.mount.hand_to_optical.tolist(),
            "views": {v: {"ik": solutions[v], "sim": view_records[v]} for v in VIEW_IDS},
            "documented_start_configurations": {v: start_configs[v].tolist() for v in VIEW_IDS},
            "start_configuration_source": start_source,
            "physx_contact_positive_control": contact_control,
            "transitions_attempted": len(pairs),
            "transitions_successful": successes,
            "ik_ok_views": sum(solutions[v]["ik_and_collision_ok"] for v in VIEW_IDS),
            "success_criteria": {
                "planned_and_executed_paths_collision_free_sphere_model": True,
                "physx_robot_scene_contacts_with_separation_le_m": contact_tol,
                "final_camera_position_tolerance_m": pos_tol,
                "final_camera_orientation_tolerance_deg": rot_tol,
                "joint_limits_tolerance_rad": 1e-3,
            },
        }
        if env is not None:
            summary["scene"] = env.scene_parameters()
        cost_log.write_json(out / "transitions.json", summary)
        log(f"IK-valid views: {summary['ik_ok_views']}/6; successful transitions: {successes}/{len(pairs)}")
        log(f"Outputs: {out.resolve()}")

        if args.publish_results:
            publish = args.publish_results
            publish.mkdir(parents=True, exist_ok=True)
            tag = "isaac" if env is not None else "cpu"
            shutil.copy(out / "transitions.csv", publish / f"transitions_{tag}.csv")
            shutil.copy(out / "transitions.json", publish / f"summary_{tag}.json")
            for csv_path in sorted(matrices_dir.glob("*.csv")):
                (publish / f"matrices_{tag}").mkdir(exist_ok=True)
                shutil.copy(csv_path, publish / f"matrices_{tag}" / csv_path.name)
            if env is not None:
                for png in sorted(images_dir.glob("view_*.png")):
                    (publish / "images").mkdir(exist_ok=True)
                    shutil.copy(png, publish / "images" / png.name)
            log(f"Published small results to {publish.resolve()}")
    except BaseException:
        traceback.print_exc()
        traceback.print_exc(file=log_file)
        exit_code = 1
    finally:
        try:
            if env is not None:
                env.close()
        except BaseException:
            traceback.print_exc()
            exit_code = 1
        log_file.close()
        if app is not None:
            app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
