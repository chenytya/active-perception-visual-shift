"""R2 Phase 3, stage 3B: endpoint feasibility mask and adaptive stopping on the Panda (closed loop).

Modes (run from the repository root)::

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3b_adaptive_stop.py run --stage smoke
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3b_adaptive_stop.py run --stage dev --conditions normal
    python scripts/r2_phase3_stage3b_adaptive_stop.py select
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3b_adaptive_stop.py run --stage devcheck --conditions normal
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3b_adaptive_stop.py run --stage eval --conditions normal
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3b_adaptive_stop.py run --stage repeat --conditions normal
    python scripts/r2_phase3_stage3b_analysis.py

``run`` executes closed-loop episodes in the stage-2 scenes (same environment, planner, margins, execution
checks and frozen models) with the endpoint feasibility mask and one stopping mechanism per method.
``dev`` runs one move-only rollout per selector on the development objects (policy_val). ``select`` replays
every candidate stopping mechanism on those rollouts, applies the selection and screening rules of
``configs/r2_phase3_stage3b_adaptive_stop.yaml`` and freezes ``selected_stop_config.json``. ``devcheck``,
``eval`` and ``repeat`` run the frozen methods for real.

Nothing is trained. The frozen models, the stage-2 and stage-3A results and the locked final test are
never written to; the final test is never read.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.adaptive_stop import NO_FEASIBLE_VIEW, StopConfig, feasibility_mask, replay_prefix  # noqa: E402
from simulation.camera_views import VIEW_IDS  # noqa: E402

CONFIG = ROOT / "configs" / "r2_phase3_stage3b_adaptive_stop.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_stage3b"
RESULTS = ROOT / "docs" / "results" / "r2_phase3_stage3b"
SELECTED = RESULTS / "selected_stop_config.json"
STAGE3B_FILES = ("scripts/r2_phase3_stage3b_adaptive_stop.py", "integration/adaptive_stop.py", "policy/stop_rules.py",
                 "configs/r2_phase3_stage3b_adaptive_stop.yaml", "configs/r2_phase3_stage3b_r3_risk_model.json")
STAGES = ("smoke", "dev", "devcheck", "eval", "repeat")
CONSERVATIVE = {"margin": "larger", "risk_cost_per_s": "smaller"}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path: Path = CONFIG) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def text_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_risk_model(cfg: dict):
    from policy.stop_rules import RiskModel

    path = ROOT / cfg["risk_model"]["path"]
    if text_sha(path) != cfg["risk_model"]["sha256"]:
        raise RuntimeError("The R3 risk model file differs from the frozen R3 record")
    return RiskModel.from_json(json.loads(path.read_text(encoding="utf-8")))


def objects_for(base, split: str) -> list[dict]:
    """Manifest instances of one split, ordered by class and id. The final test is refused."""
    if split not in ("policy_val", "dev_test"):
        raise SystemExit(f"Stage 3B reads policy_val and dev_test objects only, not {split!r}")
    manifest = json.loads(base.MANIFEST.read_text(encoding="utf-8"))
    items = sorted((i for i in manifest["instances"] if i["split"] == split),
                   key=lambda i: (base.CLASS_NAMES.index(i["class_name"]), i["instance_id"]))
    if not items or any(i["split"] == "final_test" for i in items):
        raise RuntimeError("Unexpected object selection")
    return items


# --------------------------------------------------------------------------- methods

def protocol_kwargs(cfg: dict) -> dict:
    return {"max_views": int(cfg["protocol"]["max_views"])}


def rollout_methods(cfg: dict) -> dict:
    """Move-only rollouts to the budget: no external stop; Full BC's learned STOP is masked."""
    return {f"rollout_{m}": StopConfig(mover=m, external_rule="none", learned_stop="mask" if m == "bc_full" else "accept",
                                       **protocol_kwargs(cfg)) for m in cfg["development"]["rollouts"]}


def control_methods(cfg: dict) -> dict:
    """The stage-2 stopping mechanisms, here with the feasibility mask."""
    p = cfg["protocol"]
    common = dict(external_rule="entropy", threshold=float(p["entropy_threshold"]), min_views=int(p["min_views"]), **protocol_kwargs(cfg))
    return {"control_bc_full": StopConfig(mover="bc_full", learned_stop="accept", **common),
            "control_ppo_entropy": StopConfig(mover="ppo_bc_nostop", **common),
            "control_fixed_entropy": StopConfig(mover="fixed_sequence", **common)}


def smoke_methods(cfg: dict) -> dict:
    """One method of every kind, with arbitrary parameters (the smoke test checks mechanics, not results)."""
    p, k = cfg["protocol"], protocol_kwargs(cfg)
    methods = {**control_methods(cfg), **rollout_methods(cfg)}
    methods["smoke_random"] = StopConfig(mover="random", external_rule="entropy", threshold=float(p["entropy_threshold"]), **k)
    methods["smoke_bc_gate"] = StopConfig(mover="bc_full", external_rule="entropy", threshold=float(p["entropy_threshold"]),
                                          learned_stop="gate", gate_margin=0.25, **k)
    methods["smoke_ppo_margin"] = StopConfig(mover="ppo_bc_nostop", external_rule="margin", threshold=0.25, **k)
    methods["smoke_ppo_risk_cost"] = StopConfig(mover="ppo_bc_nostop", external_rule="risk_cost", threshold=0.05, **k)
    methods["smoke_fixed_risk_cost"] = StopConfig(mover="fixed_sequence", external_rule="risk_cost", threshold=0.05, **k)
    return methods


def selected_methods(selected: dict) -> dict:
    return {name: StopConfig.from_dict(selected["methods"][name]) for name in selected["run_methods"]}


def stage_plan(cfg: dict, stage: str, base) -> dict:
    """Objects, starts and methods of one stage."""
    dev, ev = cfg["development"], cfg["evaluation"]
    if stage == "smoke":
        items = objects_for(base, dev["split"])
        picked = [next(i for i in items if i["class_name"] == c) for c in ("mug", "bowl")]
        return {"objects": picked, "starts": [0], "methods": smoke_methods(cfg), "split": dev["split"], "selected_sha256": None}
    if stage == "dev":
        return {"objects": objects_for(base, dev["split"]), "starts": list(dev["starts"]), "methods": rollout_methods(cfg),
                "split": dev["split"], "selected_sha256": None}
    if not SELECTED.exists():
        raise SystemExit(f"{SELECTED} is missing: run the development rollouts and `select` first")
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    if selected["config_sha256"] != text_sha(CONFIG):
        raise SystemExit("selected_stop_config.json was produced with a different configuration file")
    methods = selected_methods(selected)
    split, starts = {"devcheck": (dev["split"], dev["closed_loop_check_starts"]), "eval": (ev["split"], ev["starts"]),
                     "repeat": (ev["split"], ev["repeat_starts"])}[stage]
    return {"objects": objects_for(base, split), "starts": list(starts), "methods": methods, "split": split,
            "selected_sha256": text_sha(SELECTED)}


def build_provenance(base, s2, cfg: dict, stage: str, plan: dict) -> dict:
    stage2_cfg = s2.vs.load_stage2_config(ROOT / cfg["stage2_config"])
    details = {"phase": cfg["phase"], "stage": stage, "stage2_fingerprint": s2.build_provenance(base, stage2_cfg)["fingerprint"],
               "stage3b_files_sha256": {f: text_sha(ROOT / f) for f in STAGE3B_FILES},
               "selected_stop_config_sha256": plan["selected_sha256"], "split": plan["split"], "starts": plan["starts"],
               "methods": {name: config.to_dict() for name, config in plan["methods"].items()}}
    return {"fingerprint": hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(), "details": details}


def check_resume(base, out: Path, provenance: dict) -> None:
    from simulation.robot_arm import tabletop as tt

    record = out / "provenance.json"
    episodes = list(out.glob("*/episodes/*/start_*/*/episode.json")) if out.exists() else []
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["fingerprint"] != provenance["fingerprint"]:
            raise SystemExit("Refusing to resume: this output folder was produced by a different experiment definition.\n"
                             f"  differing: {base.provenance_differences(saved, provenance)}\n  use a new --output folder.")
    elif episodes:
        raise SystemExit("Refusing to resume: the output folder has episodes but no provenance.json")
    else:
        out.mkdir(parents=True, exist_ok=True)
        tt.write_json(record, {**provenance, "git": base.git_state(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})


def episode_directory(out: Path, condition: str, instance_id: str, start: int, method: str) -> Path:
    return out / condition / "episodes" / instance_id / f"start_{start:02d}" / method


# --------------------------------------------------------------------------- CPU worker

def worker(args) -> None:
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image

        torch.set_num_threads(4)
        from integration.adaptive_stop import AdaptiveStopWorker
        from policy.offline import FixedSequencePolicy
        from policy.train_bc import LearnedBCPolicy
        from policy.train_ppo import LearnedPPOPolicy
        from vision.inference import ResNet18Recognizer

        base = load_script("r2_robot_baselines")
        cfg = load_config(args.config)
        models = base.frozen_models()
        for entry in models.values():
            if base.sha(entry["path"]) != entry["sha256"]:
                raise RuntimeError("Frozen checkpoint changed")
        recognizer = ResNet18Recognizer(base.V3 / "recognizer" / "best.pt", device="cpu",
                                        calibration_path=base.V3 / "recognizer" / "calibration.json")
        movers = {"bc_full": LearnedBCPolicy(models["bc_full"]["path"]), "ppo_bc_nostop": LearnedPPOPolicy(models["ppo_bc_nostop"]["path"]),
                  "fixed_sequence": FixedSequencePolicy()}
        engine = AdaptiveStopWorker(recognizer, movers, load_risk_model(cfg))
    print(json.dumps({"ready": True, "temperature": recognizer.temperature}), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                operation = request.get("operation")
                started = time.perf_counter()
                if operation == "configure":
                    engine.configure(StopConfig.from_dict(request["config"]), request.get("random_seed"))
                    response = {"configured": request["config"]["mover"]}
                elif operation == "observe":
                    with Image.open(request["image_path"]) as image:
                        rgb = np.asarray(image.convert("RGB"))
                    response = engine.observe(rgb, current_view=request["current_view"], history_mask=request["history_mask"],
                                              legal_action_mask=request["legal_action_mask"],
                                              protocol_legal_action_mask=request["protocol_legal_action_mask"])
                elif operation == "resolve":
                    response = engine.resolve(request["planned_time_s"])
                else:
                    raise ValueError(f"Unknown operation: {operation}")
                response["inference_wall_s"] = time.perf_counter() - started
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = {"error": traceback.format_exc()}
        print(json.dumps(response, allow_nan=False), file=protocol, flush=True)


# --------------------------------------------------------------------------- Isaac driver

def preview_move(robot, view_id: str) -> dict:
    """Planned duration of the move to ``view_id`` from the measured joint state, without executing anything.

    Same planner call and time parameterization as ``RobotViewEnvironment.move_to`` (the planner is
    deterministic, so the move that is then executed has this plan).
    """
    started = time.perf_counter()
    q_start, q_goal = robot.env.get_joint_positions(), robot.q_views[view_id]
    if np.max(np.abs(q_start - q_goal)) < 1e-3:
        return {"target": view_id, "success": True, "planned_duration_s": 0.0, "plan_method": "none", "planning_wall_s": time.perf_counter() - started}
    plan = robot.planner.plan(q_start, q_goal)
    if not plan.success:
        return {"target": view_id, "success": False, "planned_duration_s": None, "message": plan.message, "planning_wall_s": time.perf_counter() - started}
    trajectory = robot.planner.time_parameterize(plan.path)
    return {"target": view_id, "success": True, "planned_duration_s": float(trajectory.times[-1] - trajectory.times[0]),
            "plan_method": plan.method, "planning_wall_s": time.perf_counter() - started}


def run_episode(base, robot, bridge, directory: Path, method: str, config: StopConfig, meta: dict) -> dict:
    """One closed-loop episode with the feasibility mask. Mirrors ``r2_robot_baselines.run_episode``:
    a failed, colliding or erroring move ends the episode at once as ``motion_failure``."""
    from PIL import Image

    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    if robot.current_view_id != "FRONT":
        robot.phase = "reposition"
        try:
            if not robot.move_to("FRONT")["success"]:
                base.recover_to_front(robot)
        except Exception:
            base.recover_to_front(robot)
    robot.phase = "episode"
    directory.mkdir(parents=True, exist_ok=True)
    bridge.request({"operation": "configure", "config": config.to_dict(),
                    "random_seed": base.random_scene_seed(meta["instance_id"], meta["start_index"])})
    planner = CameraViewPlanner()
    planner.reset()
    feasible = [v for v in VIEW_IDS if v in robot.q_views]
    task_started = time.perf_counter()
    steps, reason, failure = [], None, None
    while True:
        view = planner.current_view_id
        started = time.perf_counter()
        image = robot.env.capture_rgb()
        render_wall = time.perf_counter() - started
        path = directory / f"{len(steps):02d}_{view.lower()}.png"
        Image.fromarray(image).save(path)
        protocol_legal = [bool(v) for v in planner.legal_action_mask]
        legal = [bool(v) for v in feasibility_mask(protocol_legal, feasible)]   # infeasible views never reach the selector
        started = time.perf_counter()
        result = bridge.request({"operation": "observe", "image_path": str(path.resolve()), "current_view": list(planner.current_view),
                                 "history_mask": list(planner.history_mask), "legal_action_mask": legal,
                                 "protocol_legal_action_mask": protocol_legal})
        inference_wall, preview = result["inference_wall_s"], None
        if result["needs_planned_time"]:
            preview = preview_move(robot, result["proposed_move"])
            result = bridge.request({"operation": "resolve", "planned_time_s": preview["planned_duration_s"]})
            inference_wall += result["inference_wall_s"]
        request_wall = time.perf_counter() - started - (preview["planning_wall_s"] if preview else 0.0)
        camera_error = robot.camera_pose_error(view)
        step = {"index": len(steps), "view_id": view, "image": path.name,
                **{k: v for k, v in result.items() if k not in ("inference_wall_s", "needs_planned_time")},
                "render_wall_s": render_wall, "inference_wall_s": inference_wall, "request_wall_s": request_wall,
                "camera_position_error_m": camera_error[0], "camera_orientation_error_deg": camera_error[1],
                "preview": preview, "move": None}
        steps.append(step)
        if result["termination_reason"]:
            reason = result["termination_reason"]
            break
        action = Action(result["action"])
        if action.value not in robot.q_views:
            raise RuntimeError(f"The masked selector returned the infeasible view {action.value}")
        try:
            move = robot.move_to(action.value)
        except Exception as error:   # planning or execution error
            failure = {"kind": getattr(error, "kind", "execution_error"), "message": f"{type(error).__name__}: {error}"}
            step["move"] = {"source": view, "target": action.value, "success": False, "failure_reasons": [failure["kind"]],
                            "error": failure["message"]}
            reason = "motion_failure"
            break
        step["move"] = move
        if not move["success"]:
            failure = {"kind": "+".join(move["failure_reasons"]), "message": "move executed but failed its checks"}
            reason = "motion_failure"
            break
        planner.step(action)
    task_wall = time.perf_counter() - task_started
    episode = base.summarize_episode(meta, method, steps, reason, failure, task_wall)
    unresolved = reason == NO_FEASIBLE_VIEW
    episode.update(stop_config=config.to_dict(), feasible_views=feasible, infeasible_views=[v for v in VIEW_IDS if v not in feasible],
                   unresolved_termination=unresolved,
                   # Task success: correct final class, no motion failure, and the episode was not cut short for lack of a view.
                   task_success=bool(episode["correct"] and not unresolved),
                   preplanning_wall_s=float(sum(s["preview"]["planning_wall_s"] for s in steps if s["preview"])))
    base.write_json(directory / "episode.json", episode)
    if failure is not None:
        base.recover_to_front(robot)
    return episode


def run(args) -> int:
    from simulation.robot_arm import tabletop as tt

    base, s2 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift")
    cfg = load_config(args.config)
    stage2_cfg = s2.vs.load_stage2_config(ROOT / cfg["stage2_config"])
    plan = stage_plan(cfg, args.stage, base)
    out = args.output / args.stage
    provenance = build_provenance(base, s2, cfg, args.stage, plan)
    check_resume(base, out, provenance)       # before Isaac Sim starts: fail fast
    git = base.git_state()
    conditions = args.conditions or (["normal", "partial_occlusion"] if args.stage == "smoke" else cfg["conditions"])
    objects = [o for o in plan["objects"] if not args.objects or any(o["instance_id"].endswith(k) or o["class_name"] == k for k in args.objects)]
    methods = {k: v for k, v in plan["methods"].items() if not args.methods or k in args.methods}
    app = s2.start_app()
    bridge = worker_log = None
    code = 0
    try:
        from integration.live_policy import JsonWorkerBridge
        from simulation.robot_arm.motion_planner import obstacle_to_dict
        from simulation.robot_arm.visual_shift_env import ShiftPandaEnv

        tag = "_".join(conditions)
        worker_log = open(out / f"worker_{tag}.log", "a", encoding="utf-8")
        bridge = JsonWorkerBridge([str(args.worker_python), str(Path(__file__).resolve()), "worker", "--config", str(args.config)], worker_log)
        invocation = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": args.stage, "conditions": conditions, "git": git,
                      "provenance_fingerprint": provenance["fingerprint"], "config_sha256": text_sha(args.config),
                      "episodes_run": 0, "episodes_reused": 0, "errors": [], "isaac_sim": stage2_cfg["isaac_sim_version"]}
        for name in conditions:
            condition = stage2_cfg["conditions"][name]
            scene = s2.scene_for(stage2_cfg, condition["tabletop"])
            for item in objects:
                todo = [(s, m) for s in plan["starts"] for m in methods
                        if not (episode_directory(out, name, item["instance_id"], s, m) / "episode.json").exists()]
                invocation["episodes_reused"] += len(plan["starts"]) * len(methods) - len(todo)
                if not todo:
                    continue
                env = s2.make_env(app, base, stage2_cfg, condition["tabletop"], scene, item, ShiftPandaEnv)
                robot = None
                try:
                    robot = s2.make_robot(env, stage2_cfg, condition["tabletop"], scene)
                    for start in plan["starts"]:
                        pending = [m for s, m in todo if s == start]
                        if not pending:
                            continue
                        yaw = s2.start_yaw(base, item["instance_id"], start)
                        geometry = s2.configure_scene(env, robot, stage2_cfg, condition, yaw)
                        lighting = env.lighting_parameters()
                        infeasible = [v for v in VIEW_IDS if v not in robot.q_views]
                        tt.write_json(out / name / "scenes" / item["instance_id"] / f"start_{start:02d}.json", {
                            "condition": name, "tabletop": condition["tabletop"], "instance_id": item["instance_id"],
                            "class_name": item["class_name"], "split": item["split"], "start_index": start, "start_yaw_deg": yaw,
                            "lighting": lighting, "occluder": geometry, "object_scale": env.object_scale,
                            "view_center_m": robot.center.tolist(), "view_radius_m": robot.radius,
                            "obstacles": [obstacle_to_dict(o) for o in robot.obstacles], "view_ik": robot.ik_report,
                            "infeasible_views": infeasible, "planner_margins_m": {"world": robot.checker.world_margin_m, "self": robot.checker.self_margin_m},
                            "provenance_fingerprint": provenance["fingerprint"]})
                        if abs(lighting["light_scale"] - condition["light_scale"]) > 1e-12 or (geometry is not None) != bool(condition["occluder"]):
                            raise RuntimeError("Scene does not match the condition")
                        for method in pending:
                            meta = {"instance_id": item["instance_id"], "class_name": item["class_name"], "split": item["split"],
                                    "class_index": base.CLASS_NAMES.index(item["class_name"]), "stage_object": item["split"],
                                    "stage": args.stage, "start_index": start, "start_yaw_deg": yaw, "object_yaw_deg": -yaw,
                                    "condition": name, "tabletop": condition["tabletop"], "light_scale": lighting["light_scale"],
                                    "occluder_enabled": geometry is not None, "git_commit": git["commit"],
                                    "git_tracked_files_modified": git["tracked_files_modified"],
                                    "provenance_fingerprint": provenance["fingerprint"],
                                    "episode_id": f"{args.stage}/{name}/{item['instance_id']}/start_{start:02d}/{method}",
                                    "group_id": f"{item['instance_id']}_start_{start:03d}_{name}"}
                            directory = episode_directory(out, name, item["instance_id"], start, method)
                            if "FRONT" not in robot.q_views:   # nothing can be observed
                                episode = {**meta, "method": method, "views": [], "num_views": 0, "status": "failed", "correct": False,
                                           "task_success": False, "unresolved_termination": False, "termination_reason": "initial_view_infeasible",
                                           "motion_failure": "infeasible_viewpoint", "motion_success": False, "robot_sim_time_s": 0.0,
                                           "stop_config": methods[method].to_dict(), "infeasible_views": infeasible, "steps": []}
                                tt.write_json(directory / "episode.json", episode)
                            else:
                                episode = run_episode(base, robot, bridge, directory, method, methods[method], meta)
                                if env.light_scale != condition["light_scale"]:
                                    raise RuntimeError("Light scale changed during an episode")
                            invocation["episodes_run"] += 1
                            print(f"[{invocation['episodes_run']:4d}] {name:17s} {item['class_name']:7s} {item['instance_id'][-6:]} s{start} {method:26s} "
                                  f"{'-'.join(episode['views']):26s} ok={int(episode['task_success'])} {episode['termination_reason']:20s} "
                                  f"sim {episode.get('robot_sim_time_s', 0.0):.2f}s infeasible={','.join(infeasible) or '-'}"
                                  + (f" FAILED: {episode['motion_failure']}" if episode["status"] == "failed" else ""), flush=True)
                except Exception as error:   # a run error is not a result: the remaining episodes stay unrun and are listed
                    traceback.print_exc()
                    invocation["errors"].append({"condition": name, "instance_id": item["instance_id"], "error": f"{type(error).__name__}: {error}"})
                    code = 1
                finally:
                    env.close()
                    app.update()
        invocation["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tt.write_json(out / f"run_manifest_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json", invocation)
        print(f"STAGE {args.stage} {conditions} DONE: run {invocation['episodes_run']}, reused {invocation['episodes_reused']}, "
              f"errors {len(invocation['errors'])}", flush=True)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        if bridge is not None:
            bridge.close()
        if worker_log is not None:
            worker_log.close()
        app.close()
    return code


# --------------------------------------------------------------------------- outcomes (CPU)

def load_episodes(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*/episodes/*/start_*/*/episode.json"))]


def executed_time(moves: list) -> float:
    """Simulated execution time of the moves that were actually executed (a failed executed move counts)."""
    return float(sum(m.get("sim_execution_time_s", 0.0) for m in moves if m))


def outcome_from_episode(e: dict) -> dict:
    """The quantities every table uses, from a closed-loop episode log."""
    steps = e["steps"]
    last = steps[-1] if steps else {}
    moves = [s["move"] for s in steps if s.get("move")]
    failed = e["status"] == "failed"
    return {"condition": e["condition"], "instance_id": e["instance_id"], "class_name": e["class_name"], "start_index": e["start_index"],
            "method": e["method"], "num_views": e["num_views"], "views": "-".join(e["views"]),
            "task_success": bool(e["task_success"]), "belief_correct_at_end": bool(e.get("belief_correct_at_end", False)),
            "status": e["status"], "termination_reason": e["termination_reason"], "motion_failure": e.get("motion_failure"),
            "unresolved_termination": bool(e.get("unresolved_termination", False)),
            "motion_time_s": executed_time(moves), "planned_motion_time_s": float(sum(m.get("planned_duration_s", 0.0) for m in moves)),
            "final_entropy": last.get("entropy"), "final_margin": last.get("margin"), "final_risk": last.get("risk"),
            "final_confidence": last.get("confidence"),
            "learned_stops_proposed": sum(bool(s.get("learned_stop_proposed")) for s in steps),
            "learned_stops_rejected": sum(s.get("learned_stop_accepted") is False for s in steps),
            "decisions": sum(s.get("proposed_move") is not None for s in steps),
            "decisions_with_masked_view": sum(bool(s.get("masked_infeasible_views")) and s.get("proposed_move") is not None for s in steps),
            "mask_changed_choice": sum(bool(s.get("mask_changed_choice")) for s in steps),
            "infeasible_views": ",".join(e.get("infeasible_views", [])),
            "planning_wall_s": e.get("planning_wall_s", 0.0) + e.get("preplanning_wall_s", 0.0), "inference_wall_s": e.get("inference_wall_s", 0.0),
            "failed": failed}


def outcome_from_replay(e: dict, method: str, config: StopConfig, risk_model) -> dict:
    """The same quantities for the prefix of a move-only rollout that ``config`` would have produced."""
    replay = replay_prefix(e["steps"], config, risk_model)
    last_index = replay["last_step"]
    steps = e["steps"][: last_index + 1]
    moves = [s["move"] for s in steps[:-1]] + ([steps[-1]["move"]] if replay["motion_failure"] else [])
    last = steps[-1]
    reason = replay["termination_reason"]
    belief = bool(last["prediction"] == e["class_index"])
    events = replay["events"]
    kind = None
    if replay["motion_failure"]:
        kind = "+".join(last["move"].get("failure_reasons", ["motion_failure"]))
    return {"condition": e["condition"], "instance_id": e["instance_id"], "class_name": e["class_name"], "start_index": e["start_index"],
            "method": method, "num_views": last_index + 1, "views": "-".join(s["view_id"] for s in steps),
            "task_success": bool(belief and not replay["motion_failure"] and reason != NO_FEASIBLE_VIEW), "belief_correct_at_end": belief,
            "status": "failed" if replay["motion_failure"] else "completed", "termination_reason": reason, "motion_failure": kind,
            "unresolved_termination": reason == NO_FEASIBLE_VIEW, "motion_time_s": executed_time(moves),
            "planned_motion_time_s": float(sum(m.get("planned_duration_s", 0.0) for m in moves if m)),
            "final_entropy": last["entropy"], "final_margin": last["margin"], "final_risk": last.get("risk"), "final_confidence": last["confidence"],
            "learned_stops_proposed": sum(bool(ev["learned_stop_proposed"]) for ev in events),
            "learned_stops_rejected": sum(ev["learned_stop_accepted"] is False for ev in events),
            "decisions": sum(s.get("proposed_move") is not None for s in steps),
            "decisions_with_masked_view": sum(bool(s.get("masked_infeasible_views")) and s.get("proposed_move") is not None for s in steps),
            "mask_changed_choice": sum(bool(s.get("mask_changed_choice")) for s in steps[:-1]) + int(bool(last.get("mask_changed_choice")) and replay["motion_failure"]),
            "infeasible_views": ",".join(e.get("infeasible_views", [])), "planning_wall_s": None, "inference_wall_s": None,
            "failed": replay["motion_failure"]}


def summarize(outcomes: list[dict]) -> dict:
    """Primary and secondary metrics of a set of scheduled episodes. Failed and unresolved episodes stay in every denominator."""
    n = len(outcomes)
    success = sum(o["task_success"] for o in outcomes)
    total_time = float(sum(o["motion_time_s"] for o in outcomes))
    completed = [o for o in outcomes if o["status"] == "completed"]
    successful = [o for o in outcomes if o["task_success"]]
    return {"scheduled": n, "task_successes": success, "task_success": success / n if n else None,
            "mean_motion_time_s": total_time / n if n else None,
            "cost_per_successful_task_s": total_time / success if success else None,
            "completed": len(completed),
            "accuracy_completed": (sum(o["belief_correct_at_end"] for o in completed) / len(completed)) if completed else None,
            "mean_motion_time_successful_s": float(np.mean([o["motion_time_s"] for o in successful])) if successful else None,
            "mean_views": float(np.mean([o["num_views"] for o in outcomes])) if n else None,
            "motion_failures": sum(o["failed"] for o in outcomes),
            "unresolved_terminations": sum(o["unresolved_termination"] for o in outcomes)}


# --------------------------------------------------------------------------- selection (CPU)

def meets_reference(by_condition: dict, reference: dict) -> bool:
    normal = by_condition["normal"]["task_success"]
    return bool(normal >= reference["normal_task_success_min"] - 1e-12
                and all(by_condition[c]["task_success"] >= normal - reference["max_drop_below_normal"] - 1e-12
                        for c in by_condition if c != "normal"))


def choose(rows: list[dict], conservative: str) -> dict:
    """Selection rule of the configuration: lowest cost among parameters meeting the reference, else highest success."""
    sign = -1.0 if conservative == "larger" else 1.0
    admissible = [r for r in rows if r["meets_reference"]]
    if admissible:
        best = min(admissible, key=lambda r: (round(r["mean_motion_time_s"], 9), -r["task_success"], sign * r["parameter"]))
        return {**best, "targets_met_on_development": True}
    best = min(rows, key=lambda r: (-r["task_success"], round(r["mean_motion_time_s"], 9), sign * r["parameter"]))
    return {**best, "targets_met_on_development": False}


def evaluate_on_development(rollouts: dict, method: str, config: StopConfig, risk_model, conditions: list[str]) -> dict:
    """Replay one stopping mechanism on the development rollouts of its selector."""
    outcomes = [outcome_from_replay(e, method, config, risk_model) for e in rollouts[config.mover]]
    by_condition = {c: summarize([o for o in outcomes if o["condition"] == c]) for c in conditions}
    return {"outcomes": outcomes, "pooled": summarize(outcomes), "by_condition": by_condition}


def family_config(cfg: dict, family: dict, parameter: float) -> StopConfig:
    p, k = cfg["protocol"], protocol_kwargs(cfg)
    min_views = int(family.get("min_views", p["min_views"]))
    if family.get("learned_stop") == "gate":
        return StopConfig(mover=family["mover"], external_rule="entropy", threshold=float(p["entropy_threshold"]), min_views=min_views,
                          learned_stop="gate", gate_margin=float(parameter), **k)
    return StopConfig(mover=family["mover"], external_rule=family["external_rule"], threshold=float(parameter), min_views=min_views, **k)


def select(args) -> int:
    """Replay every candidate on the development rollouts, apply the fixed rules, freeze the selected configuration."""
    base, s2 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift")
    cfg = load_config(args.config)
    risk_model = load_risk_model(cfg)
    dev_objects = len(objects_for(base, cfg["development"]["split"]))
    conditions, reference, grids = cfg["conditions"], cfg["reliability_reference"], cfg["grids"]
    dev_folder = args.output / "dev"
    episodes = load_episodes(dev_folder)
    rollouts = {m: [e for e in episodes if e["method"] == f"rollout_{m}"] for m in cfg["development"]["rollouts"]}
    expected = len(conditions) * dev_objects * len(cfg["development"]["starts"])
    for mover, items in rollouts.items():
        if len(items) != expected:
            raise SystemExit(f"Development rollouts incomplete for {mover}: {len(items)} of {expected}")
        if any(e["split"] != cfg["development"]["split"] for e in items):
            raise SystemExit("A development rollout is not from the development split")
    rows, selected_families = [], {}

    def grid_rows(name: str, family: dict) -> list[dict]:
        out = []
        for parameter in grids[family["grid"]]:
            result = evaluate_on_development(rollouts, name, family_config(cfg, family, parameter), risk_model, conditions)
            row = {"family": name, "parameter": float(parameter), **result["pooled"], "meets_reference": meets_reference(result["by_condition"], reference),
                   **{f"{c}_{k}": result["by_condition"][c][k] for c in conditions for k in ("task_success", "mean_motion_time_s", "motion_failures")}}
            out.append(row)
        return out

    families = dict(cfg["selection"]["families"])
    families["ablation_min_views_1"] = cfg["selection"]["ablation_min_views_1"]
    for name, family in families.items():
        family_rows = grid_rows(name, family)
        best = choose(family_rows, CONSERVATIVE[family["grid"]])
        for r in family_rows:
            r["selected"] = r["parameter"] == best["parameter"]
        rows += family_rows
        selected_families[name] = {"parameter": best["parameter"], "targets_met_on_development": best["targets_met_on_development"],
                                   "grid": grids[family["grid"]], "family": family}
    p, k = cfg["protocol"], protocol_kwargs(cfg)
    tau_gate, tau, kappa = (selected_families[n]["parameter"] for n in ("e1_gate", "e2_margin", "e3_risk_cost"))
    reference_gate = float(grids["r3_reference_margin_gate"])
    entropy = dict(external_rule="entropy", threshold=float(p["entropy_threshold"]), min_views=int(p["min_views"]), **k)
    methods = {**control_methods(cfg),
               "e1_bc_margin_gate": StopConfig(mover="bc_full", learned_stop="gate", gate_margin=tau_gate, **entropy),
               "e1_bc_margin_gate_r3ref": StopConfig(mover="bc_full", learned_stop="gate", gate_margin=reference_gate, **entropy),
               "e2_ppo_margin_stop": StopConfig(mover="ppo_bc_nostop", external_rule="margin", threshold=tau, min_views=int(p["min_views"]), **k),
               "e3_ppo_risk_cost": StopConfig(mover="ppo_bc_nostop", external_rule="risk_cost", threshold=kappa, min_views=int(p["min_views"]), **k),
               "e4_fixed_risk_cost": StopConfig(mover="fixed_sequence", external_rule="risk_cost", threshold=kappa, min_views=int(p["min_views"]), **k),
               "ablation_ppo_margin_stop_min1": StopConfig(mover="ppo_bc_nostop", external_rule="margin",
                                                           threshold=selected_families["ablation_min_views_1"]["parameter"], min_views=1, **k)}
    # Shared external stop: each frozen candidate rule on the three selectors.
    shared_rules = {"entropy": dict(external_rule="entropy", threshold=float(p["entropy_threshold"])),
                    "margin": dict(external_rule="margin", threshold=tau), "risk_cost": dict(external_rule="risk_cost", threshold=kappa)}
    shared_rows = []
    for rule, parameters in shared_rules.items():
        per_selector = {}
        for mover in ("bc_full", "ppo_bc_nostop", "fixed_sequence"):
            config = StopConfig(mover=mover, learned_stop="mask" if mover == "bc_full" else "accept", min_views=int(p["min_views"]), **parameters, **k)
            result = evaluate_on_development(rollouts, f"shared_{rule}_{mover}", config, risk_model, conditions)
            per_selector[mover] = {"config": config, "pooled": result["pooled"], "meets_reference": meets_reference(result["by_condition"], reference),
                                   "by_condition": result["by_condition"]}
        shared_rows.append({"rule": rule, "parameter": parameters["threshold"], "all_meet_reference": all(v["meets_reference"] for v in per_selector.values()),
                            "mean_motion_time_s": float(np.mean([v["pooled"]["mean_motion_time_s"] for v in per_selector.values()])),
                            "mean_task_success": float(np.mean([v["pooled"]["task_success"] for v in per_selector.values()])), "selectors": per_selector})
    admissible = [r for r in shared_rows if r["all_meet_reference"]]
    shared = (min(admissible, key=lambda r: (round(r["mean_motion_time_s"], 9), -r["mean_task_success"])) if admissible
              else max(shared_rows, key=lambda r: (r["mean_task_success"], -r["mean_motion_time_s"])))
    shared_names = {}
    for mover, label in (("bc_full", "bc_moveonly"), ("ppo_bc_nostop", "ppo"), ("fixed_sequence", "fixed")):
        config = shared["selectors"][mover]["config"]
        existing = next((n for n, c in methods.items() if c == config), None)
        name = existing or f"shared_{label}_{shared['rule']}"
        methods[name] = config
        shared_names[label] = name
    # Secondary shared-stop comparison. Not part of the rule fixed before the pilot: added after the development
    # replay (and before any evaluation scene was run) because the risk-cost rule was within one development
    # episode of the selected rule at about a third less motion time. The selected shared rule stays the primary one.
    secondary_names = {}
    if shared["rule"] != "risk_cost":
        secondary = next(r for r in shared_rows if r["rule"] == "risk_cost")
        for mover, label in (("bc_full", "bc_moveonly"), ("ppo_bc_nostop", "ppo"), ("fixed_sequence", "fixed")):
            config = secondary["selectors"][mover]["config"]
            name = next((n for n, c in methods.items() if c == config), None) or f"shared_{label}_risk_cost"
            methods[name] = config
            secondary_names[label] = name
    # Development replay of every method, and screening against the matched control.
    development, screening = {}, {}
    for name, config in methods.items():
        result = evaluate_on_development(rollouts, name, config, risk_model, conditions)
        development[name] = {"pooled": result["pooled"], "by_condition": result["by_condition"], "meets_reference": meets_reference(result["by_condition"], reference)}
    controls = {"bc_full": "control_bc_full", "ppo_bc_nostop": "control_ppo_entropy", "fixed_sequence": "control_fixed_entropy"}
    rule = cfg["screening"]
    always = set(controls.values()) | set(shared_names.values()) | {"e1_bc_margin_gate_r3ref"}
    for name in set(secondary_names.values()) - set(shared_names.values()):
        if name.startswith("shared_"):
            screening[name] = {"control": controls[methods[name].mover], "advance": True,
                               "reason": "secondary shared-stop comparison (risk-cost), added after the development replay and before the evaluation"}
    for name, config in methods.items():
        control = controls[config.mover]
        if name in screening:
            continue
        if name in always:
            screening[name] = {"control": None if name in controls.values() else control, "advance": True,
                               "reason": "control" if name in controls.values() else
                               ("shared-stop comparison" if name in shared_names.values() else "fixed R3 reference gate, declared in advance")}
            continue
        a, b = development[name]["pooled"], development[control]["pooled"]
        not_worse = a["task_success"] >= b["task_success"] - rule["task_success_tolerance"] - 1e-12
        cheaper = a["mean_motion_time_s"] <= rule["cost_ratio_max"] * b["mean_motion_time_s"] + 1e-12
        better = a["task_success"] >= b["task_success"] + rule["task_success_tolerance"] - 1e-12
        screening[name] = {"control": control, "advance": bool(not_worse and (cheaper or better)),
                           "task_success": a["task_success"], "control_task_success": b["task_success"],
                           "mean_motion_time_s": a["mean_motion_time_s"], "control_mean_motion_time_s": b["mean_motion_time_s"],
                           "reason": "not dominated by its control on development" if not_worse and (cheaper or better)
                           else "dominated by or not distinguishable from its control on development"}
    if methods["e1_bc_margin_gate"] == methods["e1_bc_margin_gate_r3ref"]:
        screening["e1_bc_margin_gate"] = {"control": "control_bc_full", "advance": False, "reason": "identical to e1_bc_margin_gate_r3ref"}
    run_methods = [n for n in methods if screening[n]["advance"]]
    dev_provenance = json.loads((dev_folder / "provenance.json").read_text(encoding="utf-8"))
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen": True, "config_sha256": text_sha(args.config),
              "risk_model_sha256": cfg["risk_model"]["sha256"],
              "development": {"split": cfg["development"]["split"], "objects": dev_objects, "starts": cfg["development"]["starts"], "conditions": conditions,
                              "scenes": expected, "rollouts_per_selector": expected, "provenance_fingerprint": dev_provenance["fingerprint"],
                              "method": "prefix replay of move-only rollouts (integration.adaptive_stop.replay_prefix)"},
              "selection_rule": cfg["selection"]["rule"], "reliability_reference": reference,
              "families": selected_families,
              "shared_stop": {"rule": shared["rule"], "parameter": shared["parameter"], "all_selectors_meet_reference_on_development": shared["all_meet_reference"],
                              "candidates": [{kk: vv for kk, vv in r.items() if kk != "selectors"} |
                                             {"selectors": {m: {"pooled": v["pooled"], "meets_reference": v["meets_reference"]} for m, v in r["selectors"].items()}}
                                             for r in shared_rows], "methods": shared_names,
                              "secondary_rule": "risk_cost" if secondary_names else None, "secondary_methods": secondary_names},
              "methods": {n: c.to_dict() for n, c in methods.items()}, "development_replay": development, "screening": screening,
              "run_methods": run_methods, "evaluation_scenes_read": False}
    RESULTS.mkdir(parents=True, exist_ok=True)
    s2.write_csv(RESULTS / "development_selection.csv", rows)
    SELECTED.write_text(json.dumps(record, indent=1), encoding="utf-8")
    for name, info in selected_families.items():
        print(f"{name:22s} parameter {info['parameter']:<6} targets met on development: {info['targets_met_on_development']}")
    print("shared stop:", shared["rule"], shared["parameter"], "all meet reference:", shared["all_meet_reference"])
    for name in methods:
        d = development[name]["pooled"]
        print(f"  {name:32s} success {d['task_success']:.3f}  time {d['mean_motion_time_s']:.2f}s  views {d['mean_views']:.2f}  "
              f"fail {d['motion_failures']}  advance={screening[name]['advance']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("worker", "run", "select"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=STAGES, default="smoke")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--objects", nargs="*", default=None, help="limit to class names or instance-id suffixes (debugging)")
    parser.add_argument("--methods", nargs="*", default=None, help="limit to these method names (debugging)")
    parser.add_argument("--worker-python", type=Path, default=Path(r"C:\Users\PC\miniconda3\python.exe"))
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
        return 0
    return {"run": run, "select": select}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
