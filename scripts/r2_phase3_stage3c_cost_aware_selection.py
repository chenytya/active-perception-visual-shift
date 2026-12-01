"""R2 Phase 3, stage 3C: cost-aware next-best-view selection on the Panda (closed loop).

Modes (run from the repository root)::

    python scripts/r2_phase3_stage3c_cost_aware_selection.py audit
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3c_cost_aware_selection.py run --stage smoke
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3c_cost_aware_selection.py run --stage matrix --conditions normal
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3c_cost_aware_selection.py run --stage pilot --conditions normal
    python scripts/r2_phase3_stage3c_cost_aware_selection.py screen
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3c_cost_aware_selection.py run --stage extend --conditions normal
    python scripts/r2_phase3_stage3c_cost_aware_selection.py select
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3c_cost_aware_selection.py run --stage eval --conditions normal
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3c_cost_aware_selection.py run --stage repeat --conditions normal
    python scripts/r2_phase3_stage3c_analysis.py

Every method is a view selector with the stage-3B endpoint feasibility mask and the frozen stage-3B risk-cost
STOP. ``pilot`` and ``extend`` run on the development objects (policy_val); ``screen`` and ``select`` apply
the rules of ``configs/r2_phase3_stage3c_cost_aware_selection.yaml`` and freeze ``experiment_manifest.json``;
``eval`` and ``repeat`` run the frozen methods on dev_test. The final test is never read.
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

from integration.adaptive_stop import NO_FEASIBLE_VIEW, feasibility_mask  # noqa: E402
from integration.cost_aware_selection import SelectionConfig  # noqa: E402
from simulation.camera_views import VIEW_IDS  # noqa: E402

CONFIG = ROOT / "configs" / "r2_phase3_stage3c_cost_aware_selection.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_stage3c"
RESULTS = ROOT / "docs" / "results" / "r2_phase3_stage3c"
SCREENING, MANIFEST_FILE, AUDIT = RESULTS / "pilot_screening.json", RESULTS / "experiment_manifest.json", RESULTS / "checkpoint_audit.json"
STAGE3C_FILES = ("scripts/r2_phase3_stage3c_cost_aware_selection.py", "integration/cost_aware_selection.py",
                 "integration/adaptive_stop.py", "policy/stop_rules.py", "scripts/r2_phase3_stage3b_adaptive_stop.py",
                 "configs/r2_phase3_stage3c_cost_aware_selection.yaml", "configs/r2_phase3_stage3b_adaptive_stop.yaml",
                 "configs/r2_phase3_stage3b_r3_risk_model.json")
STAGES = ("smoke", "matrix", "pilot", "extend", "c6dev", "eval", "repeat")
CONTROLS = {"c0_fixed": "fixed_sequence", "c1_bc": "bc_move_only", "c4_ppo": "ppo_bc_nostop"}
RERANKED = {"bc_move_only": ("c2_bc", "c1_bc"), "ppo_bc_nostop": ("c5_ppo", "c4_ppo")}   # selector -> (prefix, control)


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


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight_name(prefix: str, weight: float) -> str:
    return f"{prefix}_w{weight:.2f}"


def checkpoint_paths(cfg: dict, base) -> dict:
    """Path and expected SHA-256 of every learned selector's checkpoint (None: no checkpoint exists)."""
    frozen = base.frozen_models()
    out = {"bc_move_only": frozen["bc_full"], "ppo_bc_nostop": frozen["ppo_bc_nostop"]}
    entry = cfg["selectors"]["robot_cost_bc"]
    out["robot_cost_bc"] = {"path": str(ROOT / entry["checkpoint"]), "sha256": entry["sha256"]}
    trained = ROOT / cfg["selectors"]["ppo_robot_cost"]["checkpoint"]
    record = trained.parent / "frozen.json"          # written once by the conditional training
    out["ppo_robot_cost"] = ({"path": str(trained), "sha256": json.loads(record.read_text())["sha256"]}
                             if trained.exists() and record.exists() else None)
    return out


def split_objects(base, split: str, per_class: int | None = None) -> list[dict]:
    """Manifest instances of one split, ordered by class and id. The final test is refused."""
    if split not in ("train", "policy_val", "dev_test"):
        raise SystemExit(f"Stage 3C reads train, policy_val and dev_test objects only, not {split!r}")
    manifest = json.loads(base.MANIFEST.read_text(encoding="utf-8"))
    items = sorted((i for i in manifest["instances"] if i["split"] == split),
                   key=lambda i: (base.CLASS_NAMES.index(i["class_name"]), i["instance_id"]))
    if per_class is not None:
        items = [i for c in base.CLASS_NAMES for i in [x for x in items if x["class_name"] == c][:per_class]]
    if not items or any(i["split"] != split for i in items):
        raise RuntimeError("Unexpected object selection")
    return items


# --------------------------------------------------------------------------- methods

def make(cfg: dict, selector: str, weight: float = 0.0) -> SelectionConfig:
    p = cfg["protocol"]
    return SelectionConfig(selector=selector, move_weight=float(weight), stop_rate=float(p["stop_rate_per_s"]),
                           min_views=int(p["min_views"]), max_views=int(p["max_views"]))


def control_methods(cfg: dict) -> dict:
    return {name: make(cfg, selector) for name, selector in CONTROLS.items()}


def grid_methods(cfg: dict) -> dict:
    return {weight_name(RERANKED[s][0], w): make(cfg, s, w) for s in RERANKED for w in cfg["grids"][s]}


def pilot_methods(cfg: dict) -> dict:
    return {**control_methods(cfg), "c3_robot_cost_bc": make(cfg, "robot_cost_bc"), "c7_cheapest": make(cfg, "cheapest_feasible"),
            **grid_methods(cfg)}


def stage_plan(cfg: dict, stage: str, base) -> dict:
    dev, ev = cfg["development"], cfg["evaluation"]
    if stage == "smoke":
        items = split_objects(base, dev["split"])
        picked = [next(i for i in items if i["class_name"] == c) for c in ("mug", "bowl")]
        methods = {**control_methods(cfg), "c3_robot_cost_bc": make(cfg, "robot_cost_bc"), "c7_cheapest": make(cfg, "cheapest_feasible"),
                   "c2_bc_w0.25": make(cfg, "bc_move_only", 0.25), "c5_ppo_w1.00": make(cfg, "ppo_bc_nostop", 1.0)}
        return {"objects": picked, "starts": [0], "methods": methods, "split": dev["split"], "frozen_sha256": None}
    if stage == "matrix":
        m = cfg["cost"]["matrix"]
        return {"objects": split_objects(base, m["split"], int(m["objects_per_class"])), "starts": list(m["starts"]), "methods": {},
                "split": m["split"], "frozen_sha256": None}
    if stage == "pilot":
        return {"objects": split_objects(base, dev["split"]), "starts": list(dev["pilot_starts"]), "methods": pilot_methods(cfg),
                "split": dev["split"], "frozen_sha256": None}
    if stage == "extend":
        if not SCREENING.exists():
            raise SystemExit(f"{SCREENING} is missing: run the pilot and `screen` first")
        record = json.loads(SCREENING.read_text(encoding="utf-8"))
        if record["config_sha256"] != text_sha(CONFIG):
            raise SystemExit("pilot_screening.json was produced with a different configuration file")
        methods = {n: SelectionConfig.from_dict(record["methods"][n]) for n in record["extend_methods"]}
        return {"objects": split_objects(base, dev["split"]), "starts": list(dev["extension_starts"]), "methods": methods,
                "split": dev["split"], "frozen_sha256": text_sha(SCREENING)}
    if stage == "c6dev":
        if checkpoint_paths(cfg, base)["ppo_robot_cost"] is None:
            raise SystemExit("There is no Robot-Cost PPO checkpoint: the training gate did not open or training has not run")
        return {"objects": split_objects(base, dev["split"]), "starts": list(dev["pilot_starts"]) + list(dev["extension_starts"]),
                "methods": {"c6_ppo_robot_cost": make(cfg, "ppo_robot_cost")}, "split": dev["split"], "frozen_sha256": None}
    if not MANIFEST_FILE.exists():
        raise SystemExit(f"{MANIFEST_FILE} is missing: run the development stages and `select` first")
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    if not manifest["frozen"]:
        raise SystemExit("The experiment manifest is not frozen yet (a conditional step is still open)")
    if manifest["config_sha256"] != text_sha(CONFIG):
        raise SystemExit("experiment_manifest.json was produced with a different configuration file")
    methods = {n: SelectionConfig.from_dict(manifest["methods"][n]) for n in manifest["run_methods"]}
    starts = ev["starts"] if stage == "eval" else ev["repeat_starts"]
    return {"objects": split_objects(base, ev["split"]), "starts": list(starts), "methods": methods, "split": ev["split"],
            "frozen_sha256": text_sha(MANIFEST_FILE)}


def build_provenance(base, s2, cfg: dict, stage: str, plan: dict) -> dict:
    b3cfg = load_config(ROOT / cfg["stage3b_config"])
    stage2_cfg = s2.vs.load_stage2_config(ROOT / b3cfg["stage2_config"])
    checkpoints = checkpoint_paths(cfg, base)
    details = {"phase": cfg["phase"], "stage": stage, "stage2_fingerprint": s2.build_provenance(base, stage2_cfg)["fingerprint"],
               "stage3c_files_sha256": {f: text_sha(ROOT / f) for f in STAGE3C_FILES},
               "checkpoints_sha256": {k: None if v is None else v["sha256"] for k, v in checkpoints.items()},
               "frozen_record_sha256": plan["frozen_sha256"], "split": plan["split"], "starts": plan["starts"],
               "objects": [o["instance_id"] for o in plan["objects"]],
               "methods": {name: config.to_dict() for name, config in plan["methods"].items()}}
    return {"fingerprint": hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(), "details": details}


def episode_directory(out: Path, condition: str, instance_id: str, start: int, method: str) -> Path:
    return out / condition / "episodes" / instance_id / f"start_{start:02d}" / method


# --------------------------------------------------------------------------- CPU worker

def worker(args) -> None:
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image

        torch.set_num_threads(4)
        from integration.cost_aware_selection import CostAwareWorker
        from policy.train_bc import LearnedBCPolicy
        from policy.train_ppo import LearnedPPOPolicy
        from vision.inference import ResNet18Recognizer

        base, b3 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage3b_adaptive_stop")
        cfg = load_config(args.config)
        policies, loaded = {}, {}
        for name, entry in checkpoint_paths(cfg, base).items():
            if entry is None or not Path(entry["path"]).exists():
                continue
            if file_sha(entry["path"]) != entry["sha256"]:
                raise RuntimeError(f"Checkpoint of {name} differs from its recorded SHA-256")
            kind = cfg["selectors"][name]["kind"]
            policies[name] = (LearnedBCPolicy if kind == "bc" else LearnedPPOPolicy)(entry["path"])
            loaded[name] = entry["sha256"]
        recognizer = ResNet18Recognizer(base.V3 / "recognizer" / "best.pt", device="cpu",
                                        calibration_path=base.V3 / "recognizer" / "calibration.json")
        engine = CostAwareWorker(recognizer, policies, b3.load_risk_model(load_config(ROOT / cfg["stage3b_config"])))
    print(json.dumps({"ready": True, "temperature": recognizer.temperature, "checkpoints": loaded}), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                operation = request.get("operation")
                started = time.perf_counter()
                if operation == "configure":
                    engine.configure(SelectionConfig.from_dict(request["config"]))
                    response = {"configured": request["config"]["selector"]}
                elif operation == "observe":
                    with Image.open(request["image_path"]) as image:
                        rgb = np.asarray(image.convert("RGB"))
                    response = engine.observe(rgb, current_view=request["current_view"], history_mask=request["history_mask"],
                                              legal_action_mask=request["legal_action_mask"],
                                              protocol_legal_action_mask=request["protocol_legal_action_mask"])
                elif operation == "resolve":
                    response = engine.resolve(request["planned_time_s"])
                elif operation == "resolve_costs":
                    response = engine.resolve_costs(request["costs"])
                else:
                    raise ValueError(f"Unknown operation: {operation}")
                response["inference_wall_s"] = time.perf_counter() - started
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = {"error": traceback.format_exc()}
        print(json.dumps(response, allow_nan=False), file=protocol, flush=True)


# --------------------------------------------------------------------------- Isaac driver

def run_episode(base, b3, robot, bridge, directory: Path, method: str, config: SelectionConfig, meta: dict) -> dict:
    """One closed-loop episode. Same order and failure handling as stage 3B; the only addition is that a
    positive-weight or cheapest-view selector gets the planned duration of every feasible candidate."""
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
    bridge.request({"operation": "configure", "config": config.to_dict()})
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
        legal = [bool(v) for v in feasibility_mask(protocol_legal, feasible)]
        started = time.perf_counter()
        result = bridge.request({"operation": "observe", "image_path": str(path.resolve()), "current_view": list(planner.current_view),
                                 "history_mask": list(planner.history_mask), "legal_action_mask": legal,
                                 "protocol_legal_action_mask": protocol_legal})
        inference_wall, previews = result["inference_wall_s"], []
        if result["needs_candidate_costs"]:
            previews = [b3.preview_move(robot, v) for v in result["candidates"]]
            result = bridge.request({"operation": "resolve_costs", "costs": {p["target"]: p["planned_duration_s"] for p in previews}})
            inference_wall += result["inference_wall_s"]
        elif result["needs_planned_time"]:
            previews = [b3.preview_move(robot, result["proposed_move"])]
            result = bridge.request({"operation": "resolve", "planned_time_s": previews[0]["planned_duration_s"]})
            inference_wall += result["inference_wall_s"]
        planning_wall = float(sum(p["planning_wall_s"] for p in previews))
        request_wall = time.perf_counter() - started - planning_wall
        camera_error = robot.camera_pose_error(view)
        step = {"index": len(steps), "view_id": view, "image": path.name,
                **{k: v for k, v in result.items() if k not in ("inference_wall_s", "needs_planned_time", "needs_candidate_costs")},
                "render_wall_s": render_wall, "inference_wall_s": inference_wall, "request_wall_s": request_wall,
                "camera_position_error_m": camera_error[0], "camera_orientation_error_deg": camera_error[1],
                "previews": previews, "preplanning_wall_s": planning_wall, "move": None}
        steps.append(step)
        if result["termination_reason"]:
            reason = result["termination_reason"]
            break
        action = Action(result["action"])
        if action.value not in robot.q_views:
            raise RuntimeError(f"The masked selector returned the infeasible view {action.value}")
        try:
            move = robot.move_to(action.value)
        except Exception as error:   # planning or execution error: the existing motion-failure protocol, no other view is tried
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
    episode.update(selection_config=config.to_dict(), feasible_views=feasible, infeasible_views=[v for v in VIEW_IDS if v not in feasible],
                   unresolved_termination=unresolved, task_success=bool(episode["correct"] and not unresolved),
                   preplanning_wall_s=float(sum(s["preplanning_wall_s"] for s in steps)),
                   candidate_plans=int(sum(len(s["previews"]) for s in steps)), task_wall_s=task_wall)
    base.write_json(directory / "episode.json", episode)
    if failure is not None:
        base.recover_to_front(robot)
    return episode


def measure_matrix(b3, robot) -> list[dict]:
    """Planned duration of every directed pair of feasible views of this scene. Planning only: nothing moves."""
    rows = []
    for source in VIEW_IDS:
        for target in VIEW_IDS:
            if source == target or source not in robot.q_views or target not in robot.q_views:
                continue
            started = time.perf_counter()
            plan = robot.planner.plan(robot.q_views[source], robot.q_views[target])
            duration = None
            if plan.success:
                trajectory = robot.planner.time_parameterize(plan.path)
                duration = float(trajectory.times[-1] - trajectory.times[0])
            rows.append({"source": source, "target": target, "success": bool(plan.success), "planned_duration_s": duration,
                         "plan_method": getattr(plan, "method", None), "planning_wall_s": time.perf_counter() - started})
    return rows


def run(args) -> int:
    from simulation.robot_arm import tabletop as tt

    base, s2, b3 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift"), load_script("r2_phase3_stage3b_adaptive_stop")
    cfg = load_config(args.config)
    stage2_cfg = s2.vs.load_stage2_config(ROOT / load_config(ROOT / cfg["stage3b_config"])["stage2_config"])
    plan = stage_plan(cfg, args.stage, base)
    out = args.output / args.stage
    provenance = build_provenance(base, s2, cfg, args.stage, plan)
    b3.check_resume(base, out, provenance)       # before Isaac Sim starts: fail fast
    git = base.git_state()
    conditions = args.conditions or (["normal", "partial_occlusion"] if args.stage == "smoke" else cfg["conditions"])
    objects = [o for o in plan["objects"] if not args.objects or any(o["instance_id"].endswith(k) or o["class_name"] == k for k in args.objects)]
    methods = {k: v for k, v in plan["methods"].items() if not args.methods or k in args.methods}
    matrix_stage = args.stage == "matrix"
    app = s2.start_app()
    bridge = worker_log = None
    code = 0
    try:
        from integration.live_policy import JsonWorkerBridge
        from simulation.robot_arm.motion_planner import obstacle_to_dict
        from simulation.robot_arm.visual_shift_env import ShiftPandaEnv

        tag = "_".join(conditions)
        if not matrix_stage:
            worker_log = open(out / f"worker_{tag}.log", "a", encoding="utf-8")
            bridge = JsonWorkerBridge([str(args.worker_python), str(Path(__file__).resolve()), "worker", "--config", str(args.config)], worker_log)
        invocation = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": args.stage, "conditions": conditions, "git": git,
                      "provenance_fingerprint": provenance["fingerprint"], "config_sha256": text_sha(args.config),
                      "episodes_run": 0, "episodes_reused": 0, "errors": [], "isaac_sim": stage2_cfg["isaac_sim_version"]}
        for name in conditions:
            condition = stage2_cfg["conditions"][name]
            scene = s2.scene_for(stage2_cfg, condition["tabletop"])
            for item in objects:
                if matrix_stage:
                    todo = [(s, None) for s in plan["starts"] if not (out / name / "matrix" / f"{item['instance_id']}_start_{s:02d}.json").exists()]
                else:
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
                        if abs(lighting["light_scale"] - condition["light_scale"]) > 1e-12 or (geometry is not None) != bool(condition["occluder"]):
                            raise RuntimeError("Scene does not match the condition")
                        if matrix_stage:
                            tt.write_json(out / name / "matrix" / f"{item['instance_id']}_start_{start:02d}.json", {
                                "condition": name, "instance_id": item["instance_id"], "class_name": item["class_name"], "split": item["split"],
                                "start_index": start, "infeasible_views": infeasible, "pairs": measure_matrix(b3, robot),
                                "provenance_fingerprint": provenance["fingerprint"]})
                            invocation["episodes_run"] += 1
                            print(f"[matrix] {name:17s} {item['class_name']:7s} {item['instance_id'][-6:]} s{start} infeasible={','.join(infeasible) or '-'}", flush=True)
                            continue
                        tt.write_json(out / name / "scenes" / item["instance_id"] / f"start_{start:02d}.json", {
                            "condition": name, "tabletop": condition["tabletop"], "instance_id": item["instance_id"],
                            "class_name": item["class_name"], "split": item["split"], "start_index": start, "start_yaw_deg": yaw,
                            "lighting": lighting, "occluder": geometry, "object_scale": env.object_scale,
                            "view_center_m": robot.center.tolist(), "view_radius_m": robot.radius,
                            "obstacles": [obstacle_to_dict(o) for o in robot.obstacles], "view_ik": robot.ik_report,
                            "infeasible_views": infeasible, "planner_margins_m": {"world": robot.checker.world_margin_m, "self": robot.checker.self_margin_m},
                            "provenance_fingerprint": provenance["fingerprint"]})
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
                                           "selection_config": methods[method].to_dict(), "infeasible_views": infeasible, "steps": []}
                                tt.write_json(directory / "episode.json", episode)
                            else:
                                episode = run_episode(base, b3, robot, bridge, directory, method, methods[method], meta)
                                if env.light_scale != condition["light_scale"]:
                                    raise RuntimeError("Light scale changed during an episode")
                            invocation["episodes_run"] += 1
                            print(f"[{invocation['episodes_run']:4d}] {name:17s} {item['class_name']:7s} {item['instance_id'][-6:]} s{start} {method:18s} "
                                  f"{'-'.join(episode['views']):26s} ok={int(episode['task_success'])} {episode['termination_reason']:16s} "
                                  f"sim {episode.get('robot_sim_time_s', 0.0):.2f}s"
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


def outcome(b3, e: dict) -> dict:
    """Stage-3B outcome plus the stage-3C decision counts."""
    o = b3.outcome_from_episode(e)
    steps = e["steps"]
    decisions = [s for s in steps if s.get("proposed_move") is not None]
    moves = [s for s in steps if s.get("move") and s["move"].get("success")]
    gaps = [abs(s["move"]["planned_duration_s"] - s["planned_time_s"]) for s in moves if s.get("planned_time_s") is not None]
    o.update(stage=e["stage"], split=e["split"], selector=e["selection_config"]["selector"], move_weight=e["selection_config"]["move_weight"],
             decisions=len(decisions), actions_changed=sum(bool(s.get("action_changed")) for s in decisions),
             stops_changed=sum(s.get("stop_changed") is True for s in decisions),
             cost_fallbacks=sum(bool(s.get("cost_fallback")) for s in decisions),
             candidate_plans=e.get("candidate_plans", 0), preplanning_wall_s=e.get("preplanning_wall_s", 0.0),
             execution_planning_wall_s=e.get("planning_wall_s", 0.0), inference_wall_s=e.get("inference_wall_s", 0.0),
             render_wall_s=float(sum(s.get("render_wall_s", 0.0) for s in steps)),
             execution_wall_s=float(sum((s["move"] or {}).get("sim_wall_time_s", 0.0) for s in steps if s.get("move"))),
             task_wall_s=e.get("task_wall_s"), max_plan_preview_gap_s=max(gaps) if gaps else None)
    o["planning_wall_s"] = o["preplanning_wall_s"] + o["execution_planning_wall_s"]
    return o


def table(b3, outcomes: list[dict], conditions: list[str], reference: dict) -> dict:
    by_condition = {c: b3.summarize([o for o in outcomes if o["condition"] == c]) for c in conditions}
    return {"pooled": b3.summarize(outcomes), "by_condition": by_condition, "meets_reference": b3.meets_reference(by_condition, reference)}


def passes_screening(candidate: dict, control: dict, rule: dict) -> dict:
    a, b = candidate["pooled"], control["pooled"]
    not_worse = a["task_success"] >= b["task_success"] - rule["success_tolerance"] - 1e-12
    cheaper = a["mean_motion_time_s"] <= rule["cost_ratio_max"] * b["mean_motion_time_s"] + 1e-12
    better = a["task_success"] >= b["task_success"] + rule["success_gain"] - 1e-12
    return {"passes": bool(not_worse and (cheaper or better)), "not_worse": bool(not_worse), "cheaper": bool(cheaper), "better": bool(better),
            "task_success": a["task_success"], "control_task_success": b["task_success"],
            "mean_motion_time_s": a["mean_motion_time_s"], "control_mean_motion_time_s": b["mean_motion_time_s"]}


def rank(rows: list[dict]) -> list[dict]:
    """Selection order: admissible rows by lowest cost; otherwise highest success, lower cost, smaller weight."""
    admissible = [r for r in rows if r["meets_reference"]]
    if admissible:
        return sorted(admissible, key=lambda r: (round(r["mean_motion_time_s"], 9), -r["task_success"], r["move_weight"]))
    return sorted(rows, key=lambda r: (-r["task_success"], round(r["mean_motion_time_s"], 9), r["move_weight"]))


def development_tables(b3, cfg: dict, base, folders: list[Path], starts: list[int]) -> dict:
    """Per method: outcomes and summary on the given development starts. Refuses incomplete or foreign data."""
    episodes = [e for f in folders for e in load_episodes(f) if e["start_index"] in starts]
    if any(e["split"] != cfg["development"]["split"] for e in episodes):
        raise SystemExit("A development episode is not from the development split")
    expected = len(cfg["conditions"]) * len(split_objects(base, cfg["development"]["split"])) * len(starts)
    out = {}
    for method in sorted({e["method"] for e in episodes}):
        outcomes = [outcome(b3, e) for e in episodes if e["method"] == method]
        scenes = {(o["condition"], o["instance_id"], o["start_index"]) for o in outcomes}
        if len(outcomes) != len(scenes):
            raise SystemExit(f"Duplicate development episodes for {method}")
        out[method] = {"complete": len(outcomes) == expected, "outcomes": outcomes,
                       **table(b3, outcomes, cfg["conditions"], cfg["reliability_reference"])}
    return out


def flat(name: str, config: SelectionConfig, t: dict, conditions: list[str]) -> dict:
    return {"method": name, "selector": config.selector, "move_weight": config.move_weight, **t["pooled"], "meets_reference": t["meets_reference"],
            **{f"{c}_{k}": t["by_condition"][c][k] for c in conditions for k in ("task_success", "mean_motion_time_s", "motion_failures")}}


def screen(args) -> int:
    """After the pilot: which nonzero weights go on to the extension scenes."""
    base, s2, b3 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift"), load_script("r2_phase3_stage3b_adaptive_stop")
    cfg = load_config(args.config)
    dev, rule = cfg["development"], cfg["relative_screening"]
    methods = pilot_methods(cfg)
    tables = development_tables(b3, cfg, base, [args.output / "pilot"], dev["pilot_starts"])
    missing = [m for m in methods if m not in tables or not tables[m]["complete"]]
    if missing:
        raise SystemExit(f"Pilot incomplete for: {missing}")
    rows, decisions, extend = [], {}, list(CONTROLS) + ["c3_robot_cost_bc"]
    for name, config in methods.items():
        rows.append({**flat(name, config, tables[name], cfg["conditions"]), "stage": "pilot"})
    for selector, (prefix, control) in RERANKED.items():
        candidates = []
        for w in cfg["grids"][selector]:
            name = weight_name(prefix, w)
            check = passes_screening(tables[name], tables[control], rule)
            decisions[name] = {"control": control, **check}
            if check["passes"]:
                candidates.append({"method": name, "move_weight": float(w), "meets_reference": tables[name]["meets_reference"],
                                   "task_success": tables[name]["pooled"]["task_success"], "mean_motion_time_s": tables[name]["pooled"]["mean_motion_time_s"]})
        kept = [r["method"] for r in rank(candidates)[: int(dev["max_survivors_per_selector"])]] if candidates else []
        for name in (weight_name(prefix, w) for w in cfg["grids"][selector]):
            decisions[name]["extended"] = name in kept
        extend += kept
    fixed, cheap = tables["c0_fixed"]["pooled"], tables["c7_cheapest"]["pooled"]
    promote = bool(cheap["task_success"] >= fixed["task_success"] - rule["success_tolerance"] - 1e-12)
    decisions["c7_cheapest"] = {"control": "c0_fixed", "task_success": cheap["task_success"], "control_task_success": fixed["task_success"],
                                "mean_motion_time_s": cheap["mean_motion_time_s"], "control_mean_motion_time_s": fixed["mean_motion_time_s"],
                                "extended": promote, "rule": dev["cheapest_promotion"]}
    if promote:
        extend.append("c7_cheapest")
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_sha256": text_sha(args.config), "pilot_starts": dev["pilot_starts"],
              "pilot_scenes_per_method": tables["c0_fixed"]["pooled"]["scheduled"],
              "pilot_provenance_fingerprint": json.loads((args.output / "pilot" / "provenance.json").read_text())["fingerprint"],
              "methods": {n: c.to_dict() for n, c in methods.items()}, "decisions": decisions, "extend_methods": extend,
              "pilot": {n: {"pooled": tables[n]["pooled"], "by_condition": tables[n]["by_condition"], "meets_reference": tables[n]["meets_reference"]} for n in methods}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    s2.write_csv(RESULTS / "pilot_grid.csv", rows)
    SCREENING.write_text(json.dumps(record, indent=1), encoding="utf-8")
    for r in rows:
        d = decisions.get(r["method"], {})
        print(f"  {r['method']:18s} success {r['task_success']:.3f}  time {r['mean_motion_time_s']:.2f}s  views {r['mean_views']:.2f}  fail {r['motion_failures']}"
              f"  passes={d.get('passes', '-')}  extended={r['method'] in extend}")
    return 0


def matrix_table(output: Path) -> dict:
    """Mean planned seconds per directed pair over the training-object scenes (all conditions)."""
    values: dict = {}
    files = sorted((output / "matrix").glob("*/matrix/*.json"))
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["split"] != "train":
            raise SystemExit("The cost matrix must come from training objects only")
        for pair in record["pairs"]:
            if pair["success"]:
                values.setdefault((pair["source"], pair["target"]), []).append(pair["planned_duration_s"])
    return {"scenes": len(files), "pairs": {f"{a}>{b}": {"mean_s": float(np.mean(v)), "sd_s": float(np.std(v)), "n": len(v)} for (a, b), v in sorted(values.items())}}


def spearman(x, y) -> float:
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for value in np.unique(v):
            r[v == value] = r[v == value].mean()
        return r
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def matrix_validation(matrix: dict, episodes: list[dict]) -> dict:
    """The training-object matrix against the planned durations of the moves executed on development."""
    predicted, planned = [], []
    for e in episodes:
        for s in e["steps"]:
            move = s.get("move")
            if move and move.get("success") and f"{move['source']}>{move['target']}" in matrix["pairs"]:
                predicted.append(matrix["pairs"][f"{move['source']}>{move['target']}"]["mean_s"])
                planned.append(move["planned_duration_s"])
    if len(planned) < 3:
        return {"moves": len(planned), "spearman": None, "mean_abs_error_s": None}
    error = np.abs(np.asarray(predicted) - np.asarray(planned))
    return {"moves": len(planned), "spearman": spearman(predicted, planned), "mean_abs_error_s": float(error.mean()),
            "p95_abs_error_s": float(np.quantile(error, 0.95)), "directed_pairs_in_matrix": len(matrix["pairs"])}


def select(args) -> int:
    """After the extension: selected weights, C3 screening, the PPO training gate, and the frozen manifest."""
    base, s2, b3 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift"), load_script("r2_phase3_stage3b_adaptive_stop")
    cfg = load_config(args.config)
    dev, rule, gate_cfg, conditions = cfg["development"], cfg["relative_screening"], cfg["ppo_training_gate"], cfg["conditions"]
    screening = json.loads(SCREENING.read_text(encoding="utf-8"))
    if screening["config_sha256"] != text_sha(args.config):
        raise SystemExit("pilot_screening.json was produced with a different configuration file")
    starts = list(dev["pilot_starts"]) + list(dev["extension_starts"])
    folders = [args.output / "pilot", args.output / "extend"] + ([args.output / "c6dev"] if (args.output / "c6dev").exists() else [])
    tables = development_tables(b3, cfg, base, folders, starts)
    extended = screening["extend_methods"]
    missing = [m for m in extended if m not in tables or not tables[m]["complete"]]
    if missing:
        raise SystemExit(f"Development incomplete for: {missing}")
    methods = {n: SelectionConfig.from_dict(c) for n, c in screening["methods"].items()}
    rows = [{**flat(n, methods[n], tables[n], conditions), "stage": "development_216"} for n in extended]
    selected, screens = {}, {}
    for selector, (prefix, control) in RERANKED.items():
        candidates = []
        for name in (n for n in extended if n.startswith(prefix + "_w")):
            check = passes_screening(tables[name], tables[control], rule)
            screens[name] = {"control": control, **check}
            if check["passes"]:
                candidates.append({"method": name, "move_weight": methods[name].move_weight, "meets_reference": tables[name]["meets_reference"],
                                   "task_success": tables[name]["pooled"]["task_success"], "mean_motion_time_s": tables[name]["pooled"]["mean_motion_time_s"]})
        best = rank(candidates)[0] if candidates else None
        selected[selector] = {"method": best["method"] if best else control, "move_weight": best["move_weight"] if best else 0.0,
                              "nonzero_weight_selected": best is not None,
                              "targets_met_on_development": bool(tables[best["method"] if best else control]["meets_reference"]),
                              "control": control, "candidates_extended": [n for n in extended if n.startswith(prefix + "_w")]}
    screens["c3_robot_cost_bc"] = {"control": "c1_bc", **passes_screening(tables["c3_robot_cost_bc"], tables["c1_bc"], rule)}
    # ---- cost matrix (training objects) and its validation on development moves
    matrix = matrix_table(args.output)
    dev_episodes = [e for f in folders[:2] for e in load_episodes(f)]
    validation = matrix_validation(matrix, dev_episodes) if matrix["pairs"] else {"moves": 0, "spearman": None}
    matrix_ok = bool(len(matrix["pairs"]) == 30 and validation["spearman"] is not None and validation["spearman"] >= gate_cfg["matrix_min_spearman"])
    # ---- PPO training gate (development data only)
    previous = json.loads(MANIFEST_FILE.read_text(encoding="utf-8")) if MANIFEST_FILE.exists() else None
    if previous and previous["config_sha256"] == text_sha(args.config):
        gate = previous["ppo_training_gate"]      # decided once; never re-decided after training or evaluation
    else:
        ppo, fixed, original = tables[selected["ppo_bc_nostop"]["method"]]["pooled"], tables["c0_fixed"]["pooled"], tables["c4_ppo"]["pooled"]
        tolerance = gate_cfg["competitive_with_fixed"]
        competitive = bool(ppo["task_success"] >= fixed["task_success"] - tolerance["success_tolerance"] - 1e-12
                           and ppo["mean_motion_time_s"] <= tolerance["cost_ratio_max"] * fixed["mean_motion_time_s"] + 1e-12)
        reranking_passes = selected["ppo_bc_nostop"]["nonzero_weight_selected"]
        reduction = [n for n in extended if n.startswith("c5_ppo_w")
                     and tables[n]["pooled"]["mean_motion_time_s"] <= (1 - gate_cfg["plausible_benefit_cost_reduction"]) * original["mean_motion_time_s"] + 1e-12
                     and tables[n]["pooled"]["task_success"] >= original["task_success"] - rule["success_tolerance"] - 1e-12]
        plausible = bool(reduction or screens["c3_robot_cost_bc"]["passes"])
        if reranking_passes and competitive:
            decision, reason = "defer", "PPO reranking passes the relative screening and is competitive with Fixed Sequence on development"
        elif plausible and matrix_ok:
            decision, reason = "train", "PPO reranking is not competitive with Fixed Sequence, development shows a plausible benefit of cost-awareness, and a clean cost matrix exists"
        elif not plausible:
            decision, reason = "defer", "development shows no plausible benefit of cost-awareness (no qualifying PPO weight, Robot-Cost BC does not pass)"
        else:
            decision, reason = "defer", "no validated offline cost representation for the T2-Table scenes"
        gate = {"decision": decision, "reason": reason, "decided": time.strftime("%Y-%m-%d %H:%M:%S"),
                "ppo_reranking_passes_relative_screening": bool(reranking_passes), "competitive_with_fixed": competitive,
                "selected_ppo": {"method": selected["ppo_bc_nostop"]["method"], "task_success": ppo["task_success"], "mean_motion_time_s": ppo["mean_motion_time_s"]},
                "fixed": {"task_success": fixed["task_success"], "mean_motion_time_s": fixed["mean_motion_time_s"]},
                "original_ppo": {"task_success": original["task_success"], "mean_motion_time_s": original["mean_motion_time_s"]},
                "ppo_weights_with_qualifying_cost_reduction": reduction, "robot_cost_bc_passes_screening": screens["c3_robot_cost_bc"]["passes"],
                "plausible_benefit": plausible, "matrix_ok": matrix_ok, "dev_test_runs_of_this_stage_before_decision": 0}
    # ---- conditional Robot-Cost PPO
    trained = checkpoint_paths(cfg, base)["ppo_robot_cost"]
    c6_ready = "c6_ppo_robot_cost" in tables and tables["c6_ppo_robot_cost"]["complete"]
    frozen = gate["decision"] == "defer" or (trained is not None and c6_ready)
    final = {**control_methods(cfg)}
    for selector, info in selected.items():
        if info["nonzero_weight_selected"]:
            final[info["method"]] = methods[info["method"]]
    audit = json.loads(AUDIT.read_text(encoding="utf-8")) if AUDIT.exists() else None
    c3_usable = bool(audit and audit["robot_cost_bc"]["usable"])
    if c3_usable:
        final["c3_robot_cost_bc"] = methods["c3_robot_cost_bc"]
    if gate["decision"] == "train" and trained is not None:
        final["c6_ppo_robot_cost"] = make(cfg, "ppo_robot_cost")
        if c6_ready:
            rows.append({**flat("c6_ppo_robot_cost", final["c6_ppo_robot_cost"], tables["c6_ppo_robot_cost"], conditions), "stage": "development_216"})
            screens["c6_ppo_robot_cost"] = {"control": "c4_ppo", **passes_screening(tables["c6_ppo_robot_cost"], tables["c4_ppo"], rule)}
    if screening["decisions"]["c7_cheapest"]["extended"]:
        final["c7_cheapest"] = methods["c7_cheapest"]
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen": bool(frozen), "config_sha256": text_sha(args.config),
              "pilot_screening_sha256": text_sha(SCREENING),
              "protocol": cfg["protocol"], "roles": cfg["roles"],
              "development": {"split": dev["split"], "starts": starts, "conditions": conditions,
                              "scenes_per_method": tables["c0_fixed"]["pooled"]["scheduled"],
                              "provenance_fingerprints": {f.name: json.loads((f / "provenance.json").read_text())["fingerprint"] for f in folders}},
              "selected_weights": selected, "relative_screening": screens, "reliability_reference": cfg["reliability_reference"],
              "cost_matrix": {"source": "planning only, training objects, T2-Table scenes", "scenes": matrix["scenes"],
                              "directed_pairs": len(matrix["pairs"]), "validation_on_development_moves": validation, "pairs": matrix["pairs"]},
              "ppo_training_gate": gate, "robot_cost_bc_usable": c3_usable,
              "checkpoints_sha256": {k: None if v is None else v["sha256"] for k, v in checkpoint_paths(cfg, base).items()},
              "c7_cheapest_promoted": bool(screening["decisions"]["c7_cheapest"]["extended"]),
              "methods": {n: c.to_dict() for n, c in final.items()}, "run_methods": list(final),
              "development_216": {n: {"pooled": tables[n]["pooled"], "by_condition": tables[n]["by_condition"], "meets_reference": tables[n]["meets_reference"]}
                                  for n in tables if tables[n]["complete"]},
              "evaluation": cfg["evaluation"], "budget": cfg["budget"], "bootstrap": cfg["bootstrap"]}
    s2.write_csv(RESULTS / "development_selection.csv", rows)
    MANIFEST_FILE.write_text(json.dumps(record, indent=1), encoding="utf-8")
    for r in rows:
        print(f"  {r['method']:18s} success {r['task_success']:.3f}  time {r['mean_motion_time_s']:.2f}s  views {r['mean_views']:.2f}  "
              f"fail {r['motion_failures']}  meets_reference={r['meets_reference']}  screening={screens.get(r['method'], {}).get('passes', '-')}")
    print("selected:", {k: (v["method"], v["move_weight"]) for k, v in selected.items()})
    print("matrix:", matrix["scenes"], "scenes,", len(matrix["pairs"]), "pairs, validation", {k: v for k, v in validation.items()})
    print("gate:", gate["decision"], "-", gate["reason"])
    print("frozen:", frozen, "run_methods:", list(final))
    return 0


def audit(args) -> int:
    """Provenance and compatibility of the PR #17 Robot-Cost BC checkpoint (CPU, no robot)."""
    import torch

    base = load_script("r2_robot_baselines")
    cfg = load_config(args.config)
    paths = checkpoint_paths(cfg, base)
    entry, reference = paths["robot_cost_bc"], paths["bc_move_only"]
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "PR #17 (feature/r2-cost-rsi), round1_cost_model__robot_time, seed 11",
              "path": cfg["selectors"]["robot_cost_bc"]["checkpoint"], "expected_sha256": entry["sha256"], "exists": Path(entry["path"]).exists()}
    checks = {}
    if record["exists"]:
        record["sha256"] = file_sha(entry["path"])
        checks["sha256_matches_config"] = record["sha256"] == entry["sha256"]
        new, old = (torch.load(p, map_location="cpu", weights_only=False) for p in (entry["path"], reference["path"]))

        def same_tensors(x: dict, y: dict) -> bool:
            return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)

        checks["same_parameter_names_and_shapes"] = ({k: tuple(v.shape) for k, v in new["model_state"].items()}
                                                     == {k: tuple(v.shape) for k, v in old["model_state"].items()})
        checks["weights_differ_from_original_bc"] = not same_tensors(new["model_state"], old["model_state"])
        for key in ("architecture", "variant", "belief_state", "hidden_dim", "action_names", "seed"):
            checks[f"same_{key}"] = new[key] == old[key]
        checks["same_embedding_normalization"] = bool(torch.equal(new["embedding_mean"], old["embedding_mean"])
                                                      and torch.equal(new["embedding_std"], old["embedding_std"]))
        # Same strict out-of-fold training feature bank (the two runs store its fingerprint under different keys);
        # the teacher that labelled it is what differs.
        checks["same_training_feature_bank"] = new["identity"].get("strict_bank") == old["identity"].get("bank_fingerprint")
        record["teacher"] = new["identity"].get("teacher")
        record["training_config"] = new["config"]
        record["original_bc_training_config_equal"] = new["config"] == old["config"]
        if args.reproduction is not None:
            # The file also stores the optimizer state and the training history, so the comparison is on the
            # deployed tensors (weights and normalization), not on the file hash.
            again = torch.load(args.reproduction, map_location="cpu", weights_only=False)
            record["reproduction_sha256"] = file_sha(args.reproduction)
            checks["reproduction_weights_bit_identical"] = bool(same_tensors(new["model_state"], again["model_state"])
                                                                and torch.equal(new["embedding_mean"], again["embedding_mean"])
                                                                and torch.equal(new["embedding_std"], again["embedding_std"]))
    record["checks"] = checks
    record["robot_cost_bc"] = {"usable": bool(record["exists"] and checks and all(v for v in checks.values()))}
    RESULTS.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("worker", "run", "screen", "select", "audit"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=STAGES, default="smoke")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--objects", nargs="*", default=None, help="limit to class names or instance-id suffixes (debugging)")
    parser.add_argument("--methods", nargs="*", default=None, help="limit to these method names (debugging)")
    parser.add_argument("--reproduction", type=Path, default=None, help="audit: a re-trained copy of the Robot-Cost BC checkpoint to compare")
    parser.add_argument("--worker-python", type=Path, default=Path(r"C:\Users\PC\miniconda3\python.exe"))
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
        return 0
    return {"run": run, "screen": screen, "select": select, "audit": audit}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
