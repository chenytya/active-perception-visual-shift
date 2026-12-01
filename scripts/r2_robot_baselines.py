"""R2 Phase 2 robot baseline validation: frozen v3 models driving the eye-in-hand Franka.

Five baselines (FRONT only, Random, Fixed sequence, Full BC seed 11, PPO-BC-NoSTOP seed 11)
run closed-loop episodes on the robot: RGB capture -> frozen ResNet18 -> view selection ->
collision-checked robot motion under PhysX -> next observation -> final classification.
Nothing is trained or modified; checkpoints and their SHA-256 come from the v3
``selection_frozen.json``; preprocessing, mean fusion, the confidence stop (entropy <= 0.7
after >= 2 views) and the four-view budget are the frozen v3 ones (``ObservedPolicyWorker``).

Objects: the 12 methodology-v3 ``dev_test`` instances (6 classes x 2, disjoint from every
training/selection role), scaled to the YCB mug's size so the Phase 1 view radius (0.351 m)
applies. Start orientations are the dataset's own starts 0-3 of each instance
(``make_capture_setup`` with seed 20261007 + index); the robot rotates the object by -yaw.

Stages share one output folder and skip finished episodes, so ``extended`` reuses ``pilot``:

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_robot_baselines.py run --stage smoke
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_robot_baselines.py run --stage pilot
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_robot_baselines.py run --stage extended
    python scripts/r2_robot_baselines.py report --publish-results docs/results/r2_phase2_baselines
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V3 = Path("D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020")
BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
MANIFEST = ROOT / "data" / "manifests" / "methodology_v3" / "frozen_assets_methodology_v3.json"
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
METHODS = ("front_only", "random", "fixed_sequence", "bc_full", "ppo_bc_nostop")
ACTIVE = METHODS[1:]
POLICY_SEED = 11
BASE_SEED = 20261007            # simulation.dataset_protocol.BASE_SEED: start i uses seed BASE_SEED + i
START_COUNT = 10                # dev_test starts per instance in the dataset
OBJECT_MAX_DIMENSION_M = 0.11699   # YCB mug size -> view radius 3.0 x 0.117 = 0.351 m (Phase 1 geometry)
STAGES = {"smoke": [0], "pilot": [0], "extended": [0, 1, 2, 3]}
DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase2_baselines"
DEFAULT_WORKER_PYTHON = Path(r"C:\Users\PC\miniconda3\python.exe")


def sha(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


CODE_FILES = (
    "scripts/r2_robot_baselines.py", "simulation/robot_arm/camera_pose.py", "simulation/robot_arm/kinematics.py",
    "simulation/robot_arm/motion_planner.py", "simulation/robot_arm/panda_env.py", "simulation/robot_arm/robot_views.py",
    "simulation/camera_views.py", "simulation/dataset_protocol.py", "integration/live_policy.py", "policy/actions.py",
    "policy/inference.py", "policy/offline.py", "policy/train_bc.py", "policy/train_ppo.py", "policy/ppo.py",
    "policy/behavioral_cloning.py", "evaluation/stop_diagnostics.py", "vision/inference.py", "vision/preprocessing.py",
    "vision/model.py", "vision/uncertainty.py", "configs/r2_robot_arm.yaml", "configs/r2_panda_collision_spheres.yaml",
)


def text_sha(data: bytes) -> str:
    """SHA-256 with line endings normalized, so a checkout's CRLF/LF setting does not change it."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def git_state() -> dict:
    """Commit and whether tracked files differ from it (informational; code identity is in the file hashes)."""
    try:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip()
        return {"commit": git_commit(), "tracked_files_modified": bool(dirty), "modified": dirty.splitlines()[:20]}
    except Exception:
        return {"commit": "unknown", "tracked_files_modified": None, "modified": []}


def build_provenance(read=None, model_hashes: dict | None = None) -> dict:
    """Everything that defines an episode's result. ``read(path) -> bytes`` defaults to the working tree."""
    read = read or (lambda path: (ROOT / path).read_bytes())
    if model_hashes is None:
        models = frozen_models()
        model_hashes = {"recognizer": sha(V3 / "recognizer" / "best.pt"), "calibration": sha(V3 / "recognizer" / "calibration.json"),
                        **{name: entry["sha256"] for name, entry in models.items()}}
    details = {"models_sha256": model_hashes,
               "protocol": {"methods": list(METHODS), "policy_seed": POLICY_SEED, "base_seed": BASE_SEED, "start_count": START_COUNT,
                            "object_max_dimension_m": OBJECT_MAX_DIMENSION_M, "entropy_threshold": 0.7000000000000001,
                            "max_views": 4, "min_views_before_confidence_stop": 2, "fusion": "mean",
                            "render": {"resolution": [512, 512], "anti_aliasing": 0, "auto_exposure": False}},
               "asset_manifest_sha256": text_sha(read("data/manifests/methodology_v3/frozen_assets_methodology_v3.json")),
               "files_sha256": {path: text_sha(read(path)) for path in CODE_FILES}}
    return {"fingerprint": hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(), "details": details}


def provenance_differences(old: dict, new: dict) -> list[str]:
    out = []

    def walk(a, b, prefix):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                walk(a.get(key), b.get(key), f"{prefix}.{key}" if prefix else key)
        elif a != b:
            out.append(prefix)

    walk(old["details"], new["details"], "")
    return out


def check_resume(out: Path, provenance: dict) -> None:
    """Refuse to add episodes to an output folder produced by different models, settings, seeds or code."""
    record = out / "provenance.json"
    episodes = list((out / "episodes").glob("*/start_*/*/episode.json")) if (out / "episodes").exists() else []
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["fingerprint"] != provenance["fingerprint"]:
            raise SystemExit("Refusing to resume: this output folder was produced by a different experiment definition.\n"
                             f"  differing: {provenance_differences(saved, provenance)}\n  use a new --output folder.")
        for path in episodes:
            fingerprint = json.loads(path.read_text(encoding="utf-8")).get("provenance_fingerprint")
            if fingerprint is not None and fingerprint != provenance["fingerprint"]:
                raise SystemExit(f"Refusing to resume: {path} has a different provenance fingerprint")
    elif episodes:
        raise SystemExit("Refusing to resume: the output folder has episodes but no provenance.json, so their models, "
                         "seeds and code cannot be checked. Use a new --output folder.")
    else:
        write_json(record, {**provenance, "git": git_state(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})


def frozen_models() -> dict:
    models = json.loads((V3 / "benchmark" / "selection_frozen.json").read_text())["models"]
    return {"bc_full": models[f"bc_full:{POLICY_SEED}"], "ppo_bc_nostop": models[f"ppo_bc_nostop:{POLICY_SEED}"]}


def random_scene_seed(instance_id: str, start_index: int) -> int:
    """Same per-scene seed as the v3 benchmark (evaluation.robustness.random_scene_seed, policy seed 11)."""
    scene = f"{POLICY_SEED}:{instance_id}:{start_index}:{BASE_SEED + start_index}"
    return int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], "little")


def dev_test_objects() -> list[dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items = sorted((i for i in manifest["instances"] if i["split"] == "dev_test"),
                   key=lambda i: (CLASS_NAMES.index(i["class_name"]), i["instance_id"]))
    counts = Counter(i["class_name"] for i in items)
    if len(items) != 12 or set(counts.values()) != {2}:
        raise ValueError("Expected 2 dev_test instances per class")
    return items


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")


# --------------------------------------------------------------------------- CPU worker (recognizer + policies)

def worker(args) -> None:
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch

        torch.set_num_threads(4)
        from evaluation.stop_diagnostics import AlwaysStopPolicy
        from integration.live_policy import ObservedPolicyWorker
        from policy.offline import FixedSequencePolicy, RandomPolicy
        from policy.train_bc import LearnedBCPolicy
        from policy.train_ppo import LearnedPPOPolicy
        from vision.inference import ResNet18Recognizer

        models = frozen_models()
        for entry in models.values():
            if sha(entry["path"]) != entry["sha256"]:
                raise RuntimeError("Frozen checkpoint changed")
        recognizer = ResNet18Recognizer(V3 / "recognizer" / "best.pt", device="cpu",
                                        calibration_path=V3 / "recognizer" / "calibration.json")
        fixed = {"front_only": AlwaysStopPolicy(), "fixed_sequence": FixedSequencePolicy(),
                 "bc_full": LearnedBCPolicy(models["bc_full"]["path"]), "ppo_bc_nostop": LearnedPPOPolicy(models["ppo_bc_nostop"]["path"])}
        engine = ObservedPolicyWorker(recognizer, fixed["front_only"])
    print(json.dumps({"ready": True, "temperature": recognizer.temperature, "entropy_threshold": engine.threshold,
                      "max_views": engine.max_views, "min_views": engine.rule.minimum_views}), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request.get("operation") == "configure":
                    method = request["method"]
                    engine.policy = RandomPolicy(int(request["random_seed"])) if method == "random" else fixed[method]
                    engine.recognizer.reset()
                    response = {"configured": method}
                else:
                    started = time.perf_counter()
                    response = engine.handle(request)
                    response["inference_wall_s"] = time.perf_counter() - started   # image load + ResNet18 + policy
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = {"error": traceback.format_exc()}
        print(json.dumps(response, allow_nan=False), file=protocol, flush=True)


# --------------------------------------------------------------------------- Isaac Sim driver

def recover_to_front(robot) -> None:
    """Reset the arm to FRONT by teleport (outside any episode) after a failed or unknown robot state."""
    robot.env.teleport(robot.q_views["FRONT"], settle_steps=120)
    robot.current_view_id = "FRONT"


def run_episode(robot, bridge, directory: Path, method: str, meta: dict) -> dict:
    """One closed-loop episode. A failed, colliding or erroring move ends the episode at once
    (``termination_reason = "motion_failure"``); no further image is captured or classified."""
    from PIL import Image

    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    if robot.current_view_id != "FRONT":
        robot.phase = "reposition"
        try:
            if not robot.move_to("FRONT")["success"]:
                recover_to_front(robot)
        except Exception:
            recover_to_front(robot)
    robot.phase = "episode"
    directory.mkdir(parents=True, exist_ok=True)
    bridge.request({"operation": "configure", "method": method,
                    "random_seed": random_scene_seed(meta["instance_id"], meta["start_index"])})
    planner = CameraViewPlanner()
    planner.reset()
    task_started = time.perf_counter()
    steps, reason, failure = [], None, None
    while True:
        view = planner.current_view_id
        started = time.perf_counter()
        image = robot.env.capture_rgb()
        render_wall = time.perf_counter() - started
        path = directory / f"{len(steps):02d}_{view.lower()}.png"
        Image.fromarray(image).save(path)
        started = time.perf_counter()
        result = bridge.request({"operation": "observe", "image_path": str(path.resolve()),
                                 "current_view": list(planner.current_view), "history_mask": list(planner.history_mask),
                                 "legal_action_mask": [bool(v) for v in planner.legal_action_mask]})
        request_wall = time.perf_counter() - started
        camera_error = robot.camera_pose_error(view)
        step = {"index": len(steps), "view_id": view, "image": path.name, "probabilities": result["probabilities"],
                "prediction": result["prediction"], "confidence": float(max(result["probabilities"])), "entropy": result["entropy"],
                "action": result["action"], "termination_reason": result["termination_reason"],
                "render_wall_s": render_wall, "inference_wall_s": result["inference_wall_s"], "request_wall_s": request_wall,
                "camera_position_error_m": camera_error[0], "camera_orientation_error_deg": camera_error[1], "move": None}
        steps.append(step)
        if result["termination_reason"]:
            reason = result["termination_reason"]
            break
        action = Action(result["action"])
        try:
            move = robot.move_to(action.value)
        except Exception as error:   # planning or execution error
            failure = {"kind": getattr(error, "kind", "execution_error"), "message": f"{type(error).__name__}: {error}"}
            step["move"] = {"source": view, "target": action.value, "success": False, "failure_reasons": [failure["kind"]],
                            "error": failure["message"]}
            reason = "motion_failure"
            break
        step["move"] = move
        if not move["success"]:      # contact, joint limit, pose error or failure to settle
            failure = {"kind": "+".join(move["failure_reasons"]), "message": "move executed but failed its checks"}
            reason = "motion_failure"
            break
        planner.step(action)         # the view counts as visited only after the robot has reached it
    task_wall = time.perf_counter() - task_started
    episode = summarize_episode(meta, method, steps, reason, failure, task_wall)
    write_json(directory / "episode.json", episode)
    if failure is not None:
        recover_to_front(robot)
    return episode


def summarize_episode(meta: dict, method: str, steps: list[dict], reason: str, failure: dict | None, task_wall: float) -> dict:
    moves = [s["move"] for s in steps if s["move"] and "planned_duration_s" in s["move"]]
    final = steps[-1]
    total = lambda key: float(sum(m.get(key, 0.0) for m in moves))   # noqa: E731
    failed = failure is not None
    belief_correct = bool(final["prediction"] == meta["class_index"])
    episode = {**meta, "method": method, "views": [s["view_id"] for s in steps], "num_views": len(steps),
               "status": "failed" if failed else "completed",
               "prediction": final["prediction"], "predicted_class": CLASS_NAMES[final["prediction"]],
               # A failed episode never counts as correct; its last belief is kept separately.
               "correct": bool(belief_correct and not failed), "belief_correct_at_end": belief_correct,
               "final_confidence": final["confidence"],
               "final_entropy": final["entropy"], "unresolved": bool(final["entropy"] > 0.7000000000000001),
               "termination_reason": reason, "robot_moves": len(moves),
               "motion_success": bool(not failed and all(m["success"] for m in moves)),
               "motion_failure": None if not failed else failure["kind"],
               "motion_failure_message": None if not failed else failure["message"],
               "physx_contacts": int(sum(m.get("physx_robot_scene_contacts", 0) for m in moves)),
               "planned_motion_time_s": total("planned_duration_s"), "robot_sim_time_s": total("sim_execution_time_s"),
               "joint_path_length_rad": total("joint_path_length_rad"), "camera_path_length_m": total("camera_path_length_m"),
               "planning_wall_s": total("planning_wall_s"), "execution_wall_s": total("execution_wall_s"),
               "inference_wall_s": float(sum(s["inference_wall_s"] for s in steps)),
               "request_wall_s": float(sum(s["request_wall_s"] for s in steps)),
               "render_wall_s": float(sum(s["render_wall_s"] for s in steps)), "task_wall_s": task_wall,
               "max_camera_position_error_m": max(s["camera_position_error_m"] for s in steps), "steps": steps}
    episode["compute_wall_s"] = episode["planning_wall_s"] + episode["inference_wall_s"]
    # Estimate for a real system: simulated robot motion plus measured planning and inference compute.
    # It mixes simulated and wall-clock seconds and excludes rendering, which a real camera does not need.
    episode["estimated_task_time_s"] = episode["robot_sim_time_s"] + episode["compute_wall_s"]
    return episode


def drive(args) -> None:
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    starts = STAGES[args.stage]
    methods = list(METHODS)
    if args.stage == "smoke":
        objects = [None]
    else:
        objects = dev_test_objects()
        if args.objects:
            objects = [o for o in objects if any(o["instance_id"].endswith(k) or o["class_name"] == k for k in args.objects)]
    provenance = build_provenance()
    check_resume(out, provenance)     # before Isaac Sim starts: fail fast, write nothing
    git = git_state()
    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]
    app = SimulationApp({"headless": True, "anti_aliasing": 0})   # dataset render settings
    bridge = robot = log = None
    try:
        import carb.settings

        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        from integration.live_policy import JsonWorkerBridge
        from simulation.dataset_protocol import make_capture_setup
        from simulation.robot_arm.motion_planner import obstacle_to_dict
        from simulation.robot_arm.panda_env import PandaSixViewEnv, load_scene_config
        from simulation.robot_arm.robot_views import RobotViewEnvironment

        models = frozen_models()
        manifest = {"git_commit": git["commit"], "git_tracked_files_modified": git["tracked_files_modified"],
                    "provenance_fingerprint": provenance["fingerprint"], "stage": args.stage, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "methods": methods, "policy_seed": POLICY_SEED, "base_seed": BASE_SEED, "start_indices": starts,
                    "object_max_dimension_m": OBJECT_MAX_DIMENSION_M,
                    "recognizer": {"path": str(V3 / "recognizer" / "best.pt"), "sha256": sha(V3 / "recognizer" / "best.pt"),
                                   "calibration_sha256": sha(V3 / "recognizer" / "calibration.json")},
                    "policies": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in models.items()},
                    "scene_config_sha256": sha(ROOT / "configs" / "r2_robot_arm.yaml"),
                    "asset_manifest_sha256": sha(MANIFEST), "isaac_sim": "6.1.0",
                    "render": {"resolution": [512, 512], "anti_aliasing": 0, "auto_exposure": False}}
        log = open(out / f"worker_{args.stage}.log", "w", encoding="utf-8")
        bridge = JsonWorkerBridge([str(args.worker_python), str(Path(__file__).resolve()), "worker"], log)
        config = replace(load_scene_config(), camera_resolution_hw=(512, 512))
        done = 0
        for item in objects:
            if item is None:
                meta0 = {"instance_id": "ycb_025_mug", "class_name": "mug", "class_index": 0, "stage_object": "smoke"}
                spec = None
            else:
                usd = BUNDLE / item["asset_path"]
                if sha(usd) != item["usd_sha256"]:
                    raise RuntimeError(f"USD checksum changed: {item['instance_id']}")
                meta0 = {"instance_id": item["instance_id"], "class_name": item["class_name"],
                         "class_index": CLASS_NAMES.index(item["class_name"]), "stage_object": "dev_test"}
                spec = {"usd_path": usd.as_posix(), "rotation_xyz_deg": tuple(item["pose_euler_xyz_deg"]),
                        "max_dimension_m": OBJECT_MAX_DIMENSION_M}
            todo = [(s, m) for s in starts for m in methods
                    if not (out / "episodes" / meta0["instance_id"] / f"start_{s:02d}" / m / "episode.json").exists()]
            done += len(starts) * len(methods) - len(todo)   # reused episodes (provenance already checked)
            if not todo:
                continue
            object_record = {**meta0, "reachable": False}
            try:
                robot = RobotViewEnvironment(PandaSixViewEnv(app, config, object_spec=spec), config)
                env = robot.env
                size = env.reference_bounds[1] - env.reference_bounds[0]
                object_record.update(
                    reachable=True, usd=env.mug_usd, object_scale=env.object_scale, size_m=size.tolist(),
                    view_center_m=robot.center.tolist(), view_radius_m=robot.radius,
                    radial_extent_m=env.object_radial_extent, obstacles=[obstacle_to_dict(o) for o in robot.obstacles],
                    view_ik=robot.ik_report,
                    min_view_clearance_m=min(v["min_world_clearance_m"] for v in robot.ik_report.values()))
                env.teleport(robot.q_views["FRONT"], settle_steps=120)
                robot.current_view_id = "FRONT"
            except Exception as error:
                object_record["error"] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
            write_json(out / "objects" / f"{meta0['instance_id']}.json", object_record)
            print(f"[object] {meta0['class_name']:7s} {meta0['instance_id'][-8:]} reachable={object_record['reachable']} "
                  f"size={np.round(object_record.get('size_m', [0, 0, 0]), 3).tolist()} "
                  f"clearance={object_record.get('min_view_clearance_m', float('nan')):.3f}", flush=True)
            if object_record["reachable"]:
                for start in starts:
                    setup = make_capture_setup(meta0["instance_id"], BASE_SEED + start, "iid_normal", start_index=start, start_count=START_COUNT)
                    pending = [m for s, m in todo if s == start]
                    if not pending:
                        continue
                    robot.phase = "reposition"
                    robot.set_mug_yaw(-setup.start_yaw_degrees)
                    for method in pending:
                        meta = {**meta0, "start_index": start, "start_yaw_deg": setup.start_yaw_degrees,
                                "object_yaw_deg": -setup.start_yaw_degrees, "git_commit": git["commit"],
                                "git_tracked_files_modified": git["tracked_files_modified"],
                                "provenance_fingerprint": provenance["fingerprint"],
                                "group_id": f"{meta0['instance_id']}_start_{start:03d}_iid_normal"}
                        directory = out / "episodes" / meta0["instance_id"] / f"start_{start:02d}" / method
                        episode = run_episode(robot, bridge, directory, method, meta)
                        done += 1
                        print(f"[{done:3d}] {meta0['class_name']:7s} {meta0['instance_id'][-6:]} s{start} {method:14s} "
                              f"{'-'.join(episode['views']):30s} pred {episode['predicted_class']:7s} ok={int(episode['correct'])} "
                              f"{episode['termination_reason']:20s} sim {episode['robot_sim_time_s']:.2f}s "
                              f"motion_ok={int(episode['motion_success'])}"
                              + (f" FAILED: {episode['motion_failure']}" if episode["status"] == "failed" else ""), flush=True)
                write_json(out / "objects" / f"{meta0['instance_id']}_moves_{args.stage}.json", robot.moves)
            if robot is not None:
                robot.close()
                robot = None
                app.update()
        write_json(out / f"run_manifest_{args.stage}.json", manifest)
        print(f"STAGE {args.stage} DONE episodes available: {done}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        for resource in (bridge, robot):
            try:
                if resource is not None:
                    resource.close()
            except Exception:
                traceback.print_exc()
        if log is not None:
            log.close()
        app.close()


# --------------------------------------------------------------------------- report (CPU)

EPISODE_COLUMNS = ("scope", "class_name", "instance_id", "start_index", "method", "views", "num_views", "predicted_class",
                   "correct", "final_confidence", "final_entropy", "termination_reason", "robot_moves", "motion_success",
                   "physx_contacts", "planned_motion_time_s", "robot_sim_time_s", "joint_path_length_rad", "planning_wall_s",
                   "inference_wall_s", "render_wall_s", "execution_wall_s", "estimated_task_time_s", "task_wall_s",
                   "max_camera_position_error_m", "status", "motion_failure")


def load_episodes(out: Path) -> list[dict]:
    episodes = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "episodes").glob("*/start_*/*/episode.json"))]
    for e in episodes:
        e["scope"] = "smoke" if e["stage_object"] == "smoke" else "pilot" if e["start_index"] == 0 else "extended_only"
    return episodes


def aggregate(group: list[dict]) -> dict:
    mean = lambda key: float(np.mean([e[key] for e in group]))   # noqa: E731
    moves = sum(e["robot_moves"] for e in group)
    # Episodes logged before the timing fields were renamed carry the same quantity as task_completion_time_s.
    estimated = [e.get("estimated_task_time_s", e.get("task_completion_time_s")) for e in group]
    return {"episodes": len(group), "accuracy": mean("correct"), "mean_views": mean("num_views"),
            "planned_motion_time_s": mean("planned_motion_time_s"), "robot_sim_time_s": mean("robot_sim_time_s"),
            "joint_path_length_rad": mean("joint_path_length_rad"),
            "planning_wall_s": mean("planning_wall_s"), "inference_wall_s": mean("inference_wall_s"),
            "render_wall_s": mean("render_wall_s"), "execution_wall_s": mean("execution_wall_s"), "task_wall_s": mean("task_wall_s"),
            "estimated_task_time_s": float(np.mean(estimated)),
            "sim_time_per_move_s": float(sum(e["robot_sim_time_s"] for e in group) / moves) if moves else 0.0,
            "motion_success_rate": mean("motion_success"),
            "failed_episodes": int(sum(e.get("status", "completed") == "failed" for e in group)),
            "physx_contacts": int(sum(e["physx_contacts"] for e in group)),
            "final_entropy": mean("final_entropy"), "unresolved_share": mean("unresolved"),
            "terminations": json.dumps(dict(sorted(Counter(e["termination_reason"] for e in group).items())))}


def offline_reference(episodes: list[dict]) -> list[dict]:
    """The frozen v3 benchmark's own episodes for the same objects, starts and methods (free camera, dataset renders)."""
    wanted = {(e["instance_id"], e["start_index"]) for e in episodes if e["stage_object"] == "dev_test"}
    seeds = {"front_only": 0, "fixed_sequence": 0, "random": POLICY_SEED, "bc_full": POLICY_SEED, "ppo_bc_nostop": POLICY_SEED}
    rows = defaultdict(list)
    with open(V3 / "benchmark" / "episodes.jsonl", encoding="utf-8") as handle:
        for line in handle:
            e = json.loads(line)
            if (e["split"] == "test" and e["condition"] == "iid_normal" and e["method"] in seeds
                    and e["policy_seed"] == seeds[e["method"]] and (e["instance_id"], e["start_index"]) in wanted):
                rows[e["method"]].append({"instance_id": e["instance_id"], "start_index": e["start_index"],
                                          "correct": e["prediction"] == e["class_index"], "num_views": e["num_views"],
                                          "views": [t["view_id"] for t in e["trace"]], "final_entropy": e["final_uncertainty"]})
    return rows


def report(args) -> None:
    out = args.output
    episodes = load_episodes(out)
    if not episodes:
        raise SystemExit("No episodes found")
    objects = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "objects").glob("*.json")) if "_moves_" not in p.name]
    multi = [e for e in episodes if e["stage_object"] == "dev_test"]
    scopes = {"smoke_mug": [e for e in episodes if e["scope"] == "smoke"],
              "pilot": [e for e in multi if e["start_index"] == 0], "extended": multi}
    summary = []
    for scope, group in scopes.items():
        for method in METHODS:
            sel = [e for e in group if e["method"] == method]
            if sel:
                summary.append({"scope": scope, "method": method, **aggregate(sel)})
    per_class = []
    for name in CLASS_NAMES:
        for method in METHODS:
            sel = [e for e in multi if e["class_name"] == name and e["method"] == method]
            if sel:
                per_class.append({"class_name": name, "method": method, "episodes": len(sel),
                                  "accuracy": float(np.mean([e["correct"] for e in sel])),
                                  "mean_views": float(np.mean([e["num_views"] for e in sel])),
                                  "robot_sim_time_s": float(np.mean([e["robot_sim_time_s"] for e in sel])),
                                  "top_wrong": Counter(e["predicted_class"] for e in sel if not e["correct"]).most_common(1)[0][0]
                                  if any(not e["correct"] for e in sel) else ""})
    # Offline (free camera, dataset renders) vs robot, paired on object, start and method.
    reference = offline_reference(multi)
    paired = []
    for method in METHODS:
        robot_by = {(e["instance_id"], e["start_index"]): e for e in multi if e["method"] == method}
        ref = [r for r in reference.get(method, []) if (r["instance_id"], r["start_index"]) in robot_by]
        if ref:
            mine = [robot_by[(r["instance_id"], r["start_index"])] for r in ref]
            paired.append({"method": method, "pairs": len(ref), "offline_accuracy": float(np.mean([r["correct"] for r in ref])),
                           "robot_accuracy": float(np.mean([e["correct"] for e in mine])),
                           "offline_views": float(np.mean([r["num_views"] for r in ref])),
                           "robot_views": float(np.mean([e["num_views"] for e in mine])),
                           "offline_final_entropy": float(np.mean([r["final_entropy"] for r in ref])),
                           "robot_final_entropy": float(np.mean([e["final_entropy"] for e in mine])),
                           "same_view_sequence_share": float(np.mean([r["views"] == e["views"] for r, e in zip(ref, mine)])),
                           "both_correct": int(sum(r["correct"] and e["correct"] for r, e in zip(ref, mine))),
                           "offline_only_correct": int(sum(r["correct"] and not e["correct"] for r, e in zip(ref, mine))),
                           "robot_only_correct": int(sum(e["correct"] and not r["correct"] for r, e in zip(ref, mine)))})
    # Failure and inefficiency analysis.
    failures = [{"class_name": e["class_name"], "instance_id": e["instance_id"], "start_index": e["start_index"], "method": e["method"],
                 "views": "-".join(e["views"]), "predicted_class": e["predicted_class"], "final_confidence": e["final_confidence"],
                 "final_entropy": e["final_entropy"], "p_true": e["steps"][-1]["probabilities"][e["class_index"]],
                 "front_prediction": CLASS_NAMES[e["steps"][0]["prediction"]],
                 "ever_correct": any(s["prediction"] == e["class_index"] for s in e["steps"]),
                 "termination_reason": e["termination_reason"]} for e in multi if not e["correct"]]
    front = {(e["instance_id"], e["start_index"]): e for e in multi if e["method"] == "front_only"}
    efficiency = []
    for method in ACTIVE:
        sel = [e for e in multi if e["method"] == method]
        if not sel:
            continue
        moves = [s["move"] for e in sel for s in e["steps"] if s["move"] and "sim_execution_time_s" in s["move"]]
        # Retrospective: moves made after the fused prediction had reached its final value. Known only once the
        # episode is over; such a move may still have been needed to confirm the belief or to trigger a stop.
        stable_moves = stable_time = 0
        flips_good = flips_bad = 0
        for e in sel:
            preds = [s["prediction"] for s in e["steps"]]
            first_stable = next(i for i in range(len(preds)) if all(p == preds[-1] for p in preds[i:]))
            for s in e["steps"][first_stable:]:
                if s["move"] and "sim_execution_time_s" in s["move"]:
                    stable_moves += 1
                    stable_time += s["move"]["sim_execution_time_s"]
            f = front.get((e["instance_id"], e["start_index"]))
            if f is not None:
                flips_good += int(e["correct"] and not f["correct"])
                flips_bad += int(f["correct"] and not e["correct"])
        usage = Counter(f"{m['source']}->{m['target']}" for m in moves)
        efficiency.append({"method": method, "episodes": len(sel), "moves": len(moves),
                           "moves_after_prediction_stable": stable_moves,
                           "share_of_moves_after_prediction_stable": stable_moves / len(moves) if moves else 0.0,
                           "sim_time_after_prediction_stable_s": stable_time,
                           "share_of_sim_time_after_prediction_stable": stable_time / sum(m["sim_execution_time_s"] for m in moves) if moves else 0.0,
                           "corrected_vs_front_only": flips_good, "broken_vs_front_only": flips_bad,
                           "moves_over_4s": int(sum(m["sim_execution_time_s"] > 4.0 for m in moves)),
                           "rrt_moves": int(sum(m["plan_method"] == "rrt_connect" for m in moves)),
                           "top_moves": json.dumps(usage.most_common(4))})
    all_moves = [s["move"] for e in episodes for s in e["steps"] if s["move"]]
    executed = [m for m in all_moves if "sim_execution_time_s" in m]
    execution = {"episodes": len(episodes), "episode_moves": len(all_moves), "failed_plans": int(sum("error" in m for m in all_moves)),
                 "moves_with_contact_or_collision": int(sum(not m["success"] for m in executed)),
                 "physx_contacts": int(sum(m["physx_robot_scene_contacts"] for m in executed)),
                 "joint_limit_violations": int(sum(not m["within_joint_limits"] for m in executed)),
                 "max_final_camera_position_error_m": max((m["final_camera_position_error_m"] for m in executed), default=0.0),
                 "max_tracking_error_rad": max((m.get("sim_max_tracking_error_rad", 0.0) for m in executed), default=0.0),
                 "min_planned_clearance_m": min((m["planned_min_world_clearance_m"] for m in executed if m.get("moved")), default=None),
                 "rrt_share": float(np.mean([m["plan_method"] == "rrt_connect" for m in executed if m.get("moved")])) if executed else 0.0,
                 "objects_validated": len([o for o in objects if o.get("stage_object") == "dev_test"]),
                 "objects_reachable": int(sum(o["reachable"] for o in objects if o.get("stage_object") == "dev_test")),
                 "ik_fallbacks": int(sum(v["source"].startswith("global") for o in objects if o["reachable"] for v in o["view_ik"].values()))}
    expected = {"smoke_mug": 5, "pilot": 12 * 5, "extended": 12 * 4 * 5}
    completeness = {scope: {"episodes": len(group), "expected": expected[scope],
                            "active_policy_episodes": len([e for e in group if e["method"] in ACTIVE])} for scope, group in scopes.items()}
    result = {"completeness": completeness, "execution": execution, "paired_offline_vs_robot": paired,
              "manifests": {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("run_manifest_*.json"))}}
    write_json(out / "report.json", result)

    def write_csv(name, rows, columns=None):
        if not rows:
            return
        columns = columns or list(rows[0])
        with open(out / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (f"{v:.5g}" if isinstance(v, float) else "-".join(v) if isinstance(v, list) else v)
                                 for k, v in row.items() if k in columns})

    write_csv("policy_summary.csv", summary)
    write_csv("per_class.csv", per_class)
    write_csv("paired_offline_vs_robot.csv", paired)
    write_csv("recognition_failures.csv", failures)
    write_csv("efficiency.csv", efficiency)
    write_csv("episodes.csv", episodes, EPISODE_COLUMNS)
    write_csv("objects.csv", [{"class_name": o["class_name"], "instance_id": o["instance_id"], "reachable": o["reachable"],
                               "object_scale": o.get("object_scale"), "size_x_m": o.get("size_m", [None] * 3)[0],
                               "size_y_m": o.get("size_m", [None] * 3)[1], "size_z_m": o.get("size_m", [None] * 3)[2],
                               "radial_extent_m": o.get("radial_extent_m"), "view_radius_m": o.get("view_radius_m"),
                               "min_view_clearance_m": o.get("min_view_clearance_m"),
                               "max_ik_position_error_m": max((v["position_error_m"] for v in o.get("view_ik", {}).values()), default=None),
                               "ik_sources": "; ".join(sorted({v["source"].split(" ")[0] for v in o.get("view_ik", {}).values()})),
                               "error": o.get("error", "")} for o in objects])
    print(json.dumps(completeness))
    for row in summary:
        print(f"{row['scope']:10s} {row['method']:14s} n={row['episodes']:3d} acc {row['accuracy']:.3f} views {row['mean_views']:.2f} "
              f"sim {row['robot_sim_time_s']:.2f}s est {row['estimated_task_time_s']:.2f}s joint {row['joint_path_length_rad']:.2f} "
              f"motion_ok {row['motion_success_rate']:.2f} {row['terminations']}")
    print("execution", json.dumps(execution))
    for row in paired:
        print("paired", json.dumps(row))
    for row in efficiency:
        print("efficiency", json.dumps(row))
    if args.publish_results:
        import shutil

        args.publish_results.mkdir(parents=True, exist_ok=True)
        for name in ("report.json", "policy_summary.csv", "per_class.csv", "paired_offline_vs_robot.csv", "recognition_failures.csv",
                     "efficiency.csv", "episodes.csv", "objects.csv"):
            if (out / name).exists():
                shutil.copy(out / name, args.publish_results / name)


# --------------------------------------------------------------------------- verification of existing logs (CPU)

def backfill_provenance(args) -> None:
    """Write provenance.json for an output folder created before provenance records existed.

    The code identity is taken from ``--commit`` (the commit that holds the code the runs used); the model
    hashes come from the run manifests and are checked against the files on disk. Episodes are not modified.
    """
    out = args.output
    if (out / "provenance.json").exists():
        raise SystemExit("provenance.json already exists")
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("run_manifest_*.json"))]
    if not manifests:
        raise SystemExit("No run manifests to backfill from")
    hashes = [{"recognizer": m["recognizer"]["sha256"], "calibration": m["recognizer"]["calibration_sha256"],
               **{k: v["sha256"] for k, v in m["policies"].items()}} for m in manifests]
    if any(h != hashes[0] for h in hashes):
        raise SystemExit("Run manifests disagree on model hashes")
    current = build_provenance()["details"]["models_sha256"]
    if current != hashes[0]:
        raise SystemExit("Model files on disk differ from the hashes recorded by the runs")
    read = lambda path: subprocess.check_output(["git", "show", f"{args.commit}:{path}"], cwd=ROOT)   # noqa: E731
    provenance = build_provenance(read, hashes[0])
    write_json(out / "provenance.json", {
        **provenance, "backfilled": True, "code_commit": args.commit,
        "git_commit_recorded_by_runs": sorted({m["git_commit"] for m in manifests}),
        "note": "Backfilled after the runs. The runs recorded their parent commit because the code was uncommitted "
                "when they ran; the run-time working tree was committed as code_commit (the report stage's CSV "
                "writer was fixed between the runs and that commit; the episode code path was not edited). This "
                "identity rests on the session record and cannot be re-derived from the logs.",
        "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"provenance.json written: fingerprint {provenance['fingerprint'][:16]} from code at {args.commit}")


def recompute_summary(episodes: list[dict]) -> dict:
    """Plain recomputation of the headline metrics from raw episode logs (independent of ``aggregate``)."""
    table = {}
    multi = [e for e in episodes if e["stage_object"] == "dev_test"]
    scopes = {"smoke_mug": [e for e in episodes if e["stage_object"] == "smoke"],
              "pilot": [e for e in multi if e["start_index"] == 0], "extended": multi}
    for scope, group in scopes.items():
        for method in METHODS:
            rows = [e for e in group if e["method"] == method]
            if not rows:
                continue
            n = len(rows)
            sim = joint = views = correct = ok = 0.0
            reasons = Counter()
            for e in rows:
                steps = e["steps"]
                moves = [s["move"] for s in steps if s["move"] is not None]
                views += len(steps)
                correct += int(steps[-1]["prediction"] == e["class_index"] and e.get("status", "completed") != "failed")
                sim += sum(m.get("sim_execution_time_s", 0.0) for m in moves)
                joint += sum(m.get("joint_path_length_rad", 0.0) for m in moves)
                ok += int(all(m.get("success", False) for m in moves))
                reasons[e["termination_reason"]] += 1
            table[(scope, method)] = {"episodes": n, "accuracy": correct / n, "mean_views": views / n, "robot_sim_time_s": sim / n,
                                      "joint_path_length_rad": joint / n, "motion_success_rate": ok / n,
                                      "terminations": dict(sorted(reasons.items()))}
    return table


def expected_termination(steps: list[dict]) -> str | None:
    """The v3 rule applied to logged values only: budget first, then confidence (>= 2 views), then policy STOP."""
    last = steps[-1]
    if len(steps) >= 4:
        return "budget_exhausted"
    if len(steps) >= 2 and last["entropy"] <= 0.7000000000000001:
        return "confidence_threshold"
    return "policy_stop" if last["action"] == "STOP" else None


def check_episode_structure(e: dict) -> list[str]:
    """Bookkeeping checks that need only the episode log."""
    problems = []
    steps = e["steps"]
    views = [s["view_id"] for s in steps]
    failed = e.get("status", "completed") == "failed"
    if views[0] != "FRONT" or len(set(views)) != len(views) or not 1 <= len(views) <= 4:
        problems.append(f"invalid view sequence {views}")
    if views != e["views"] or e["num_views"] != len(views):
        problems.append("episode summary views differ from the steps")
    if e["prediction"] != steps[-1]["prediction"] or e["correct"] != (steps[-1]["prediction"] == e["class_index"] and not failed):
        problems.append("final prediction or correctness differs from the last step")
    moves = [s["move"] for s in steps if s["move"] is not None]
    for name, key in (("robot_sim_time_s", "sim_execution_time_s"), ("planned_motion_time_s", "planned_duration_s"),
                      ("joint_path_length_rad", "joint_path_length_rad"), ("planning_wall_s", "planning_wall_s")):
        if abs(e[name] - sum(m.get(key, 0.0) for m in moves)) > 1e-9:
            problems.append(f"{name} differs from the sum over moves")
    for s, nxt in zip(steps[:-1], steps[1:]):
        m = s["move"]
        if m is None or m["source"] != s["view_id"] or m["target"] != s["action"] or nxt["view_id"] != s["action"]:
            problems.append(f"move/action/next-view chain broken at step {s['index']}")
        elif not m.get("success", False):
            problems.append(f"episode continued after a failed move at step {s['index']}")
    if failed:
        if e["termination_reason"] != "motion_failure" or e["motion_success"] or steps[-1]["move"] is None:
            problems.append("failed episode is not logged as a motion failure")
    else:
        if steps[-1]["move"] is not None:
            problems.append("last step has a move but the episode is not marked failed")
        if e["termination_reason"] != expected_termination(steps):
            problems.append(f"termination {e['termination_reason']} but the logged values imply {expected_termination(steps)}")
        if e["motion_success"] != all(m.get("success", False) for m in moves):
            problems.append("motion_success differs from the move records")
    for s in steps[:-1]:
        if s["termination_reason"] is not None or (s["index"] + 1 >= 2 and s["entropy"] <= 0.7000000000000001):
            problems.append(f"episode continued past a stop condition at step {s['index']}")
    return problems


def verify(args) -> None:
    """Check the existing per-episode logs and replay every episode from its saved images with the frozen models."""
    from PIL import Image

    from evaluation.stop_diagnostics import AlwaysStopPolicy
    from integration.live_policy import ObservedPolicyWorker
    from policy.actions import Action
    from policy.offline import FixedSequencePolicy, RandomPolicy
    from policy.train_bc import LearnedBCPolicy
    from policy.train_ppo import LearnedPPOPolicy
    from simulation.camera_views import CameraViewPlanner
    from vision.inference import ResNet18Recognizer

    out = args.output
    paths = sorted((out / "episodes").glob("*/start_*/*/episode.json"))
    models = frozen_models()
    recognizer = ResNet18Recognizer(V3 / "recognizer" / "best.pt", device="cpu", calibration_path=V3 / "recognizer" / "calibration.json")
    fixed = {"front_only": AlwaysStopPolicy(), "fixed_sequence": FixedSequencePolicy(),
             "bc_full": LearnedBCPolicy(models["bc_full"]["path"]), "ppo_bc_nostop": LearnedPPOPolicy(models["ppo_bc_nostop"]["path"])}
    engine = ObservedPolicyWorker(recognizer, fixed["front_only"])
    problems, episodes, checksums = [], [], {}
    stats = {"episodes": 0, "steps_replayed": 0, "images_missing": 0, "max_probability_diff": 0.0, "max_entropy_diff": 0.0,
             "action_mismatches": 0, "prediction_mismatches": 0, "termination_mismatches": 0, "max_camera_position_error_m": 0.0,
             "max_camera_orientation_error_deg": 0.0, "moves": 0, "moves_failed": 0, "max_move_final_camera_error_m": 0.0,
             "max_move_final_camera_orientation_error_deg": 0.0, "max_tracking_error_rad": 0.0,
             "min_planned_clearance_m": float("inf"), "joint_limit_violations": 0, "physx_contacts": 0}

    def problem(path, text):
        problems.append(f"{path.parent.relative_to(out).as_posix()}: {text}")

    for path in paths:
        e = json.loads(path.read_text(encoding="utf-8"))
        episodes.append(e)
        checksums[path.parent.relative_to(out).as_posix()] = sha(path)
        stats["episodes"] += 1
        steps = e["steps"]
        for text in check_episode_structure(e):
            problem(path, text)
        for m in (s["move"] for s in steps if s["move"] is not None):
            stats["moves"] += 1
            stats["moves_failed"] += int(not m.get("success", False))
            stats["physx_contacts"] += int(m.get("physx_robot_scene_contacts", 0))
            stats["joint_limit_violations"] += int(not m.get("within_joint_limits", True))
            stats["max_move_final_camera_error_m"] = max(stats["max_move_final_camera_error_m"], m.get("final_camera_position_error_m", 0.0))
            stats["max_move_final_camera_orientation_error_deg"] = max(stats["max_move_final_camera_orientation_error_deg"],
                                                                       m.get("final_camera_orientation_error_deg", 0.0))
            stats["max_tracking_error_rad"] = max(stats["max_tracking_error_rad"], m.get("sim_max_tracking_error_rad", 0.0))
            if m.get("moved"):
                stats["min_planned_clearance_m"] = min(stats["min_planned_clearance_m"], m["planned_min_world_clearance_m"])
        for s in steps:
            stats["max_camera_position_error_m"] = max(stats["max_camera_position_error_m"], s["camera_position_error_m"])
            stats["max_camera_orientation_error_deg"] = max(stats["max_camera_orientation_error_deg"], s["camera_orientation_error_deg"])
        # -- replay from the saved images with freshly loaded frozen models
        engine.policy = (RandomPolicy(random_scene_seed(e["instance_id"], e["start_index"])) if e["method"] == "random"
                         else fixed[e["method"]])
        engine.recognizer.reset()
        planner = CameraViewPlanner()
        planner.reset()
        for s in steps:
            image = path.parent / s["image"]
            if not image.exists():
                stats["images_missing"] += 1
                problem(path, f"image missing: {s['image']}")
                break
            with Image.open(image) as handle:
                handle.verify()
            result = engine.handle({"operation": "observe", "image_path": str(image.resolve()),
                                    "current_view": list(planner.current_view), "history_mask": list(planner.history_mask),
                                    "legal_action_mask": [bool(v) for v in planner.legal_action_mask]})
            stats["steps_replayed"] += 1
            diff = float(np.max(np.abs(np.asarray(result["probabilities"]) - np.asarray(s["probabilities"]))))
            stats["max_probability_diff"] = max(stats["max_probability_diff"], diff)
            stats["max_entropy_diff"] = max(stats["max_entropy_diff"], abs(result["entropy"] - s["entropy"]))
            if planner.current_view_id != s["view_id"]:
                problem(path, f"replayed view {planner.current_view_id} differs from logged {s['view_id']}")
            if result["prediction"] != s["prediction"]:
                stats["prediction_mismatches"] += 1
                problem(path, f"replayed prediction differs at step {s['index']}")
            if result["action"] != s["action"]:
                stats["action_mismatches"] += 1
                problem(path, f"replayed action {result['action']} differs from logged {s['action']} at step {s['index']}")
            if result["termination_reason"] != s["termination_reason"]:
                stats["termination_mismatches"] += 1
                problem(path, f"replayed termination differs at step {s['index']}")
            if result["termination_reason"] or result["action"] is None or s["action"] is None or s is steps[-1]:
                break
            planner.step(Action(s["action"]))
    # -- recompute the headline table and compare with the published one
    recomputed = recompute_summary(episodes)
    published, comparison = None, []
    try:
        text = subprocess.check_output(["git", "show", f"{args.published_commit}:docs/results/r2_phase2_baselines/policy_summary.csv"],
                                       cwd=ROOT, text=True)
        published = {(r["scope"], r["method"]): r for r in csv.DictReader(text.splitlines())}
    except Exception as error:
        problems.append(f"published policy_summary.csv unavailable at {args.published_commit}: {error}")
    if published is not None:
        for key, mine in recomputed.items():
            theirs = published.get(key)
            if theirs is None:
                problems.append(f"published table has no row {key}")
                continue
            row = {"scope": key[0], "method": key[1], "episodes_match": int(theirs["episodes"]) == mine["episodes"],
                   "terminations_match": json.loads(theirs["terminations"]) == mine["terminations"]}
            for column in ("accuracy", "mean_views", "robot_sim_time_s", "joint_path_length_rad", "motion_success_rate"):
                reference = float(theirs[column])
                row[f"{column}_match"] = bool(abs(reference - mine[column]) <= 1e-4 * max(1.0, abs(reference)))   # CSV keeps 5 digits
            comparison.append(row)
            if not all(v for k, v in row.items() if k.endswith("_match")):
                problems.append(f"published table differs from the logs for {key}: {row}")
    combined = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    result = {"output": str(out), "published_commit": args.published_commit, "episodes": stats["episodes"],
              "episode_logs_sha256": combined, "statistics": stats,
              "recomputed": [{"scope": k[0], "method": k[1], **v} for k, v in recomputed.items()],
              "published_table_comparison": comparison, "problems": problems, "passed": not problems}
    write_json(out / "verification.json", result)
    write_json(out / "episode_log_checksums.json", {"combined_sha256": combined, "episode_json_sha256": checksums})
    print(json.dumps(stats, indent=1))
    matched = all(all(v for k, v in r.items() if k.endswith("_match")) for r in comparison)
    print(f"published rows compared: {len(comparison)}; all match: {matched}")
    print(f"problems: {len(problems)}")
    for line in problems[:20]:
        print("  ", line)
    print("VERIFICATION", "PASSED" if not problems else "FAILED")
    if args.publish_results:
        import shutil

        args.publish_results.mkdir(parents=True, exist_ok=True)
        for name in ("verification.json", "episode_log_checksums.json"):
            shutil.copy(out / name, args.publish_results / name)
        if (out / "provenance.json").exists():
            shutil.copy(out / "provenance.json", args.publish_results / "provenance.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "worker", "report", "verify", "backfill-provenance"))
    parser.add_argument("--commit", default=None, help="backfill-provenance: commit holding the code the runs used")
    parser.add_argument("--published-commit", default="HEAD", help="verify: commit whose policy_summary.csv is checked")
    parser.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    parser.add_argument("--objects", nargs="*", default=None, help="limit to class names or instance-id suffixes")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--publish-results", type=Path, default=None)
    parser.add_argument("--worker-python", type=Path, default=DEFAULT_WORKER_PYTHON)
    args = parser.parse_args()
    {"run": drive, "worker": worker, "report": report, "verify": verify, "backfill-provenance": backfill_provenance}[args.mode](args)


if __name__ == "__main__":
    main()
