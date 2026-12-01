"""R2 Phase 3, stage 3D: matrix-based reranking check and the final closed-loop evaluation on the Panda.

Modes (run from the repository root)::

    python scripts/r2_phase3_stage3d_final_evaluation.py audit
    python scripts/r2_phase3_stage3d_final_evaluation.py logcheck
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3d_final_evaluation.py run --stage smoke
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3d_final_evaluation.py run --stage dev --conditions normal
    python scripts/r2_phase3_stage3d_final_evaluation.py decide
    python scripts/r2_phase3_stage3d_final_evaluation.py freeze
    (commit docs/results/r2_phase3_stage3d/final_manifest.json)
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage3d_final_evaluation.py run --stage eval --conditions normal
    python scripts/r2_phase3_stage3d_analysis.py

The episode loop, the planner calls, the failure handling and the logs are stage 3C's
(``scripts/r2_phase3_stage3c_cost_aware_selection.py``); this script only adds the stage-3D methods and the
gate in front of the final test: ``run --stage eval`` refuses to start unless ``final_manifest.json`` is
frozen, matches the configuration and is committed. No other mode reads a final-test image or outcome.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.cost_aware_selection import rerank  # noqa: E402
from integration.matrix_reranking import FinalConfig, load_cost_matrix, matrix_costs  # noqa: E402
from simulation.camera_views import VIEW_IDS  # noqa: E402

CONFIG = ROOT / "configs" / "r2_phase3_stage3d_final_evaluation.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_stage3d"
STAGE3C_OUTPUT = ROOT / "outputs" / "r2_phase3_stage3c"
RESULTS = ROOT / "docs" / "results" / "r2_phase3_stage3d"
DATASET_AUDIT, LOGCHECK, DECISION, MANIFEST_FILE = (RESULTS / n for n in (
    "dataset_provenance.json", "matrix_logged_decisions.json", "matrix_validation.json", "final_manifest.json"))
STAGE3D_FILES = ("scripts/r2_phase3_stage3d_final_evaluation.py", "integration/matrix_reranking.py",
                 "configs/r2_phase3_stage3d_final_evaluation.yaml")
STAGES = ("smoke", "dev", "eval")
DEVELOPMENT_SPLITS = ("policy_val",)
ID_FIELDS = ("uid", "family_id", "geometry_sha256", "usd_sha256", "source_sha256", "source_url", "asset_path")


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


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")


def read_manifest(base) -> dict:
    return json.loads(base.MANIFEST.read_text(encoding="utf-8"))


def ordered(base, items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda i: (base.CLASS_NAMES.index(i["class_name"]), i["instance_id"]))


# --------------------------------------------------------------------------- methods and the matrix

def method_config(cfg: dict, name: str) -> FinalConfig:
    p, m, r = cfg["protocol"], cfg["methods"][name], cfg["reranking"]
    weight = float(m.get("move_weight", 0.0))
    if weight and (weight != float(r["move_weight"]) or m["selector"] != r["selector"]):
        raise SystemExit(f"{name}: the reranking weight and selector are frozen; they are not searched in this stage")
    return FinalConfig(selector=m["selector"], move_weight=weight, rank_cost=m.get("rank_cost", "online_plan"), stop_rule=m["stop_rule"],
                       stop_rate=float(p["stop_rate_per_s"]), entropy_threshold=float(p["entropy_threshold"]),
                       min_views=int(p["min_views"]), max_views=int(p["max_views"]))


def cost_matrix(cfg: dict) -> dict:
    """The stage-3C matrix, refused if the file is not the recorded one or is not a complete table of seconds."""
    m = cfg["reranking"]["matrix"]
    path = ROOT / m["path"]
    if text_sha(path) != m["sha256"]:
        raise RuntimeError("The cost matrix file differs from the recorded stage-3C table")
    if m["unit"] != "seconds":
        raise RuntimeError("The reranking weight is per second; the matrix must be in seconds")
    return load_cost_matrix(path, column=m["column"], require_complete=bool(m["require_complete"]))


def is_committed(path: Path) -> bool:
    """True if the file is tracked and identical to the committed version."""
    try:
        relative = str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
        subprocess.check_output(["git", "ls-files", "--error-unmatch", relative], cwd=ROOT, stderr=subprocess.DEVNULL)
        return subprocess.check_output(["git", "status", "--porcelain", "--", relative], cwd=ROOT, text=True).strip() == ""
    except Exception:
        return False


def final_objects(base, cfg: dict, manifest: dict) -> list[dict]:
    """The final-test instances. Only called by the evaluation stage, after the frozen manifest was checked."""
    items = ordered(base, [i for i in read_manifest(base)["instances"] if i["split"] == cfg["final"]["split"]])
    if [i["instance_id"] for i in items] != manifest["scenes"]["objects"]:
        raise SystemExit("The final-test objects differ from the frozen manifest")
    return items


def stage_plan(cfg: dict, stage: str, base, C) -> dict:
    if stage == "smoke":
        s = cfg["smoke"]
        items = [i for i in C.split_objects(base, s["split"]) if i["class_name"] == s["class_name"]]
        return {"objects": [items[int(s["object_index"])]], "starts": list(s["starts"]), "split": s["split"], "frozen_sha256": None,
                "methods": {n: method_config(cfg, n) for n in s["methods"]}, "conditions": list(s["conditions"])}
    if stage == "dev":
        d = cfg["development"]
        if d["split"] not in DEVELOPMENT_SPLITS:
            raise SystemExit("The matrix decision is made on policy_val only")
        plan = {"objects": C.split_objects(base, d["split"], int(d["objects_per_class"])), "starts": list(d["starts"]), "split": d["split"],
                "frozen_sha256": None, "methods": {n: method_config(cfg, n) for n in d["methods"]}, "conditions": list(cfg["conditions"])}
        scheduled = len(plan["objects"]) * len(plan["starts"]) * len(plan["conditions"]) * len(plan["methods"])
        if scheduled > int(d["max_episodes"]):
            raise SystemExit(f"The development check would schedule {scheduled} episodes; the cap is {d['max_episodes']}")
        return plan
    if not MANIFEST_FILE.exists():
        raise SystemExit(f"{MANIFEST_FILE} is missing: run `decide` and `freeze` first")
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    if not manifest["frozen"] or manifest["config_sha256"] != text_sha(CONFIG):
        raise SystemExit("The final manifest is not frozen or was produced with a different configuration file")
    if not is_committed(MANIFEST_FILE):
        raise SystemExit("Commit the frozen final manifest before the final evaluation is started")
    methods = {n: FinalConfig.from_dict(manifest["methods"][n]) for n in manifest["run_methods"]}
    objects = final_objects(base, cfg, manifest)
    scheduled = len(objects) * len(manifest["scenes"]["starts"]) * len(manifest["scenes"]["conditions"]) * len(methods)
    if scheduled != manifest["scenes"]["scheduled_episodes"] or scheduled > manifest["scenes"]["max_episodes"]:
        raise SystemExit("The scheduled final episodes differ from the frozen manifest")
    return {"objects": objects, "starts": list(manifest["scenes"]["starts"]), "split": cfg["final"]["split"], "methods": methods,
            "frozen_sha256": text_sha(MANIFEST_FILE), "conditions": list(manifest["scenes"]["conditions"])}


def build_provenance(base, s2, C, cfg: dict, stage: str, plan: dict) -> dict:
    c3cfg = C.load_config(ROOT / cfg["stage3c_config"])
    stage2_cfg = s2.vs.load_stage2_config(ROOT / C.load_config(ROOT / c3cfg["stage3b_config"])["stage2_config"])
    checkpoints = C.checkpoint_paths(c3cfg, base)
    details = {"phase": cfg["phase"], "stage": stage, "stage2_fingerprint": s2.build_provenance(base, stage2_cfg)["fingerprint"],
               "stage3d_files_sha256": {f: text_sha(ROOT / f) for f in STAGE3D_FILES},
               "stage3c_files_sha256": {f: text_sha(ROOT / f) for f in C.STAGE3C_FILES},
               "checkpoints_sha256": {k: checkpoints[k]["sha256"] for k in ("ppo_bc_nostop",)},
               "cost_matrix_sha256": cfg["reranking"]["matrix"]["sha256"], "frozen_record_sha256": plan["frozen_sha256"],
               "split": plan["split"], "starts": plan["starts"], "objects": [o["instance_id"] for o in plan["objects"]],
               "methods": {name: config.to_dict() for name, config in plan["methods"].items()}}
    return {"fingerprint": hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(), "details": details}


# --------------------------------------------------------------------------- CPU worker

def worker(args) -> None:
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image

        torch.set_num_threads(4)
        from integration.matrix_reranking import FinalWorker
        from policy.train_ppo import LearnedPPOPolicy
        from vision.inference import ResNet18Recognizer

        C = load_script("r2_phase3_stage3c_cost_aware_selection")
        base, b3 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage3b_adaptive_stop")
        cfg = load_config(args.config)
        c3cfg = C.load_config(ROOT / cfg["stage3c_config"])
        entry = C.checkpoint_paths(c3cfg, base)["ppo_bc_nostop"]
        if C.file_sha(entry["path"]) != entry["sha256"]:
            raise RuntimeError("The PPO-BC-NoSTOP checkpoint differs from its recorded SHA-256")
        recognizer = ResNet18Recognizer(base.V3 / "recognizer" / "best.pt", device="cpu",
                                        calibration_path=base.V3 / "recognizer" / "calibration.json")
        engine = FinalWorker(recognizer, {"ppo_bc_nostop": LearnedPPOPolicy(entry["path"])},
                             b3.load_risk_model(C.load_config(ROOT / c3cfg["stage3b_config"])), cost_matrix(cfg))
    print(json.dumps({"ready": True, "temperature": recognizer.temperature, "checkpoints": {"ppo_bc_nostop": entry["sha256"]}}),
          file=protocol, flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                operation = request.get("operation")
                started = time.perf_counter()
                if operation == "configure":
                    engine.configure(FinalConfig.from_dict(request["config"]))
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

def run(args) -> int:
    """The stage-3C scene loop with the stage-3D methods. One process per condition; one scene (object, start)
    is built once and every method runs in it in the configured order."""
    from simulation.robot_arm import tabletop as tt

    C = load_script("r2_phase3_stage3c_cost_aware_selection")
    base, s2, b3 = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift"), load_script("r2_phase3_stage3b_adaptive_stop")
    cfg = load_config(args.config)
    c3cfg = C.load_config(ROOT / cfg["stage3c_config"])
    stage2_cfg = s2.vs.load_stage2_config(ROOT / C.load_config(ROOT / c3cfg["stage3b_config"])["stage2_config"])
    plan = stage_plan(cfg, args.stage, base, C)
    cost_matrix(cfg)                              # fail before Isaac Sim starts if the table is not the recorded one
    out = args.output / args.stage
    provenance = build_provenance(base, s2, C, cfg, args.stage, plan)
    b3.check_resume(base, out, provenance)
    git = base.git_state()
    conditions = [c for c in plan["conditions"] if not args.conditions or c in args.conditions]
    objects, methods = plan["objects"], plan["methods"]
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
                        if not (C.episode_directory(out, name, item["instance_id"], s, m) / "episode.json").exists()]
                invocation["episodes_reused"] += len(plan["starts"]) * len(methods) - len(todo)
                if not todo:
                    continue
                env = s2.make_env(app, base, stage2_cfg, condition["tabletop"], scene, item, ShiftPandaEnv)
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
                            directory = C.episode_directory(out, name, item["instance_id"], start, method)
                            if "FRONT" not in robot.q_views:   # nothing can be observed
                                episode = {**meta, "method": method, "views": [], "num_views": 0, "status": "failed", "correct": False,
                                           "task_success": False, "unresolved_termination": False, "termination_reason": "initial_view_infeasible",
                                           "motion_failure": "infeasible_viewpoint", "motion_success": False, "robot_sim_time_s": 0.0,
                                           "selection_config": methods[method].to_dict(), "infeasible_views": infeasible, "steps": []}
                                tt.write_json(directory / "episode.json", episode)
                            else:
                                episode = C.run_episode(base, b3, robot, bridge, directory, method, methods[method], meta)
                                if env.light_scale != condition["light_scale"]:
                                    raise RuntimeError("Light scale changed during an episode")
                            invocation["episodes_run"] += 1
                            print(f"[{invocation['episodes_run']:4d}] {name:17s} {item['class_name']:7s} {item['instance_id'][-6:]} s{start} {method:18s} "
                                  f"{'-'.join(episode['views']):26s} ok={int(episode['task_success'])} {episode['termination_reason']:20s} "
                                  f"sim {episode.get('robot_sim_time_s', 0.0):.2f}s plans {episode.get('candidate_plans', 0)}"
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
        print("STAGE EXCEPTION", flush=True)
        code = 1
    finally:
        if bridge is not None:
            bridge.close()
        if worker_log is not None:
            worker_log.close()
        app.close()
    return code


# --------------------------------------------------------------------------- dataset audit (CPU, manifest only)

def audit(args) -> int:
    """What the final test is, and what it has been used for. Reads the asset manifest and the repository's own
    records; no final-test image, episode or outcome is opened."""
    base, C = load_script("r2_robot_baselines"), load_script("r2_phase3_stage3c_cost_aware_selection")
    cfg = load_config(args.config)
    manifest = read_manifest(base)
    instances = manifest["instances"]
    final = ordered(base, [i for i in instances if i["split"] == cfg["final"]["split"]])
    others = [i for i in instances if i["split"] != cfg["final"]["split"]]
    overlap = {}
    for field in ID_FIELDS:
        seen = defaultdict(set)
        for i in others:
            seen[i.get(field)].add(i["split"])
        overlap[field] = sorted({i["instance_id"] for i in final if i.get(field) in seen})
    authors = defaultdict(set)
    for i in others:
        authors[i.get("author_username") or i.get("author")].add(i["split"])
    shared_authors = [{"instance_id": i["instance_id"], "class_name": i["class_name"], "author": i.get("author_username") or i.get("author"),
                       "also_in_splits": sorted(authors[i.get("author_username") or i.get("author")])}
                      for i in final if (i.get("author_username") or i.get("author")) in authors]
    c3cfg = C.load_config(ROOT / cfg["stage3c_config"])
    checkpoints = C.checkpoint_paths(c3cfg, base)
    b3cfg = C.load_config(ROOT / c3cfg["stage3b_config"])
    record = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "asset_manifest": str(base.MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "asset_manifest_sha256": text_sha(base.MANIFEST), "dataset_version": manifest.get("dataset_version"),
        "split_counts": dict(sorted(Counter(i["split"] for i in instances).items())),
        "final_test": {"objects": len(final), "expected_objects": 30, "matches_expected": len(final) == 30,
                       "per_class": dict(Counter(i["class_name"] for i in final)),
                       "instance_ids": [i["instance_id"] for i in final],
                       "unique_instance_ids": len({i["instance_id"] for i in final}) == len(final)},
        "identity_overlap_with_other_splits": {**{k: v for k, v in overlap.items()}, "any": any(overlap.values())},
        "shared_authors_with_other_splits": shared_authors,
        "prior_use": [
            {"use": "diversity v3 free-camera benchmark", "kind": "evaluation, synthetic free-camera renders", "record": "docs/diversity_v3_result.md"},
            {"use": "v4 reference evaluation", "kind": "evaluation, synthetic free-camera renders", "record": "scripts/eval_reference_on_final_test.py"},
            {"use": "methodology v2", "kind": "evaluation, synthetic free-camera renders", "record": "docs/methodology_v2_result.md"},
            {"use": "methodology v3 section E (fourth use)", "kind": "evaluation of the frozen v3 models, 19,800 free-camera episodes, after the v3 freeze",
             "record": "docs/methodology_v3_result.md"},
            {"use": "R2 Phase 2 motion-cost analysis", "kind": "the stored v3 final-test view sequences were re-costed with measured robot move "
             "times; no model or threshold was selected, but the observation that PPO uses the expensive CLOSER>LEFT move comes from it and "
             "motivated robot-time-aware selection", "record": "docs/r2_phase2_motion_cost.md"}],
        "not_used_by": ["R2 Phase 3 tabletop, recognition check, stage 2, 3A, 3B, 3C (each records final_test as not read)",
                        "Robot-Cost BC (PR #17: `final_test` is never read)", "R1, R3, R4 code paths (stage-3A source audit)"],
        "robot_protocol_history": "No final-test object was rendered or run in the Panda / T2-Table scenes before this stage.",
        "models": {
            "recognizer": "Methodology v3 ResNet18, trained on train, early stopping on recognizer_val, temperature on calibration; frozen before v3 section E",
            "ppo_bc_nostop": {"sha256": checkpoints["ppo_bc_nostop"]["sha256"], "selection": "checkpoint and update selected on policy_val in methodology v3; frozen before v3 section E"},
            "risk_model": {"sha256": b3cfg["risk_model"]["sha256"], "fit": "R3, strict out-of-fold states of the 72 training objects"},
            "risk_cost_rate": "0.10 per second, selected on policy_val in stage 3B",
            "reranking_weight": "1.0 per second, selected on policy_val in stage 3C",
            "cost_matrix": {"sha256": cfg["reranking"]["matrix"]["sha256"], "source": "planning only, 12 training objects (stage 3C)"},
            "matrix_decision": "policy_val (this stage)"},
        "verdict": {
            "valid_for_final_evaluation": bool(len(final) > 0 and not any(overlap.values())),
            "untouched": False,
            "statement": "The final test is a held-out object set for every model and parameter used here: none was fitted, selected or tuned on it. "
                         "It is not an untouched test set: the same objects were evaluated four times in the free-camera benchmarks, and their stored "
                         "view sequences informed the motivation for robot-time-aware selection. Stage 3D is the first evaluation of these objects in "
                         "the robot protocol; it measures object-level generalization of the frozen methods, not an independent replication."},
        "final_test_images_or_outcomes_read_by_this_audit": False}
    write_json(DATASET_AUDIT, record)
    print(json.dumps({k: record[k] for k in ("split_counts", "final_test", "identity_overlap_with_other_splits", "shared_authors_with_other_splits", "verdict")}, indent=1))
    return 0


# --------------------------------------------------------------------------- matrix against stored stage-3C decisions (CPU)

def logged_decisions(cfg: dict, matrix: dict, folder: Path, prefix: str) -> list[dict]:
    """Every stored PPO reranking decision with the planned seconds of all candidates: what the frozen weight
    chooses with the planned seconds and with the matrix seconds, on the same state."""
    p, weight = cfg["protocol"], float(cfg["reranking"]["move_weight"])
    rows = []
    for path in sorted(folder.glob("*/episodes/*/start_*/*/episode.json")):
        e = json.loads(path.read_text(encoding="utf-8"))
        if not e["method"].startswith(prefix):
            continue
        for s in e["steps"]:
            online = s.get("candidate_costs")
            if not online or s.get("policy_logits") is None or s.get("cost_fallback") or any(v is None for v in online.values()):
                continue
            legal = s["legal_action_mask"]
            lookup = matrix_costs(matrix, s["view_id"], legal)
            a, b = rerank(s["policy_logits"], legal, online, weight), rerank(s["policy_logits"], legal, lookup, weight)
            order = lambda c: sorted(range(len(c["scores"])), key=lambda i: (-(c["scores"][i] if c["scores"][i] is not None else -np.inf), i))   # noqa: E731
            eligible = s["num_views"] >= int(p["min_views"])
            stop_online = stop_matrix = None
            if eligible:      # the STOP rule uses the PLANNED seconds of whichever view was chosen
                stop_online = bool(s["risk"] <= p["stop_rate_per_s"] * online[a["move"].value])
                stop_matrix = bool(s["risk"] <= p["stop_rate_per_s"] * online[b["move"].value])
            errors = [lookup[k] - online[k] for k in online if lookup[k] is not None]
            rows.append({"split": e["split"], "condition": e["condition"], "instance_id": e["instance_id"], "source_view": s["view_id"],
                         "candidates": len(online), "matrix_entries_missing": sum(v is None for v in lookup.values()),
                         "online_choice": a["move"].value, "matrix_choice": b["move"].value, "frozen_choice": a["original_move"].value,
                         "same_choice": a["move"] == b["move"], "same_order": order(a) == order(b) if not b["fallback"] else False,
                         "stop_eligible": eligible, "stop_online": stop_online, "stop_matrix": stop_matrix,
                         "mean_abs_error_s": float(np.mean(np.abs(errors))), "max_abs_error_s": float(np.max(np.abs(errors))),
                         "errors": errors,
                         "planned_seconds_matrix_choice_minus_online_choice": online[b["move"].value] - online[a["move"].value]})
    return rows


def logcheck_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"decisions": 0}
    errors = np.array([x for r in rows for x in r["errors"]])
    eligible = [r for r in rows if r["stop_eligible"]]
    differ = [r for r in rows if not r["same_choice"]]
    return {"decisions": len(rows), "candidate_costs": int(errors.size), "matrix_entries_missing": sum(r["matrix_entries_missing"] for r in rows),
            "candidate_mean_abs_error_s": float(np.abs(errors).mean()), "candidate_p95_abs_error_s": float(np.quantile(np.abs(errors), 0.95)),
            "candidate_max_abs_error_s": float(np.abs(errors).max()), "candidate_mean_signed_error_s": float(errors.mean()),
            "same_choice": sum(r["same_choice"] for r in rows), "choice_agreement": sum(r["same_choice"] for r in rows) / len(rows),
            "same_order": sum(r["same_order"] for r in rows), "order_agreement": sum(r["same_order"] for r in rows) / len(rows),
            "choice_differs_from_frozen_online": sum(r["online_choice"] != r["frozen_choice"] for r in rows),
            "choice_differs_from_frozen_matrix": sum(r["matrix_choice"] != r["frozen_choice"] for r in rows),
            "stop_eligible_decisions": len(eligible), "same_stop_decision": sum(r["stop_online"] == r["stop_matrix"] for r in eligible),
            "stop_agreement": (sum(r["stop_online"] == r["stop_matrix"] for r in eligible) / len(eligible)) if eligible else None,
            "mean_planned_seconds_difference_when_choice_differs_s":
                float(np.mean([r["planned_seconds_matrix_choice_minus_online_choice"] for r in differ])) if differ else 0.0}


def logcheck(args) -> int:
    cfg = load_config(args.config)
    matrix, spec = cost_matrix(cfg), cfg["development"]["logged_decisions"]
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_sha256": text_sha(args.config), "move_weight": cfg["reranking"]["move_weight"],
              "source": "stored stage-3C episodes (outputs/r2_phase3_stage3c); every state is used as logged, no trajectory is replayed",
              "matrix": {"sha256": cfg["reranking"]["matrix"]["sha256"], "directed_pairs": len(matrix), "min_s": min(matrix.values()), "max_s": max(matrix.values())},
              "stages": {}}
    decision_rows = []
    for stage in [*spec["stages"], *spec["reported_only"]]:
        folder = args.stage3c_output / stage
        rows = logged_decisions(cfg, matrix, folder, spec["method_prefix"]) if folder.exists() else []
        used = stage in spec["stages"]
        if used:
            if any(r["split"] not in DEVELOPMENT_SPLITS for r in rows):
                raise SystemExit("A decision log outside policy_val was offered to the matrix decision")
            decision_rows += rows
        record["stages"][stage] = {"available": folder.exists(), "used_for_the_decision": used, "split": sorted({r["split"] for r in rows}), **logcheck_summary(rows)}
    record["policy_val"] = logcheck_summary(decision_rows)
    write_json(LOGCHECK, record)
    print(json.dumps({"policy_val": record["policy_val"], **{k: {x: v.get(x) for x in ("decisions", "choice_agreement", "stop_agreement", "candidate_mean_abs_error_s")}
                                                             for k, v in record["stages"].items()}}, indent=1))
    return 0


# --------------------------------------------------------------------------- matrix decision (CPU, development only)

def method_table(C, b3, episodes: list[dict]) -> dict:
    outcomes = [C.outcome(b3, e) for e in episodes]
    mean = lambda key: float(np.mean([o[key] or 0.0 for o in outcomes]))   # noqa: E731
    return {**b3.summarize(outcomes), "mean_candidate_plans": mean("candidate_plans"), "mean_cost_estimation_wall_s": mean("preplanning_wall_s"),
            "mean_task_wall_s": mean("task_wall_s"), "physx_contacts": int(sum(e.get("physx_contacts", 0) or 0 for e in episodes)),
            "cost_fallbacks": int(sum(o["cost_fallbacks"] for o in outcomes)), "actions_changed": int(sum(o["actions_changed"] for o in outcomes)),
            "decisions": int(sum(o["decisions"] for o in outcomes)),
            "views": {f"{o['condition']}/{o['class_name']}": o["views"] for o in outcomes}}


def decide(args) -> int:
    """Accept or reject matrix reranking with the rule of the configuration, from the 54 development episodes."""
    C, b3 = load_script("r2_phase3_stage3c_cost_aware_selection"), load_script("r2_phase3_stage3b_adaptive_stop")
    cfg = load_config(args.config)
    dev, rule = cfg["development"], cfg["development"]["acceptance"]
    if not LOGCHECK.exists() or json.loads(LOGCHECK.read_text(encoding="utf-8"))["config_sha256"] != text_sha(args.config):
        raise SystemExit("Run `logcheck` with this configuration first")
    logged = json.loads(LOGCHECK.read_text(encoding="utf-8"))["policy_val"]
    episodes = C.load_episodes(args.output / "dev")
    if any(e["split"] not in DEVELOPMENT_SPLITS for e in episodes):
        raise SystemExit("A development episode is not from policy_val")
    scenes = len(cfg["conditions"]) * 6 * int(dev["objects_per_class"]) * len(dev["starts"])
    tables = {}
    for name in dev["methods"]:
        subset = [e for e in episodes if e["method"] == name]
        if len(subset) != scenes or len({(e["condition"], e["instance_id"], e["start_index"]) for e in subset}) != scenes:
            raise SystemExit(f"Development incomplete for {name}: {len(subset)} of {scenes}")
        tables[name] = method_table(C, b3, subset)
    online, matrix, original = tables["ppo_online_rerank"], tables["ppo_matrix_rerank"], tables["ppo_risk_cost"]
    checks = {
        "logged_choice_agreement": bool(logged["decisions"] > 0 and logged["choice_agreement"] >= rule["logged_choice_agreement_min"] - 1e-12),
        "success_within_one_episode": bool(matrix["task_successes"] >= online["task_successes"] - int(rule["success_shortfall_max_episodes"])),
        "motion_time_comparable": bool(matrix["mean_motion_time_s"] <= rule["motion_time_ratio_max"] * online["mean_motion_time_s"] + 1e-12),
        "fewer_candidate_plans": bool(matrix["mean_candidate_plans"] < online["mean_candidate_plans"]),
        "less_cost_estimation_wall_time": bool(matrix["mean_cost_estimation_wall_s"] < online["mean_cost_estimation_wall_s"]),
        "no_more_motion_failures": bool(matrix["motion_failures"] <= online["motion_failures"]),
        "no_more_contacts": bool(matrix["physx_contacts"] <= online["physx_contacts"]),
        "no_matrix_fallback": bool(matrix["cost_fallbacks"] == 0)}
    accepted = all(checks.values())
    online_unsafe = bool(online["motion_failures"] > 0 or online["physx_contacts"] > 0)
    f3 = "ppo_matrix_rerank" if accepted else (None if online_unsafe else "ppo_online_rerank")
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_sha256": text_sha(args.config), "acceptance_rule": rule,
              "development": {"split": dev["split"], "objects": sorted({e["instance_id"] for e in episodes}), "starts": dev["starts"],
                              "conditions": cfg["conditions"], "scenes_per_method": scenes, "episodes": len(episodes),
                              "provenance_fingerprint": json.loads((args.output / "dev" / "provenance.json").read_text())["fingerprint"]},
              "logged_policy_val_decisions": logged, "methods": tables, "checks": checks, "matrix_reranking_accepted": bool(accepted),
              "ratios_matrix_over_online": {"mean_motion_time": matrix["mean_motion_time_s"] / online["mean_motion_time_s"] if online["mean_motion_time_s"] else None,
                                            "mean_candidate_plans": matrix["mean_candidate_plans"] / online["mean_candidate_plans"],
                                            "mean_cost_estimation_wall": matrix["mean_cost_estimation_wall_s"] / online["mean_cost_estimation_wall_s"],
                                            "mean_task_wall": matrix["mean_task_wall_s"] / online["mean_task_wall_s"]},
              "reference_original_ppo": {k: original[k] for k in ("task_successes", "mean_motion_time_s", "mean_views", "mean_task_wall_s")},
              "if_rejected": dev["if_rejected"], "online_reranking_unsafe_here": online_unsafe, "f3_method": f3,
              "note": "18 matched scenes per method: a screening check, not a test of equivalence."}
    write_json(DECISION, record)
    for name, t in tables.items():
        print(f"  {name:18s} success {t['task_successes']:2d}/{t['scheduled']}  time {t['mean_motion_time_s']:.2f}s  views {t['mean_views']:.2f}  "
              f"plans {t['mean_candidate_plans']:.2f}  cost-est {t['mean_cost_estimation_wall_s']:.2f}s  wall {t['mean_task_wall_s']:.2f}s  "
              f"fail {t['motion_failures']}  contacts {t['physx_contacts']}  fallbacks {t['cost_fallbacks']}")
    print("checks:", checks)
    print("matrix reranking accepted:", accepted, "| F3:", f3)
    return 0


# --------------------------------------------------------------------------- freeze (CPU)

def freeze(args) -> int:
    """The frozen final manifest. Written once; a second call refuses to change a frozen record."""
    base, s2, C = load_script("r2_robot_baselines"), load_script("r2_phase3_stage2_visual_shift"), load_script("r2_phase3_stage3c_cost_aware_selection")
    cfg = load_config(args.config)
    if MANIFEST_FILE.exists():
        raise SystemExit(f"{MANIFEST_FILE} exists: the final protocol is frozen and is not rewritten")
    if list((args.output / "eval").glob("*/episodes/*/start_*/*/episode.json")):
        raise SystemExit("Final episodes exist: the protocol cannot be frozen after the evaluation")
    for path in (DATASET_AUDIT, DECISION):
        if not path.exists():
            raise SystemExit(f"{path} is missing")
    audit_record, decision = (json.loads(p.read_text(encoding="utf-8")) for p in (DATASET_AUDIT, DECISION))
    if decision["config_sha256"] != text_sha(args.config):
        raise SystemExit("matrix_validation.json was produced with a different configuration file")
    if not audit_record["verdict"]["valid_for_final_evaluation"]:
        raise SystemExit("The dataset audit does not support a final evaluation")
    final = cfg["final"]
    roles = {k: (decision["f3_method"] if v == "decided_on_development" else v) for k, v in final["methods"].items()}
    roles = {k: v for k, v in roles.items() if v is not None}
    methods = {v: method_config(cfg, v) for v in roles.values()}
    objects = audit_record["final_test"]["instance_ids"]
    scheduled = len(objects) * len(final["starts"]) * len(cfg["conditions"]) * len(methods)
    if scheduled > int(final["max_episodes"]):
        raise SystemExit(f"{scheduled} final episodes would be scheduled; the agreed cap is {final['max_episodes']}. Not expanded silently.")
    c3cfg = C.load_config(ROOT / cfg["stage3c_config"])
    b3cfg = C.load_config(ROOT / c3cfg["stage3b_config"])
    stage2_cfg = s2.vs.load_stage2_config(ROOT / b3cfg["stage2_config"])
    checkpoints = C.checkpoint_paths(c3cfg, base)
    record = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen": True, "config_sha256": text_sha(args.config),
        "roles": roles, "run_methods": list(methods), "methods": {n: c.to_dict() for n, c in methods.items()},
        "primary_candidate": roles.get("F3", roles["F2"]), "controls": [v for k, v in roles.items() if k != "F3"],
        "comparisons": {k: v for k, v in final["comparisons"].items() if all(x in roles for x in v)},
        "selection_rationale": {"matrix_reranking_accepted": decision["matrix_reranking_accepted"], "f3_method": decision["f3_method"],
                                "decision_record": "matrix_validation.json", "decision_record_sha256": text_sha(DECISION),
                                "decided_on": "policy_val only; no final-test image or outcome was read"},
        "checkpoints": {"ppo_bc_nostop": checkpoints["ppo_bc_nostop"]["sha256"],
                        "recognizer": C.file_sha(base.V3 / "recognizer" / "best.pt"),
                        "recognizer_calibration": C.file_sha(base.V3 / "recognizer" / "calibration.json")},
        "cost_matrix": {**cfg["reranking"]["matrix"], "role": "ranking only; the selected view is planned and that duration enters the STOP rule"},
        "reranking": {"selector": cfg["reranking"]["selector"], "move_weight": cfg["reranking"]["move_weight"]},
        "risk_model": b3cfg["risk_model"], "protocol": cfg["protocol"],
        "candidate_order": list(VIEW_IDS), "fixed_sequence_order": [a.value for a in __import__("policy.offline", fromlist=["FixedSequencePolicy"]).FixedSequencePolicy.DEFAULT_ORDER],
        "scenes": {"split": final["split"], "objects": objects, "starts": final["starts"], "conditions": cfg["conditions"],
                   "orientation": "start 0 of the established protocol (scripts/r2_phase3_stage2_visual_shift.start_yaw)",
                   "scheduled_episodes": scheduled, "max_episodes": int(final["max_episodes"]),
                   "matching": "every method runs in the same built scene (object, orientation, condition) in the order of run_methods"},
        "safety": {"stage2_config": b3cfg["stage2_config"], "stage2_config_sha256": text_sha(ROOT / b3cfg["stage2_config"]),
                   "stage2_fingerprint": s2.build_provenance(base, stage2_cfg)["fingerprint"],
                   "unchanged": "feasibility mask, planner, collision margins, joint limits, execution checks and failure handling are the stage-3B/3C code"},
        "source_files_sha256": {f: text_sha(ROOT / f) for f in (*STAGE3D_FILES, *C.STAGE3C_FILES)},
        "dataset_audit": {"record": "dataset_provenance.json", "sha256": text_sha(DATASET_AUDIT), "untouched": audit_record["verdict"]["untouched"],
                          "statement": audit_record["verdict"]["statement"]},
        "metrics": ["task success", "mean simulated motion time per scheduled episode", "total motion time / successful tasks", "views",
                    "wrong stops", "budget-exhausted errors", "candidate plans", "cost-estimation wall time", "task wall time",
                    "motion failures", "unresolved terminations", "contacts", "minimum clearance"],
        "analysis": {"paired": "same scene, object-clustered bootstrap", **cfg["bootstrap"]},
        "reliability_reference": cfg["reliability_reference"], "repeats": final["repeats"],
        "procedure": "one process per condition, run once; failed episodes are kept; no method or parameter is changed after the first final episode",
        "limitations": ["one orientation per object: object-level generalization across the three conditions, not over orientations",
                        "the final test is held out but not untouched (dataset_provenance.json)",
                        "simulation only; rendering is not bit-reproducible",
                        "wall-clock times depend on the workstation and are reported separately from simulated motion time"]}
    write_json(MANIFEST_FILE, record)
    print(json.dumps({k: record[k] for k in ("roles", "run_methods", "primary_candidate", "comparisons")}, indent=1))
    print("scheduled final episodes:", scheduled)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("worker", "run", "audit", "logcheck", "decide", "freeze"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage3c-output", type=Path, default=STAGE3C_OUTPUT)
    parser.add_argument("--stage", choices=STAGES, default="smoke")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--worker-python", type=Path, default=Path(r"C:\Users\PC\miniconda3\python.exe"))
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
        return 0
    return {"run": run, "audit": audit, "logcheck": logcheck, "decide": decide, "freeze": freeze}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
