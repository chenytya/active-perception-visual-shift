"""R2 Phase 2, step 3: closed-loop episodes in which frozen v3 policies drive the eye-in-hand Franka.

For each start orientation of the YCB mug (the same 10 as step 1), every listed policy runs
one live episode under the unchanged v3 rule (FRONT first, mean fusion of calibrated
probabilities, confidence stop at entropy <= 0.7 nats after >= 2 views, budget 4 views,
learned STOP legal). Isaac Sim renders; the frozen recognizer and policy run in a separate CPU
worker per policy that sees only images and camera state, through the existing
``integration.live_policy`` line protocol. Every chosen view is reached by a planned,
collision-checked robot motion executed under PhysX, and its motion cost is logged.

Nothing is trained; the checkpoints and their SHA-256 are taken from the v3
``selection_frozen.json``. Oracle is not run (it needs privileged future views).

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_live_robot_episodes.py --output outputs\\r2_phase2\\live_episodes --publish-results docs\\results\\r2_phase2\\live_episodes
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import shutil
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V3 = Path("D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020")
DEFAULT_POLICIES = ("fixed_sequence", "coverage", "bc_full:11", "ppo_bc:11", "ppo_bc_nostop:11", "ppo_scratch:11",
                    "ppo_scratch_nostop:11")
INSTANCE_ID, SEED, STARTS = "ycb_025_mug", 20261007, 10
DEFAULT_WORKER_PYTHON = Path(r"C:\Users\PC\miniconda3\python.exe")


def sha(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_models() -> dict:
    return json.loads((V3 / "benchmark" / "selection_frozen.json").read_text())["models"]


# --------------------------------------------------------------------------- CPU worker

def worker(args) -> None:
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch

        torch.set_num_threads(2)
        from integration.live_policy import ObservedPolicyWorker
        from policy.offline import CoveragePolicy, FixedSequencePolicy
        from vision.inference import ResNet18Recognizer

        recognizer = ResNet18Recognizer(V3 / "recognizer" / "best.pt", device="cpu",
                                        calibration_path=V3 / "recognizer" / "calibration.json")
        if args.policy == "fixed_sequence":
            policy = FixedSequencePolicy()
        elif args.policy == "coverage":
            policy = CoveragePolicy()
        else:
            entry = frozen_models()[args.policy]
            if sha(entry["path"]) != entry["sha256"]:
                raise RuntimeError(f"Frozen checkpoint changed: {args.policy}")
            if args.policy.startswith("bc_"):
                from policy.train_bc import LearnedBCPolicy
                policy = LearnedBCPolicy(entry["path"])
            else:
                from policy.train_ppo import LearnedPPOPolicy
                policy = LearnedPPOPolicy(entry["path"])
        engine = ObservedPolicyWorker(recognizer, policy)
    print(json.dumps({"ready": True, "policy": args.policy, "temperature": recognizer.temperature,
                      "entropy_threshold": engine.threshold, "max_views": engine.max_views}), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                response = engine.handle(json.loads(line))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = {"error": traceback.format_exc()}
        print(json.dumps(response, allow_nan=False), file=protocol, flush=True)


# --------------------------------------------------------------------------- Isaac Sim driver

def drive(args) -> None:
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]   # Kit parses argv too (it owns e.g. --publish); keep our options out of it
    app = SimulationApp({"headless": True, "anti_aliasing": 0})
    robot, bridges, records = None, {}, []
    logs = []
    try:
        import carb.settings

        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        from integration.live_policy import JsonWorkerBridge, MatchedLiveEnvironment, run_live_episode
        from simulation.dataset_protocol import make_capture_setup
        from simulation.robot_arm.panda_env import PandaSixViewEnv, load_scene_config
        from simulation.robot_arm.robot_views import RobotViewEnvironment

        models = frozen_models()
        identities = {p: ({"path": models[p]["path"], "sha256": models[p]["sha256"]} if p in models else "rule-based baseline")
                      for p in args.policies}
        for policy in args.policies:
            log = open(out / f"worker_{policy.replace(':', '_')}.log", "w", encoding="utf-8")
            logs.append(log)
            bridges[policy] = JsonWorkerBridge([str(args.worker_python), str(Path(__file__).resolve()), "worker",
                                                "--policy", policy], log)
        print(f"workers ready: {list(bridges)}", flush=True)

        config = replace(load_scene_config(), camera_resolution_hw=(512, 512))
        robot = RobotViewEnvironment(PandaSixViewEnv(app, config), config)
        robot.env.teleport(robot.q_views["FRONT"], settle_steps=120)
        robot.current_view_id = "FRONT"
        for start in range(args.starts):
            setup = make_capture_setup(INSTANCE_ID, SEED, "iid_normal", start_index=start, start_count=STARTS)
            robot.phase = "reposition"
            robot.set_mug_yaw(-setup.start_yaw_degrees)
            for policy, bridge in bridges.items():
                robot.phase = "episode"
                first_move = len(robot.moves)
                directory = out / "episodes" / policy.replace(":", "_") / f"start_{start:02d}"
                if directory.exists():
                    shutil.rmtree(directory)
                record = run_live_episode(MatchedLiveEnvironment(robot), bridge, directory)
                moves = [m for m in robot.moves[first_move + 1:]]   # the first capture is the reset to FRONT
                views = [t["view_id"] for t in record["trace"]]
                record.update(policy=policy, start_index=start, start_yaw_deg=setup.start_yaw_degrees,
                              mug_yaw_deg=-setup.start_yaw_degrees, views=views, correct=record["prediction"] == 0,
                              robot_time_s=sum(m["sim_execution_time_s"] for m in moves),
                              robot_joint_rad=sum(m["joint_path_length_rad"] for m in moves),
                              robot_camera_path_m=sum(m["camera_path_length_m"] for m in moves),
                              robot_moves=len(moves), robot_moves_success=all(m["success"] for m in moves),
                              physx_contacts=sum(m["physx_robot_scene_contacts"] for m in moves),
                              max_final_camera_error_m=max((m["final_camera_position_error_m"] for m in robot.moves[first_move:]), default=0.0))
                record.pop("scene_parameters", None)
                records.append(record)
                print(f"[start {start} | {policy:20s}] views {'-'.join(views):34s} pred {record['prediction']} "
                      f"correct {record['correct']} stop {record['termination_reason']:20s} time {record['robot_time_s']:.2f} s "
                      f"contacts {record['physx_contacts']}", flush=True)
                (out / "episodes.json").write_text(json.dumps(records, indent=2, default=float))
        summary = summarize(records)
        result = {"policies": identities, "recognizer": {"path": str(V3 / "recognizer" / "best.pt"),
                                                         "sha256": sha(V3 / "recognizer" / "best.pt")},
                  "starts": args.starts, "episodes": len(records), "summary": summary,
                  "robot_scene": robot.scene_parameters, "all_moves": len(robot.moves),
                  "failed_moves": sum(not m["success"] for m in robot.moves),
                  "physx_contacts_all_moves": sum(m["physx_robot_scene_contacts"] for m in robot.moves)}
        (out / "summary.json").write_text(json.dumps(result, indent=2, default=float))
        (out / "robot_moves.json").write_text(json.dumps(robot.moves, indent=2, default=float))
        write_csv(out / "episodes.csv", records)
        write_csv(out / "policy_summary.csv", summary)
        for row in summary:
            print(f"{row['policy']:20s} acc {row['accuracy']:.2f} views {row['mean_views']:.2f} "
                  f"time {row['mean_robot_time_s']:.2f} s euclid {row['mean_cost_normalized']:.2f}", flush=True)
        print(f"DONE episodes {len(records)} failed moves {result['failed_moves']} contacts {result['physx_contacts_all_moves']}", flush=True)
        if args.publish_results:
            args.publish_results.mkdir(parents=True, exist_ok=True)
            for name in ("summary.json", "episodes.csv", "policy_summary.csv"):
                shutil.copy(out / name, args.publish_results / name)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        for bridge in bridges.values():
            try:
                bridge.close()
            except Exception:
                traceback.print_exc()
        for log in logs:
            log.close()
        if robot is not None:
            try:
                robot.close()
            except Exception:
                traceback.print_exc()
        app.close()


def summarize(records) -> list[dict]:
    rows = []
    for policy in dict.fromkeys(r["policy"] for r in records):
        group = [r for r in records if r["policy"] == policy]
        stops = {}
        for r in group:
            stops[r["termination_reason"]] = stops.get(r["termination_reason"], 0) + 1
        rows.append({"policy": policy, "episodes": len(group), "accuracy": float(np.mean([r["correct"] for r in group])),
                     "mean_views": float(np.mean([r["num_views"] for r in group])),
                     "mean_cost_normalized": float(np.mean([r["total_cost_normalized"] for r in group])),
                     "mean_robot_time_s": float(np.mean([r["robot_time_s"] for r in group])),
                     "mean_robot_joint_rad": float(np.mean([r["robot_joint_rad"] for r in group])),
                     "unresolved_share": float(np.mean([r["unresolved"] for r in group])),
                     "terminations": json.dumps(stops, sort_keys=True),
                     "all_moves_successful": all(r["robot_moves_success"] for r in group),
                     "physx_contacts": int(sum(r["physx_contacts"] for r in group))})
    return rows


def write_csv(path: Path, rows) -> None:
    keys = list(dict.fromkeys(k for row in rows for k in row if k != "trace"))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.5g}" if isinstance(v, float) else json.dumps(v) if isinstance(v, (list, dict)) else v)
                             for k, v in row.items() if k != "trace"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="drive", choices=("drive", "worker"))
    parser.add_argument("--policy", help="worker only")
    parser.add_argument("--policies", nargs="+", default=list(DEFAULT_POLICIES))
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase2" / "live_episodes")
    parser.add_argument("--publish-results", type=Path, default=None)
    parser.add_argument("--worker-python", type=Path, default=DEFAULT_WORKER_PYTHON)
    args = parser.parse_args()
    worker(args) if args.mode == "worker" else drive(args)


if __name__ == "__main__":
    main()
