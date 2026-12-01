"""Replay and film the R2 Phase 3 stage-2 episodes shown in the two presentation videos (Isaac Sim).

The stage-2 runs kept the inference images and the per-move summaries but not the continuous joint
trajectories, so the selected episodes are executed again with the unchanged stage-2 code path
(``r2_phase3_stage2_visual_shift.make_env / make_robot / configure_scene`` and
``r2_robot_baselines.run_episode`` with the frozen worker). Nothing is written to
``outputs/r2_phase3_stage2/`` or ``docs/results/r2_phase3_stage2/``.

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage2_demo_record.py --case mug
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage2_demo_record.py --case can

Per case, in one Isaac Sim process:

1. ``replay``  Each condition is replayed in the order of the original invocation (same starts, all five
   baselines in their order, fresh environment), so the arm reaches every episode with the same history.
   The calls are those of ``run_episode`` (reposition, capture, camera-pose check, move); the next view is
   the recorded action, not a new policy decision. The planner and the executor are deterministic, so this
   reproduces the recorded motion; every move is compared with its original summary (plan method, waypoints,
   planned duration, simulated execution time, path length, contacts) in ``replay_comparison.json``.
   No extra camera exists in the scene during this pass. The measured 120 Hz joint samples are stored.
2. ``film``    For the selected episodes the arm is placed at the stored measured joint samples (30 per
   simulated second) and two cameras are rendered: a third-person camera that exists only for the video,
   and the eye-in-hand camera. The scene (object, orientation, blocker, lights) is configured with the
   same stage-2 function as in pass 1. Lights are never changed for the video.

``--closed-loop`` instead re-runs the same episodes with the frozen worker deciding again and writes
``closed_loop_rerun_comparison.json``. RTX rendering is not bit-reproducible (the images differ by render noise),
so a decision close to a threshold can come out differently; such a re-run is reported, never substituted.

``compose`` (CPU, ``r2_phase3_stage2_demo_compose.py``) lays the frames out and encodes the MP4 files.
"""

from __future__ import annotations

import argparse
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

SOURCE = ROOT / "outputs" / "r2_phase3_stage2"
OUTPUT = ROOT / "outputs" / "r2_phase3_stage2_demo"
FILM_METHODS = ("bc_full", "ppo_bc_nostop")
# starts = the starts the original invocation ran in one environment (pilot: [0]; extension: [1, 2, 3]).
CASES = {
    "mug": {"instance_id": "objaverse_6702d5d92c9c416eac5cc99ee383ff46", "start": 3,
            "conditions": {"partial_occlusion": [1, 2, 3]}},
    "can": {"instance_id": "objaverse_1df6f3e239ad46d191b6d51e04fde3b8", "start": 0,
            "conditions": {"normal": [0], "low_light": [0]}},
}
OVERVIEW = {"eye_m": [0.86, -0.78, 0.80], "look_at_m": [-0.10, -0.10, 0.40], "focal_length_mm": 18.0,
            "horizontal_aperture_mm": 20.955, "resolution_hw": [960, 1280]}
FPS = 30


def load_stage2():
    spec = importlib.util.spec_from_file_location("r2_phase3_stage2_visual_shift", ROOT / "scripts" / "r2_phase3_stage2_visual_shift.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_episode(original: dict, replay: dict, original_dir: Path, replay_dir: Path) -> dict:
    """Differences between an original stage-2 episode and its replay. Nothing is tolerated silently: all values are reported."""
    from PIL import Image

    steps_o, steps_r = original["steps"], replay["steps"]
    same_structure = (original["views"] == replay["views"] and [s["action"] for s in steps_o] == [s["action"] for s in steps_r]
                      and [s["prediction"] for s in steps_o] == [s["prediction"] for s in steps_r]
                      and original["termination_reason"] == replay["termination_reason"] and original["status"] == replay["status"]
                      and original.get("predicted_class") == replay.get("predicted_class"))
    result = {"episode_id": original["episode_id"], "same_views_actions_predictions_termination": bool(same_structure),
              "views_original": original["views"], "views_replay": replay["views"],
              "termination_original": original["termination_reason"], "termination_replay": replay["termination_reason"],
              "robot_sim_time_s_original": original.get("robot_sim_time_s"), "robot_sim_time_s_replay": replay.get("robot_sim_time_s"),
              "planned_motion_time_s_original": original.get("planned_motion_time_s"),
              "planned_motion_time_s_replay": replay.get("planned_motion_time_s"),
              "physx_contacts_replay": replay.get("physx_contacts"), "motion_success_replay": replay.get("motion_success")}
    if same_structure:
        result["max_probability_difference"] = float(max((np.max(np.abs(np.subtract(a["probabilities"], b["probabilities"])))
                                                          for a, b in zip(steps_o, steps_r)), default=0.0))
        images = []
        for a, b in zip(steps_o, steps_r):
            x = np.asarray(Image.open(original_dir / a["image"]).convert("RGB"), dtype=np.int16)
            y = np.asarray(Image.open(replay_dir / b["image"]).convert("RGB"), dtype=np.int16)
            diff = np.abs(x - y)
            images.append({"view": a["view_id"], "max_abs_difference": int(diff.max()), "mean_abs_difference": float(diff.mean()),
                           "pixels_different": int((diff.max(axis=2) > 0).sum())})
        result["images"] = images
        moves = []
        for a, b in zip(steps_o, steps_r):
            if a["move"] and b["move"] and "planned_duration_s" in a["move"]:
                moves.append({"source": a["move"]["source"], "target": a["move"]["target"],
                              "plan_method": [a["move"]["plan_method"], b["move"]["plan_method"]],
                              "planned_duration_s": [a["move"]["planned_duration_s"], b["move"]["planned_duration_s"]],
                              "sim_execution_time_s": [a["move"]["sim_execution_time_s"], b["move"]["sim_execution_time_s"]],
                              "joint_path_length_rad": [a["move"]["joint_path_length_rad"], b["move"]["joint_path_length_rad"]]})
        result["moves"] = moves
        result["robot_sim_time_equal"] = bool(abs(original["robot_sim_time_s"] - replay["robot_sim_time_s"]) < 1e-9)
    return result


def replay_recorded_episode(base, robot, original: dict, directory: Path) -> dict:
    """Execute the moves of a recorded episode again, with the calls of ``r2_robot_baselines.run_episode`` in the same order
    (reposition to FRONT, capture, camera-pose check, move) but with the recorded action instead of a new policy decision.
    The planner and executor are deterministic, so the motion of the record is obtained again; the images are new renders."""
    from PIL import Image

    if robot.current_view_id != "FRONT":
        robot.phase = "reposition"
        try:
            if not robot.move_to("FRONT")["success"]:
                base.recover_to_front(robot)
        except Exception:
            base.recover_to_front(robot)
    robot.phase = "episode"
    directory.mkdir(parents=True, exist_ok=True)
    steps, failed = [], False
    for recorded in original["steps"]:
        image = robot.env.capture_rgb()
        Image.fromarray(image).save(directory / recorded["image"])
        camera_error = robot.camera_pose_error(recorded["view_id"])
        step = {"index": recorded["index"], "view_id": recorded["view_id"], "image": recorded["image"],
                "camera_position_error_m": camera_error[0], "camera_orientation_error_deg": camera_error[1], "move": None}
        steps.append(step)
        if recorded["move"] is None:
            break
        try:
            step["move"] = robot.move_to(recorded["move"]["target"])
        except Exception as error:
            step["move"] = {"source": recorded["view_id"], "target": recorded["move"]["target"], "success": False,
                            "failure_reasons": [getattr(error, "kind", "execution_error")], "error": f"{type(error).__name__}: {error}"}
        if not step["move"]["success"]:
            failed = True
            break
    if failed:
        base.recover_to_front(robot)
    replayed = {"episode_id": original["episode_id"], "replay_of_recorded_moves": True, "steps": steps}
    base.write_json(directory / "replay.json", replayed)
    return replayed


MOVE_FIELDS = ("plan_method", "n_waypoints", "planned_duration_s", "sim_execution_time_s", "joint_path_length_rad", "camera_path_length_m",
               "planned_min_world_clearance_m", "executed_min_world_clearance_m", "executed_min_self_clearance_m",
               "sim_max_tracking_error_rad", "physx_robot_scene_contacts", "final_camera_position_error_m", "success", "failure_reasons")


def compare_recorded_moves(original: dict, replayed: dict, original_dir: Path, replay_dir: Path) -> dict:
    """Recorded move summaries against the replayed ones, and the recorded inference images against the new renders."""
    from PIL import Image

    moves, images = [], []
    for a, b in zip(original["steps"], replayed["steps"]):
        x = np.asarray(Image.open(original_dir / a["image"]).convert("RGB"), dtype=np.int16)
        y = np.asarray(Image.open(replay_dir / b["image"]).convert("RGB"), dtype=np.int16)
        diff = np.abs(x - y)
        images.append({"view": a["view_id"], "max_abs_difference": int(diff.max()), "mean_abs_difference": float(diff.mean()),
                       "pixels_different": int((diff.max(axis=2) > 0).sum()), "camera_position_error_m": b["camera_position_error_m"]})
        if a["move"] is None:
            continue
        m, n = a["move"], b["move"] or {}
        entry = {"source": m.get("source"), "target": m.get("target")}
        for field in MOVE_FIELDS:
            entry[field] = [m.get(field), n.get(field)]
        executed = "sim_execution_time_s" in m
        entry["reproduced"] = bool(
            m.get("success") == n.get("success") and m.get("failure_reasons") == n.get("failure_reasons")
            and (not executed or (m["plan_method"] == n.get("plan_method") and m.get("n_waypoints") == n.get("n_waypoints")
                                  and abs(m["sim_execution_time_s"] - n["sim_execution_time_s"]) < 1e-9
                                  and abs(m["planned_duration_s"] - n["planned_duration_s"]) < 1e-6
                                  and abs(m["joint_path_length_rad"] - n["joint_path_length_rad"]) < 1e-6
                                  and m["physx_robot_scene_contacts"] == n["physx_robot_scene_contacts"])))
        moves.append(entry)
    done = [m for m in moves if m["sim_execution_time_s"][1] is not None]
    return {"episode_id": original["episode_id"], "views_original": original["views"], "views_replayed": [s["view_id"] for s in replayed["steps"]],
            "all_moves_reproduced": bool(all(m["reproduced"] for m in moves) and len(replayed["steps"]) == len(original["steps"])),
            "robot_sim_time_s_original": original.get("robot_sim_time_s"),
            "robot_sim_time_s_replay": float(sum(m["sim_execution_time_s"][1] for m in done)),
            "physx_contacts_replay": int(sum(m["physx_robot_scene_contacts"][1] for m in done)),
            "motion_success_replay": bool(all(m["success"][1] for m in moves)),
            "max_planned_duration_difference_s": float(max((abs(m["planned_duration_s"][0] - m["planned_duration_s"][1]) for m in done
                                                            if m["planned_duration_s"][0] is not None), default=0.0)),
            "max_joint_path_length_difference_rad": float(max((abs(m["joint_path_length_rad"][0] - m["joint_path_length_rad"][1]) for m in done
                                                               if m["joint_path_length_rad"][0] is not None), default=0.0)),
            "moves": moves, "images": images}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--preview-only", action="store_true", help="skip the replay; render one preview per condition at FRONT")
    parser.add_argument("--eye", type=float, nargs=3, default=OVERVIEW["eye_m"])
    parser.add_argument("--look-at", type=float, nargs=3, default=OVERVIEW["look_at_m"])
    parser.add_argument("--closed-loop", action="store_true",
                        help="re-run the episodes closed loop with the frozen worker and compare (no filming)")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="film these conditions only (one Isaac Sim process per condition: a third-person camera created for a\n"
                             "second environment of the same process rendered with a wrong pose or exposure)")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    case = dict(CASES[args.case])
    if args.conditions:
        case["conditions"] = {k: v for k, v in case["conditions"].items() if k in args.conditions}
    suffix = "__" + "_".join(case["conditions"])
    out = OUTPUT / args.case
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / f"record{'_closed_loop' if args.closed_loop else suffix + args.tag}.log", "w", encoding="utf-8")

    def log(message: str) -> None:
        log_file.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
        log_file.flush()

    s2 = load_stage2()
    base = s2.baselines()
    cfg = s2.vs.load_stage2_config(s2.vs.DEFAULT_STAGE2_CONFIG)
    item = next(o for o in base.dev_test_objects() if o["instance_id"] == case["instance_id"])
    git = base.git_state()
    app = s2.start_app()
    bridge = worker_log = env = None
    code = 0
    try:
        from PIL import Image

        import simulation.robot_arm.robot_views as rv
        from integration.live_policy import JsonWorkerBridge
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from simulation.robot_arm.camera_pose import look_at_rotation_usd, project_points_usd_camera, quat_wxyz_from_matrix
        from simulation.robot_arm.visual_shift_env import ShiftPandaEnv

        executions: list = []

        class RecordingExecutor(rv.TrajectoryExecutor):
            """The unchanged executor; it only keeps the result (times, commanded and measured joint samples)."""

            def execute(self, trajectory):
                result = super().execute(trajectory)
                executions.append(result)
                return result

        rv.TrajectoryExecutor = RecordingExecutor
        models = base.frozen_models()
        hashes = {"recognizer": base.sha(base.V3 / "recognizer" / "best.pt"),
                  "calibration": base.sha(base.V3 / "recognizer" / "calibration.json"),
                  "policies": {k: v["sha256"] for k, v in models.items()}}
        log(f"case {args.case}; git {git}; hashes {hashes}")
        comparisons, trajectories = [], {}

        # ------------------------------------------------------------------ optional: closed-loop re-run (no filming)
        if args.closed_loop:
            worker_log = open(out / "worker.log", "w", encoding="utf-8")
            bridge = JsonWorkerBridge([r"C:\Users\PC\miniconda3\python.exe", str(ROOT / "scripts" / "r2_robot_baselines.py"), "worker"], worker_log)
            for name, starts in case["conditions"].items():
                condition = cfg["conditions"][name]
                scene = s2.scene_for(cfg, condition["tabletop"])
                env = s2.make_env(app, base, cfg, condition["tabletop"], scene, item, ShiftPandaEnv)
                robot = s2.make_robot(env, cfg, condition["tabletop"], scene)
                for start in starts:
                    yaw = s2.start_yaw(base, item["instance_id"], start)
                    geometry = s2.configure_scene(env, robot, cfg, condition, yaw)
                    lighting = env.lighting_parameters()
                    for method in base.METHODS:
                        meta = {"instance_id": item["instance_id"], "class_name": item["class_name"],
                                "class_index": base.CLASS_NAMES.index(item["class_name"]), "stage_object": "dev_test",
                                "start_index": start, "start_yaw_deg": yaw, "object_yaw_deg": -yaw, "condition": name,
                                "tabletop": condition["tabletop"], "light_scale": lighting["light_scale"],
                                "dome_intensity": lighting["dome_intensity"], "key_intensity": lighting["key_intensity"],
                                "occluder_enabled": geometry is not None, "git_commit": git["commit"],
                                "git_tracked_files_modified": git["tracked_files_modified"], "replay_for_video": True,
                                "episode_id": f"{name}/{item['instance_id']}/start_{start:02d}/{method}",
                                "group_id": f"{item['instance_id']}_start_{start:03d}_{name}"}
                        directory = s2.episode_directory(out / "closed_loop_rerun", name, item["instance_id"], start, method)
                        executions.clear()
                        first_move = len(robot.moves)
                        episode = base.run_episode(robot, bridge, directory, method, meta)
                        executed = [m for m in robot.moves[first_move:] if m.get("moved")]
                        if len(executed) != len(executions):
                            raise RuntimeError("Recorded executions do not match the logged moves")
                        original_dir = s2.episode_directory(SOURCE, name, item["instance_id"], start, method)
                        original = json.loads((original_dir / "episode.json").read_text(encoding="utf-8"))
                        comparison = compare_episode(original, episode, original_dir, directory)
                        comparisons.append(comparison)
                        log(f"closed-loop re-run {comparison['episode_id']}: same={comparison['same_views_actions_predictions_termination']} "
                            f"views={'-'.join(episode['views'])} sim {comparison['robot_sim_time_s_original']} / {comparison['robot_sim_time_s_replay']} "
                            f"dp={comparison.get('max_probability_difference')}")
                env.close()
                env = None
                app.update()
            s2.tt.write_json(out / "closed_loop_rerun_comparison.json", {"case": args.case, "git": git, "model_sha256": hashes, "episodes": comparisons})
            bridge.close()
            bridge = None
            log("DONE (closed-loop re-run)")
            return 0

        # ------------------------------------------------------------------ pass 1: replay of the recorded moves
        if not args.preview_only:
            for name, starts in case["conditions"].items():
                condition = cfg["conditions"][name]
                scene = s2.scene_for(cfg, condition["tabletop"])
                env = s2.make_env(app, base, cfg, condition["tabletop"], scene, item, ShiftPandaEnv)
                robot = s2.make_robot(env, cfg, condition["tabletop"], scene)
                for start in starts:
                    yaw = s2.start_yaw(base, item["instance_id"], start)
                    s2.configure_scene(env, robot, cfg, condition, yaw)
                    for method in base.METHODS:
                        original_dir = s2.episode_directory(SOURCE, name, item["instance_id"], start, method)
                        original = json.loads((original_dir / "episode.json").read_text(encoding="utf-8"))
                        directory = s2.episode_directory(out / "replay", name, item["instance_id"], start, method)
                        executions.clear()
                        first_move = len(robot.moves)
                        replayed = replay_recorded_episode(base, robot, original, directory)
                        executed = [m for m in robot.moves[first_move:] if m.get("moved")]
                        if len(executed) != len(executions):
                            raise RuntimeError("Recorded executions do not match the logged moves")
                        comparison = compare_recorded_moves(original, replayed, original_dir, directory)
                        comparisons.append(comparison)
                        log(f"replayed {comparison['episode_id']}: moves reproduced={comparison['all_moves_reproduced']} "
                            f"sim {comparison['robot_sim_time_s_original']} / {comparison['robot_sim_time_s_replay']} contacts {comparison['physx_contacts_replay']}")
                        if start == case["start"] and method in FILM_METHODS:
                            moves = [(m, e) for m, e in zip(executed, executions) if m["phase"] == "episode"]
                            arrays = {}
                            for k, (m, e) in enumerate(moves):
                                arrays[f"move{k}_times"] = np.asarray(e.times)
                                arrays[f"move{k}_measured"] = np.asarray(e.measured)
                                arrays[f"move{k}_commanded"] = np.asarray(e.commanded)
                            arrays["q_front"] = np.asarray(robot.q_views["FRONT"], dtype=float)
                            np.savez(directory / "trajectory.npz", **arrays)
                            trajectories[(name, method)] = {"moves": [(m["source"], m["target"], np.asarray(e.measured), float(e.sim_time_s))
                                                                      for m, e in moves], "q_front": arrays["q_front"]}
                env.close()
                env = None
                app.update()
            s2.tt.write_json(out / f"replay_comparison{suffix}.json", {"case": args.case, "git": git, "model_sha256": hashes, "episodes": comparisons})

        # ------------------------------------------------------------------ pass 2: film
        eye, look_at = np.asarray(args.eye, dtype=float), np.asarray(args.look_at, dtype=float)
        rotation = look_at_rotation_usd(eye, look_at)
        ov_h, ov_w = OVERVIEW["resolution_hw"]
        start = case["start"]
        yaw = s2.start_yaw(base, item["instance_id"], start)
        film = {"case": args.case, "instance_id": item["instance_id"], "class_name": item["class_name"], "start_index": start,
                "start_yaw_deg": yaw, "fps": FPS, "overview": {**OVERVIEW, "eye_m": eye.tolist(), "look_at_m": look_at.tolist()},
                "git": git, "episodes": {}}
        for name in case["conditions"]:
            condition = cfg["conditions"][name]
            scene = s2.scene_for(cfg, condition["tabletop"])
            env = s2.make_env(app, base, cfg, condition["tabletop"], scene, item, ShiftPandaEnv)
            robot = s2.make_robot(env, cfg, condition["tabletop"], scene)
            geometry = s2.configure_scene(env, robot, cfg, condition, yaw)
            lighting = env.lighting_parameters()
            from pxr import Gf, UsdGeom

            camera_path = f"/World/DemoOverviewCamera_{name}"
            camera = RtxCamera(camera_path, tick_rate=30.0, positions=eye.astype(np.float32),
                               orientations=quat_wxyz_from_matrix(rotation).astype(np.float32))
            camera.camera.set_focal_lengths(OVERVIEW["focal_length_mm"] / 10.0)
            camera.camera.set_clipping_ranges(0.01, 100.0)

            def camera_pose_error():
                app.update()
                world = np.asarray(UsdGeom.Xformable(env._stage.GetPrimAtPath(camera_path)).ComputeLocalToWorldTransform(0), dtype=float).T
                return float(np.max(np.abs(world[:3, :3] - rotation))), float(np.max(np.abs(world[:3, 3] - eye)))

            if max(camera_pose_error()) > 1e-4:   # the constructor pose was not applied (seen for a second environment): author it in USD
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = rotation, eye
                xform = UsdGeom.Xformable(env._stage.GetPrimAtPath(camera_path))
                xform.ClearXformOpOrder()
                xform.AddTransformOp().Set(Gf.Matrix4d(*pose.T.flatten().tolist()))
                log(f"third-person camera pose authored in USD for {name}")
            if max(camera_pose_error()) > 1e-4:
                raise RuntimeError(f"Third-person camera is not at the requested pose: {camera_pose_error()}")
            overview = CameraSensor(camera, resolution=(ov_h, ov_w), annotators=["rgb"])
            half_fov = float(np.arctan(0.5 * 20.955 / scene.camera_focal_length_mm))

            def project(points):
                pixels, depth = project_points_usd_camera(points, eye, rotation, focal_length_mm=OVERVIEW["focal_length_mm"],
                                                          horizontal_aperture_mm=OVERVIEW["horizontal_aperture_mm"], width=ov_w, height=ov_h)
                return [[float(u), float(v), float(d)] for (u, v), d in zip(pixels, depth)]

            def grab(sensor, shape):
                frame, _ = sensor.get_data("rgb")
                if frame is None:
                    return None
                image = np.asarray(frame.numpy())
                return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8) if image.ndim == 3 and image.shape[:2] == shape and image.any() else None

            def render(q, warm=4):
                """Arm at q (no physics stepping of its own), a few render updates so that both images show this pose."""
                env.teleport(q, settle_steps=0)
                o = e = None
                for update in range(90):
                    env._apply_gravity_compensation()
                    app.update()
                    if update < warm:
                        continue
                    o, e = grab(overview, (ov_h, ov_w)), grab(env._sensor, tuple(scene.camera_resolution_hw))
                    if o is not None and e is not None:
                        return o, e
                raise RuntimeError("Cameras produced no image")

            def marker(q):
                pose = robot.kinematics.camera_pose(q)
                position, right, down, axis = pose[:3, 3], pose[:3, 0], pose[:3, 1], pose[:3, 2]
                reach = 0.16
                spread = reach * np.tan(half_fov)
                corners = [position + reach * axis + spread * (a * right + b * down) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
                return project([position, position + reach * axis, *corners])

            view_points = {v: project([robot.targets[v].camera_pose_optical[:3, 3]])[0] for v in robot.targets}
            scene_info = {"condition": name, "lighting": lighting, "occluder": geometry, "view_points_px": view_points,
                          "object_center_px": project([robot.center])[0], "infeasible_views": [v for v in view_points if v not in robot.q_views],
                          "camera_focal_length_mm": scene.camera_focal_length_mm}
            render(robot.q_views["FRONT"], warm=30)   # let the renderer converge on the new scene
            preview_o, preview_e = render(robot.q_views["FRONT"], warm=12)
            preview_dir = out / "preview"
            preview_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(preview_o).save(preview_dir / f"{name}{args.tag}_overview.png")
            Image.fromarray(preview_e).save(preview_dir / f"{name}{args.tag}_eye.png")
            s2.tt.write_json(preview_dir / f"{name}{args.tag}_scene.json", {**scene_info, "marker_px": marker(robot.q_views["FRONT"]),
                                                                           "overview": film["overview"]})
            log(f"preview {name} written; lighting {lighting}")
            for method in FILM_METHODS:
                if (name, method) not in trajectories:
                    continue
                data = trajectories[(name, method)]
                directory = out / "frames" / f"{name}__{method}"
                directory.mkdir(parents=True, exist_ok=True)
                for old in directory.glob("*.jpg"):
                    old.unlink()
                frames, index = [], 0

                def emit(q, kind, step, t):
                    nonlocal index
                    o, e = render(q)
                    Image.fromarray(o).save(directory / f"ov_{index:05d}.jpg", quality=95, subsampling=0)
                    Image.fromarray(e).save(directory / f"eye_{index:05d}.jpg", quality=95, subsampling=0)
                    frames.append({"index": index, "kind": kind, "step": step, "t": t, "marker_px": marker(q)})
                    index += 1

                q_obs = data["moves"][0][2][0] if data["moves"] else data["q_front"]
                emit(q_obs, "obs", 0, 0.0)
                for k, (source, target, measured, sim_time) in enumerate(data["moves"]):
                    count = int(np.floor(sim_time * FPS))
                    for f in range(1, count + 1):
                        row = min(len(measured) - 1, int(round(f / FPS / env.physics_dt)) - 1)   # sample k is the state after k+1 steps
                        emit(measured[row], "move", k, f / FPS)
                    emit(measured[-1], "obs", k + 1, 0.0)
                film["episodes"][f"{name}__{method}"] = {**scene_info, "method": method, "frames": frames,
                                                        "moves": [{"source": s, "target": t, "sim_time_s": d, "samples": len(m)}
                                                                  for s, t, m, d in data["moves"]]}
                log(f"filmed {name} {method}: {index} frames")
            overview.detach_annotators(overview.annotators)
            env.close()
            env = None
            app.update()
        if not args.preview_only:
            s2.tt.write_json(out / f"film{suffix}.json", film)
        log("DONE")
    except BaseException:
        log("EXCEPTION:\n" + traceback.format_exc())
        code = 1
    finally:
        if bridge is not None:
            bridge.close()
        if worker_log is not None:
            worker_log.close()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        app.close()
        log_file.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
