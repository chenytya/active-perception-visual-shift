"""Record an Isaac Sim demo video of closed-loop robot episodes (R2 Phase 2).

For one held-out object and start orientation, each listed policy runs a real closed-loop
episode with the frozen v3 models (same worker and rule as ``r2_robot_baselines.py``):
eye-in-hand RGB -> ResNet18 -> view selection -> planned robot motion -> next image -> final
class. Frames show a fixed overview camera, the eye-in-hand image, the fused class
probabilities, entropy and the chosen action. Frame capture adds render updates during
motion, so timings in the video are for illustration; metrics come from the baseline runs.

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_record_demo.py --output outputs\\r2_phase2_demo
    ffmpeg -y -framerate 30 -i outputs/r2_phase2_demo/frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p -crf 20 outputs/r2_phase2_demo/demo.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TITLES = {"fixed_sequence": "Fixed Sequence", "ppo_bc_nostop": "PPO-BC-NoSTOP", "bc_full": "Full BC", "random": "Random",
          "front_only": "FRONT only"}
REASONS = {"budget_exhausted": "4-view budget reached", "confidence_threshold": "confident enough (entropy <= 0.7)",
           "policy_stop": "policy chose STOP", "motion_failure": "motion failure", "no_legal_action": "no legal action"}


def baselines():
    spec = importlib.util.spec_from_file_location("r2_robot_baselines", ROOT / "scripts" / "r2_robot_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--object", default="ad739a02", help="dev_test instance-id suffix")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--policies", nargs="+", default=["fixed_sequence", "ppo_bc_nostop"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase2_demo")
    args = parser.parse_args()
    base = baselines()
    item = next(o for o in base.dev_test_objects() if o["instance_id"].endswith(args.object))
    frames = args.output / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("frame_*.png"):
        old.unlink()
    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]
    app = SimulationApp({"headless": True, "anti_aliasing": 0})
    bridge = robot = log = None
    try:
        import carb.settings

        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        from PIL import Image, ImageDraw, ImageFont

        from integration.live_policy import JsonWorkerBridge
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from policy.actions import Action
        from simulation.camera_views import CameraViewPlanner
        from simulation.dataset_protocol import make_capture_setup
        from simulation.robot_arm.camera_pose import look_at_rotation_usd, project_points_usd_camera, quat_wxyz_from_matrix
        from simulation.robot_arm.panda_env import PandaSixViewEnv, load_scene_config
        from simulation.robot_arm.robot_views import RobotViewEnvironment

        log = open(args.output / "worker.log", "w", encoding="utf-8")
        bridge = JsonWorkerBridge([str(base.DEFAULT_WORKER_PYTHON), str(ROOT / "scripts" / "r2_robot_baselines.py"), "worker"], log)
        config = replace(load_scene_config(), camera_resolution_hw=(512, 512))
        usd = base.BUNDLE / item["asset_path"]
        robot = RobotViewEnvironment(PandaSixViewEnv(app, config, object_spec={
            "usd_path": usd.as_posix(), "rotation_xyz_deg": tuple(item["pose_euler_xyz_deg"]),
            "max_dimension_m": base.OBJECT_MAX_DIMENSION_M}), config)
        env = robot.env
        env.teleport(robot.q_views["FRONT"], settle_steps=120)
        robot.current_view_id = "FRONT"
        setup = make_capture_setup(item["instance_id"], base.BASE_SEED + args.start, "iid_normal",
                                   start_index=args.start, start_count=base.START_COUNT)
        robot.set_mug_yaw(-setup.start_yaw_degrees)
        truth = base.CLASS_NAMES.index(item["class_name"])

        OV_W, OV_H = 704, 528
        eye, look = np.array([0.70, -0.69, 0.785]), np.array([-0.12, -0.08, 0.40])
        overview_rotation = look_at_rotation_usd(eye, look)
        overview_cam = RtxCamera("/World/OverviewCamera", tick_rate=30.0, positions=eye.astype(np.float32),
                                 orientations=quat_wxyz_from_matrix(overview_rotation).astype(np.float32))
        overview_cam.camera.set_focal_lengths(1.8)
        overview_cam.camera.set_clipping_ranges(0.01, 100.0)
        overview = CameraSensor(overview_cam, resolution=(OV_H, OV_W), annotators=["rgb"])

        bold = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 26)
        mid = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 19)
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 17)
        small = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 14)
        W, H, EYE = 1280, 720, 400
        last = {"overview": np.zeros((OV_H, OV_W, 3), np.uint8), "eye": np.zeros((512, 512, 3), np.uint8)}
        state = {"frame": 0, "policy": "", "status": "", "detail": "", "probs": None, "entropy": None, "views": [],
                 "observed": None, "highlight": False, "final": None}

        def grab(sensor, shape):
            frame, _ = sensor.get_data("rgb")
            if frame is None:
                return None
            image = np.asarray(frame.numpy())
            return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8) if image.ndim == 3 and image.shape[:2] == shape else None

        MARK = (0, 229, 255)
        half_fov = float(np.arctan(0.5 * 20.955 / config.camera_focal_length_mm))   # eye-in-hand camera half field of view

        def draw_camera_indicator(draw, origin) -> None:
            """Mark the eye-in-hand camera in the overview: mount position, optical axis and view cone.

            Drawn as a 2-D overlay from the measured joint state, so it follows the arm and adds nothing
            to the simulated scene (the eye-in-hand images are unaffected).
            """
            pose = robot.kinematics.camera_pose(env.get_joint_positions())   # optical frame: +Z is the viewing direction
            position, right, down, axis = pose[:3, 3], pose[:3, 0], pose[:3, 1], pose[:3, 2]
            reach, spread = 0.20, 0.20 * np.tan(half_fov)
            corners = [position + reach * axis + spread * (a * right + b * down) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            pixels, depth = project_points_usd_camera([position, position + reach * axis, *corners], eye, overview_rotation,
                                                      focal_length_mm=18.0, horizontal_aperture_mm=20.955, width=OV_W, height=OV_H)
            if np.any(depth <= 0.05):
                return
            pts = [(origin[0] + float(u), origin[1] + float(v)) for u, v in pixels]
            cam, tip, cone = pts[0], pts[1], pts[2:]
            for corner in cone:
                draw.line((cam, corner), fill=MARK, width=1)
            draw.line((*cone, cone[0]), fill=MARK, width=1)
            draw.line((cam, tip), fill=MARK, width=3)
            direction = np.array(tip) - np.array(cam)
            length = float(np.linalg.norm(direction))
            if length > 1e-6:
                unit = direction / length
                normal = np.array([-unit[1], unit[0]])
                head = [tip, tuple(np.array(tip) - 12 * unit + 6 * normal), tuple(np.array(tip) - 12 * unit - 6 * normal)]
                draw.polygon(head, fill=MARK)
            draw.ellipse((cam[0] - 6, cam[1] - 6, cam[0] + 6, cam[1] + 6), fill=MARK, outline=(10, 10, 10))
            label = "eye-in-hand camera"
            x, y = cam[0] + 10, cam[1] - 24
            box = draw.textbbox((x, y), label, font=small)
            draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=(10, 10, 10))
            draw.text((x, y), label, font=small, fill=MARK)

        def emit(count: int = 1) -> None:
            for _ in range(count):
                env._apply_gravity_compensation()
                app.update()
                o, e = grab(overview, (OV_H, OV_W)), grab(env._sensor, (512, 512))
                if o is not None:
                    last["overview"] = o
                if e is not None:
                    last["eye"] = e
                canvas = Image.new("RGB", (W, H), (24, 26, 30))
                draw = ImageDraw.Draw(canvas)
                draw.text((16, 10), f"Policy: {state['policy']}", font=bold, fill=(240, 240, 240))
                draw.text((16, 44), state["status"], font=mid, fill=(255, 210, 90) if state["highlight"] else (200, 205, 215))
                canvas.paste(Image.fromarray(last["overview"]), (16, 78))
                draw_camera_indicator(draw, (16, 78))
                draw.text((16, 78 + OV_H + 6), "Overview camera (visualization only)   |   cyan: eye-in-hand camera position, "
                          "viewing direction and view cone", font=small, fill=(150, 155, 165))
                shown = state["observed"] if state["observed"] is not None else last["eye"]
                x0 = W - 16 - 528
                canvas.paste(Image.fromarray(shown).resize((EYE, EYE), Image.BILINEAR), (x0, 78))
                if state["highlight"]:
                    draw.rectangle((x0 - 2, 76, x0 + EYE + 1, 78 + EYE + 1), outline=(255, 210, 90), width=3)
                draw.text((x0, 78 + EYE + 4), "Eye-in-hand RGB" + (" (image sent to the recognizer)" if state["observed"] is not None else " (live)"),
                          font=small, fill=(150, 155, 165))
                # Visited views, to the right of the eye image.
                vx = x0 + EYE + 14
                draw.text((vx, 78), "Views", font=mid, fill=(230, 230, 230))
                for i, view in enumerate(state["views"]):
                    draw.text((vx, 108 + 24 * i), f"{i + 1}. {view}", font=font, fill=(200, 205, 215))
                draw.text((vx, 108 + 24 * 4 + 8), "budget: 4", font=small, fill=(150, 155, 165))
                # Fused class probabilities.
                y0 = 78 + EYE + 30
                draw.text((x0, y0), "Fused class probabilities (frozen ResNet18, mean over views)", font=small, fill=(150, 155, 165))
                if state["probs"] is not None:
                    best = int(np.argmax(state["probs"]))
                    for i, (name, p) in enumerate(zip(base.CLASS_NAMES, state["probs"])):
                        y = y0 + 22 + 25 * i
                        colour = (90, 200, 120) if i == truth else (220, 120, 90) if i == best else (110, 130, 170)
                        draw.text((x0, y), name, font=font, fill=(240, 240, 240) if i == best else (170, 175, 185))
                        draw.rectangle((x0 + 78, y + 3, x0 + 78 + int(330 * p), y + 17), fill=colour)
                        draw.text((x0 + 78 + int(330 * p) + 6, y), f"{p:.2f}", font=small, fill=(200, 205, 215))
                    draw.text((x0, y0 + 22 + 25 * 6 + 4), f"entropy {state['entropy']:.2f} nats (stop threshold 0.70, after >= 2 views)   true class: {base.CLASS_NAMES[truth]} (green)",
                              font=small, fill=(150, 155, 165))
                draw.text((16, 78 + OV_H + 30), state["detail"], font=font, fill=(200, 205, 215))
                if state["final"]:
                    draw.text((16, 78 + OV_H + 58), state["final"], font=mid, fill=(120, 220, 140) if "CORRECT" in state["final"] else (235, 120, 100))
                canvas.save(frames / f"frame_{state['frame']:05d}.png")
                state["frame"] += 1

        original_step = env.step
        counter = {"n": 0}

        def stepping():
            original_step()
            counter["n"] += 1
            if counter["n"] % 4 == 0:
                emit()

        results = []
        for _ in range(30):
            env._apply_gravity_compensation()
            app.update()
        for method in args.policies:
            if robot.current_view_id != "FRONT":
                robot.phase = "reposition"
                robot.move_to("FRONT")
            robot.phase = "episode"
            bridge.request({"operation": "configure", "method": method,
                            "random_seed": base.random_scene_seed(item["instance_id"], args.start)})
            planner = CameraViewPlanner()
            planner.reset()
            state.update(policy=TITLES.get(method, method), status="Start at FRONT", detail=f"Object: unseen {item['class_name']} (held-out dev_test instance)",
                         probs=None, entropy=None, views=["FRONT"], observed=None, highlight=False, final=None)
            emit(30)
            views, reason = ["FRONT"], None
            while True:
                view = planner.current_view_id
                image = env.capture_rgb()
                path = args.output / f"{method}_{len(views) - 1:02d}_{view.lower()}.png"
                Image.fromarray(image).save(path)
                result = bridge.request({"operation": "observe", "image_path": str(path.resolve()),
                                         "current_view": list(planner.current_view), "history_mask": list(planner.history_mask),
                                         "legal_action_mask": [bool(v) for v in planner.legal_action_mask]})
                predicted = base.CLASS_NAMES[result["prediction"]]
                state.update(status=f"View {len(views)}: {view} - captured and recognized", observed=image, highlight=True,
                             probs=result["probabilities"], entropy=result["entropy"],
                             detail=f"Current belief: {predicted} (p = {max(result['probabilities']):.2f})")
                emit(45)
                if result["termination_reason"]:
                    reason = result["termination_reason"]
                    break
                action = Action(result["action"])
                state.update(detail=f"Current belief: {predicted} (p = {max(result['probabilities']):.2f})   ->   policy selects next view: {action.value}")
                emit(30)
                planner.step(action)
                state.update(status=f"Moving {view} -> {action.value} (collision-checked plan, PhysX execution)", observed=None, highlight=False)
                views.append(action.value)
                state["views"] = list(views)
                env.step = stepping
                try:
                    move = robot.move_to(action.value)
                except Exception as error:   # same rule as the baseline runs: a failed move ends the episode
                    move = {"success": False, "failure_reasons": [getattr(error, "kind", "execution_error")]}
                finally:
                    env.step = original_step
                if not move["success"]:
                    reason = "motion_failure"
                    state["detail"] = f"Move to {action.value} failed: {'+'.join(move['failure_reasons'])}"
                    break
                state["detail"] = (f"Arrived at {action.value}: {move['plan_method'].replace('_', '-')} plan, "
                                   f"{move['sim_execution_time_s']:.1f} s, {move['physx_robot_scene_contacts']} contacts")
                emit(8)
            correct = result["prediction"] == truth and reason != "motion_failure"
            state.update(status=f"Episode finished: {REASONS.get(reason, reason)}",
                         detail=f"{len(views)} views: {' > '.join(views)}",
                         final=f"Final classification: {base.CLASS_NAMES[result['prediction']]}  -  {'CORRECT' if correct else 'WRONG'}")
            emit(90)
            results.append({"method": method, "views": views, "prediction": base.CLASS_NAMES[result["prediction"]],
                            "correct": bool(correct), "termination_reason": reason, "final_entropy": result["entropy"]})
            print(f"EPISODE {json.dumps(results[-1])}", flush=True)
        (args.output / "demo.json").write_text(json.dumps({"object": item["instance_id"], "class_name": item["class_name"],
                                                            "start_index": args.start, "frames": state["frame"], "episodes": results,
                                                            "failed_moves": sum(not m["success"] for m in robot.moves)}, indent=2))
        print(f"FRAMES {state['frame']}", flush=True)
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


if __name__ == "__main__":
    main()
