"""Record two R2 Phase 3 demonstration videos (T2 standard worktable, stage 1 tabletop study).

Both videos reuse data already produced by ``r2_phase3_tabletop_feasibility.py run`` --
no transition is re-planned, no episode or experiment is re-run. The only live Isaac Sim
work is rendering: the arm is teleported to recorded joint configurations and the eye-in-hand
and overview cameras are captured, in the same recording style as ``scripts/r2_record_demo.py``
(cyan eye-in-hand camera marker, viewing direction and view cone drawn from the measured pose).

1. **T2 success** (``t2_success_demo.mp4``): the verified executed trajectory of the bowl
   ``...1aea27`` LEFT -> FRONT transition on T2 (RRT-Connect detour around the mug, 5 waypoints,
   0 PhysX contacts, logged clearance >= 28 mm). Every frame is a teleport to a joint
   configuration recorded in
   ``outputs/r2_phase3_tabletop/T2/.../transitions/left_to_front/executed_trajectory.csv``.
2. **T2 failure** (``t2_failure_demo.mp4``): the same bowl's CLOSER viewpoint on T2, which
   ``r2_phase3_tabletop_feasibility.py`` recorded as infeasible (19.9 mm clearance to the
   table, below the 20 mm world margin) -- 37 kinematic solutions exist, none passes the
   margin, so no transition was ever planned or executed for it. The arm is moved from the
   valid FRONT configuration to the stored (invalid) candidate joint configuration with a
   plain joint-space interpolation, for illustration only -- this path is not planned, not
   collision-checked and not executed by the experiment, and every frame says so.

Neither video writes into ``outputs/r2_phase3_tabletop/`` or ``docs/results/r2_phase3_tabletop/``.

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_demo_videos.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAIR_DIR = ROOT / "outputs" / "r2_phase3_tabletop" / "T2" / "objaverse_da0ddb490f214ed9a5c4afddad1aea27"
TRANSITION_DIR = PAIR_DIR / "transitions" / "left_to_front"
OUTPUT_DIR = ROOT / "outputs" / "r2_phase3_tabletop_demo"
MARK = (0, 229, 255)
RED = (235, 70, 70)
GREEN = (120, 220, 140)
W, H, EYE = 1280, 850, 440
OV_W, OV_H = 704, 528
FPS = 30


def main() -> int:
    import time
    import traceback

    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]   # Kit parses argv
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_file = open(OUTPUT_DIR / "demo.log", "w", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        log_file.write(line + "\n")
        log_file.flush()

    app = SimulationApp({"headless": True, "anti_aliasing": 0})
    env = None
    try:
        import carb.settings

        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        from PIL import Image, ImageDraw, ImageFont

        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from simulation.robot_arm.camera_pose import look_at_rotation_usd, project_points_usd_camera, quat_wxyz_from_matrix
        from simulation.robot_arm.kinematics import PandaKinematics
        from simulation.robot_arm.tabletop import load_phase3_config, read_trajectory
        from simulation.robot_arm.tabletop_env import TabletopPandaEnv

        log("imports ok")
        cfg = load_phase3_config()
        log("config loaded")
        scene = cfg.scene_config("T2")
        object_record = json.loads((PAIR_DIR / "object.json").read_text(encoding="utf-8"))
        views = json.loads((PAIR_DIR / "views.json").read_text(encoding="utf-8"))["views"]
        metrics = json.loads((TRANSITION_DIR / "motion_metrics.json").read_text(encoding="utf-8"))
        executed = read_trajectory(TRANSITION_DIR / "executed_trajectory.csv")
        collision = json.loads((TRANSITION_DIR / "collision_report.json").read_text(encoding="utf-8"))

        log(f"read {len(executed['sample'])} executed rows; closer clearance {views['CLOSER']['min_world_clearance_m']:.5f}")

        spec = {"usd_path": object_record["usd_path"], "rotation_xyz_deg": tuple(object_record["rotation_xyz_deg"]),
                "max_dimension_m": float(cfg.raw["objects"]["max_dimension_m"])}
        env = TabletopPandaEnv(app, scene, object_spec=spec)
        log(f"env loaded; mug_usd={env.mug_usd} object_scale={env.object_scale}")
        if env.mug_usd != object_record["usd_path"] or abs(env.object_scale - object_record["object_scale"]) > 1e-9:
            raise RuntimeError("Loaded object does not match the recorded Phase 3 run; refusing to film a different configuration")
        kinematics = PandaKinematics(world_to_base=scene.world_to_base, mount=scene.mount, finger_opening_m=scene.finger_opening_m)

        eye_pos, look_at = np.array(cfg.raw["overview_camera"]["eye_m"]), np.array(cfg.raw["overview_camera"]["look_at_m"])
        overview_rotation = look_at_rotation_usd(eye_pos, look_at)
        overview_cam = RtxCamera("/World/OverviewCamera", tick_rate=30.0, positions=eye_pos.astype(np.float32),
                                 orientations=quat_wxyz_from_matrix(overview_rotation).astype(np.float32))
        overview_cam.camera.set_focal_lengths(1.8)
        overview_cam.camera.set_clipping_ranges(0.01, 100.0)
        overview = CameraSensor(overview_cam, resolution=(OV_H, OV_W), annotators=["rgb"])
        log("overview camera ready")

        bold = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 26)
        mid = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 19)
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 17)
        small = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 14)
        half_fov = float(np.arctan(0.5 * 20.955 / scene.camera_focal_length_mm))

        def grab(sensor, shape):
            frame, _ = sensor.get_data("rgb")
            if frame is None:
                return None
            image = np.asarray(frame.numpy())
            return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8) if image.ndim == 3 and image.shape[:2] == shape else None

        def render(settle_steps=2):
            env.teleport(q_current[0], settle_steps=settle_steps)
            o = e = None
            for _ in range(60):
                env._apply_gravity_compensation()
                app.update()
                new_o = grab(overview, (OV_H, OV_W))
                new_e = grab(env._sensor, tuple(scene.camera_resolution_hw))
                o = new_o if new_o is not None else o
                e = new_e if new_e is not None else e
                if o is not None and e is not None:
                    break
            return o, e

        q_current = [None]

        def draw_camera_indicator(draw, origin) -> None:
            """Cyan eye-in-hand camera marker, viewing direction and view cone (``r2_record_demo.py`` style)."""
            pose = kinematics.camera_pose(q_current[0])
            position, right, down, axis = pose[:3, 3], pose[:3, 0], pose[:3, 1], pose[:3, 2]
            reach, spread = 0.20, 0.20 * np.tan(half_fov)
            corners = [position + reach * axis + spread * (a * right + b * down) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            pixels, depth = project_points_usd_camera([position, position + reach * axis, *corners], eye_pos, overview_rotation,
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

        def build_frame(title, status, status_color, detail_lines, eye_image, overview_image, banner=None, banner_color=None):
            canvas = Image.new("RGB", (W, H), (24, 26, 30))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 10), title, font=bold, fill=(240, 240, 240))
            draw.text((16, 44), status, font=mid, fill=status_color)
            canvas.paste(Image.fromarray(overview_image), (16, 78))
            draw_camera_indicator(draw, (16, 78))
            draw.text((16, 78 + OV_H + 6), "Overview camera (visualization only)  |  cyan: eye-in-hand camera position, "
                      "viewing direction and view cone", font=small, fill=(150, 155, 165))
            x0 = W - 16 - EYE
            canvas.paste(Image.fromarray(eye_image).resize((EYE, EYE), Image.BILINEAR), (x0, 78))
            draw.text((x0, 78 + EYE + 4), "Eye-in-hand RGB", font=small, fill=(150, 155, 165))
            # Detail lines run the full canvas width, below both panels (text is too long for the eye-panel column).
            y = 78 + max(OV_H, EYE) + 40
            for line, colour in detail_lines:
                draw.text((16, y), line, font=font, fill=colour)
                y += 26
            if banner:
                box_top = H - 72
                draw.rectangle((0, box_top, W, H), fill=(14, 14, 16))
                draw.rectangle((0, box_top, 6, H), fill=banner_color)
                for i, line in enumerate(banner):
                    draw.text((24, box_top + 10 + 24 * i), line, font=mid if i == 0 else font, fill=banner_color if i == 0 else (225, 225, 230))
            return canvas

        # ---------------------------------------------------------------- video 1: T2 success (verified executed)
        frames_dir = OUTPUT_DIR / "success_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for old in frames_dir.glob("*.png"):
            old.unlink()
        stride = max(1, round(120.0 / FPS))   # recorded at 120 Hz; subsample to the video frame rate
        rows = list(range(0, len(executed["sample"]), stride))
        if rows[-1] != len(executed["sample"]) - 1:
            rows.append(len(executed["sample"]) - 1)
        title = "R2 Phase 3 | T2 Standard Worktable (0.40 x 0.30 m) | bowl objaverse_...1aea27"
        detail_static = [
            (f"Transition: LEFT -> FRONT | planner: {metrics['planned']['plan_method']} ({metrics['planned']['n_waypoints']} waypoints)", (200, 205, 215)),
            (f"Planned min world clearance: {metrics['planned']['planned_min_world_clearance_m'] * 1000:.1f} mm  "
             f"(required >= {scene.planning['world_margin_m'] * 1000:.0f} mm)", (200, 205, 215)),
            (f"Executed min world clearance: {metrics['executed']['executed_min_world_clearance_m'] * 1000:.1f} mm "
             f"(closest: {metrics['executed']['executed_min_world_clearance_obstacle']})", (200, 205, 215)),
            (f"PhysX robot-scene contacts: {collision['executed']['physx_contacts']}", (200, 205, 215)),
            ("Source: outputs/r2_phase3_tabletop/T2/.../transitions/left_to_front/ (verified from the saved logs)", (150, 155, 165)),
        ]
        index = 0

        def emit_success(status, status_color, highlight_banner=None, repeats=1):
            nonlocal index
            o, e = render()
            for _ in range(repeats):
                canvas = build_frame(title, status, status_color, detail_static, e, o, banner=highlight_banner,
                                     banner_color=GREEN if highlight_banner else None)
                canvas.save(frames_dir / f"frame_{index:05d}.png")
                index += 1
            if index % 60 < repeats:
                log(f"  success video: {index} frames written ({status})")

        log(f"video 1 (success): {len(rows)} trajectory samples to replay")
        q_current[0] = np.array([executed[f"q{j}_rad"][0] for j in range(1, 8)])
        emit_success("Start: LEFT view (source configuration)", (200, 205, 215), repeats=FPS)
        for row in rows:
            q_current[0] = np.array([executed[f"q{j}_rad"][row] for j in range(1, 8)])
            t = executed["time_from_start_s"][row]
            emit_success(f"Executing recorded trajectory  (t = {t:5.2f} s, {int(row) + 1}/{len(executed['sample'])} samples)",
                         (200, 205, 215))
        emit_success("Arrived at FRONT", GREEN,
                     highlight_banner=["EXECUTED SUCCESSFULLY -- replayed from the verified Phase 3 log",
                                       f"0 PhysX contacts | executed min clearance {metrics['executed']['executed_min_world_clearance_m'] * 1000:.1f} mm"
                                       f" | tracking error <= {metrics['executed']['max_tracking_error_rad']:.4f} rad"],
                     repeats=FPS * 2)
        log(f"video 1 (success): {index} frames total; encoding")
        success_mp4 = OUTPUT_DIR / "t2_success_demo.mp4"
        encode(frames_dir, success_mp4)
        log(f"video 1 (success): encoded to {success_mp4}")

        # ---------------------------------------------------------------- video 2: T2 failure (rejected candidate)
        frames_dir = OUTPUT_DIR / "failure_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for old in frames_dir.glob("*.png"):
            old.unlink()
        closer = views["CLOSER"]
        q_front = np.asarray(views["FRONT"]["q"], dtype=float)
        q_closer = np.asarray(closer["q"], dtype=float)
        clearance_mm = closer["min_world_clearance_m"] * 1000
        margin_mm = scene.planning["world_margin_m"] * 1000
        title2 = "R2 Phase 3 | T2 Standard Worktable (0.40 x 0.30 m) | bowl objaverse_...1aea27"
        warn = (235, 180, 60)
        detail_reject = [
            (f"Candidate viewpoint: CLOSER | IK solutions found: {closer['kinematic_solutions']} (37)" if closer.get("kinematic_solutions") else
             "Candidate viewpoint: CLOSER", (200, 205, 215)),
            (f"Clearance to nearest obstacle ({closer['closest_obstacle']}): {clearance_mm:.1f} mm", warn),
            (f"Required world-collision margin: {margin_mm:.1f} mm  ->  {clearance_mm:.1f} mm < {margin_mm:.1f} mm, REJECTED", RED),
            ("No contact occurred -- the candidate is simply inside the required safety margin.", (150, 155, 165)),
            ("Source: outputs/r2_phase3_tabletop/T2/.../views.json (view-evaluation record; no planner or executor was run)", (150, 155, 165)),
        ]
        banner_reject = ["CANDIDATE VIEWPOINT -- NOT EXECUTED",
                         f"{clearance_mm:.1f} mm clearance < {margin_mm:.1f} mm required margin  |  no transition was planned or run"]
        index = 0

        def emit_reject(status, status_color, approach=False, repeats=1):
            nonlocal index
            o, e = render(settle_steps=2 if not approach else 0)
            for _ in range(repeats):
                top_banner = (["ILLUSTRATIVE ONLY -- straight-line joint interpolation, not a planned or validated path"]
                              if approach else None)
                canvas = build_frame(title2, status, status_color, detail_reject, e, o, banner=banner_reject, banner_color=RED)
                if top_banner:
                    draw = ImageDraw.Draw(canvas)
                    draw.rectangle((0, 0, W, 34), fill=(90, 60, 10))
                    draw.text((16, 7), top_banner[0], font=small, fill=warn)
                canvas.save(frames_dir / f"frame_{index:05d}.png")
                index += 1

        log(f"video 2 (failure): clearance {clearance_mm:.2f} mm vs {margin_mm:.2f} mm margin")
        q_current[0] = q_front
        emit_reject("Start: FRONT (valid, executed view)", (200, 205, 215), repeats=FPS)
        steps = FPS * 2
        for k in range(1, steps + 1):
            q_current[0] = q_front + (q_closer - q_front) * (k / steps)
            emit_reject(f"Moving toward the CLOSER candidate (illustration, {k}/{steps})", warn, approach=True)
        q_current[0] = q_closer
        emit_reject("Candidate configuration reached (never planned, never executed by Phase 3)", RED, repeats=FPS * 3)
        log(f"video 2 (failure): {index} frames total; encoding")
        failure_mp4 = OUTPUT_DIR / "t2_failure_demo.mp4"
        encode(frames_dir, failure_mp4)
        log(f"video 2 (failure): encoded to {failure_mp4}")

        log(f"SUCCESS_VIDEO {success_mp4}")
        log(f"FAILURE_VIDEO {failure_mp4}")
        print(f"SUCCESS_VIDEO {success_mp4}")
        print(f"FAILURE_VIDEO {failure_mp4}")
        return 0
    except BaseException:
        log("EXCEPTION:\n" + traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()
        log_file.close()


def encode(frames_dir: Path, output: Path) -> None:
    import subprocess

    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "frame_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(output)], check=True)


if __name__ == "__main__":
    raise SystemExit(main())
