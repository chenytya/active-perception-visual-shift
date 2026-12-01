"""R2 Phase 3, stage 1: tabletop environment generalization and motion validation.

For every tabletop environment of ``configs/r2_phase3_tabletop.yaml`` and every dev_test object,
this script validates object support, solves the six views, plans all 30 directed transitions,
executes them in Isaac Sim with the existing controller while recording the measured robot state at
every physics step, checks the executed path against the sphere collision model, and captures the
eye-in-hand image at every reached view. No recognizer or policy is loaded.

Isaac Sim (from the repository root)::

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_tabletop_feasibility.py run
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_tabletop_feasibility.py run --environments T0 T1_A

CPU planning only (nominal mug, no simulator; execution and visibility stay "not verified")::

    python scripts/r2_phase3_tabletop_feasibility.py run --cpu-only

Aggregate the saved logs (CPU)::

    python scripts/r2_phase3_tabletop_feasibility.py report --publish-results docs/results/r2_phase3_tabletop

Runs are resumable per environment-object pair. A run refuses to add to an output folder whose
provenance fingerprint differs, and it never overwrites a completed pair.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.camera_views import VIEW_IDS  # noqa: E402
from simulation.robot_arm.camera_pose import USD_TO_OPTICAL, make_transform, pose_error, project_points_usd_camera  # noqa: E402
from simulation.robot_arm.kinematics import IKSettings, PandaKinematics  # noqa: E402
from simulation.robot_arm.motion_planner import CollisionChecker, MotionPlanner, PlannerSettings, TrajectoryExecutor, obstacle_to_dict  # noqa: E402
from simulation.robot_arm import tabletop as tt  # noqa: E402

DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_tabletop"
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
CODE_FILES = (
    "scripts/r2_phase3_tabletop_feasibility.py", "simulation/robot_arm/tabletop.py", "simulation/robot_arm/tabletop_env.py",
    "simulation/robot_arm/camera_pose.py", "simulation/robot_arm/kinematics.py", "simulation/robot_arm/motion_planner.py",
    "simulation/robot_arm/panda_env.py", "simulation/camera_views.py", "policy/actions.py",
    "configs/r2_phase3_tabletop.yaml", "configs/r2_robot_arm.yaml", "configs/r2_panda_collision_spheres.yaml",
)


# --------------------------------------------------------------------------- provenance and resume

def text_sha(data: bytes) -> str:
    """SHA-256 with line endings normalized, so a checkout's CRLF/LF setting does not change it."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        return {"commit": commit, "working_tree_clean": not status, "status": status.splitlines()[:40]}
    except Exception as error:
        return {"commit": "unknown", "working_tree_clean": None, "status": [f"git unavailable: {error}"]}


def load_objects(cfg: tt.Phase3Config) -> list[dict]:
    """The dev_test instances of the frozen asset manifest, in the Phase 2 order. No other split is read."""
    spec = cfg.raw["objects"]
    manifest = json.loads((ROOT / spec["manifest"]).read_text(encoding="utf-8"))
    items = sorted((i for i in manifest["instances"] if i["split"] == spec["split"]),
                   key=lambda i: (CLASS_NAMES.index(i["class_name"]), i["instance_id"]))
    if spec["split"] != "dev_test":
        raise ValueError("This stage uses the dev_test objects only")
    return items


def nominal_object() -> dict:
    return {"instance_id": "nominal_ycb_025_mug", "class_name": "mug", "asset_path": None, "usd_sha256": None, "nominal": True}


def build_provenance(cfg: tt.Phase3Config, objects: list[dict], mode: str, transitions) -> dict:
    """Everything that defines a result: configs, code, assets, seeds, object set and run mode."""
    read = lambda path: (ROOT / path).read_bytes()   # noqa: E731
    details = {
        "phase": cfg.raw["phase"], "mode": mode,
        "files_sha256": {path: text_sha(read(path)) for path in CODE_FILES},
        "asset_manifest_sha256": text_sha(read(cfg.raw["objects"]["manifest"])),
        "objects_usd_sha256": {o["instance_id"]: o["usd_sha256"] for o in objects},
        "environments": {k: list(v.size_xy_m) for k, v in cfg.environments.items()},
        "seeds": cfg.raw["seeds"], "transition_selection": "all_30" if transitions is None else sorted(transitions),
    }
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


def pair_directories(out: Path) -> list[Path]:
    return sorted(p.parent for p in out.glob("*/*/object.json")) if out.exists() else []


def check_resume(out: Path, provenance: dict) -> None:
    """Refuse to add results to a folder produced by a different experiment definition."""
    record = out / "provenance.json"
    existing = pair_directories(out)
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["fingerprint"] != provenance["fingerprint"]:
            raise SystemExit("Refusing to resume: this output folder was produced by a different experiment definition.\n"
                             f"  differing: {provenance_differences(saved, provenance)}\n  use a new --output folder.")
        for summary in out.glob("*/*/pair_summary.json"):
            if json.loads(summary.read_text(encoding="utf-8")).get("provenance_fingerprint") != provenance["fingerprint"]:
                raise SystemExit(f"Refusing to resume: {summary} has a different provenance fingerprint")
    elif existing:
        raise SystemExit("Refusing to resume: the output folder has results but no provenance.json, so its configuration, "
                         "assets and code cannot be checked. Use a new --output folder.")
    else:
        out.mkdir(parents=True, exist_ok=True)
        tt.write_json(record, {**provenance, "git": git_state(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})


def set_aside_incomplete(out: Path, pair_dir: Path, stamp: str) -> Path | None:
    """A pair folder without ``pair_summary.json`` is an interrupted attempt: keep it, out of the way."""
    if not pair_dir.exists():
        return None
    destination = out / "_incomplete" / stamp / pair_dir.parent.name / pair_dir.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(pair_dir), str(destination))
    return destination


def versions() -> dict:
    import PIL
    import yaml

    out = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
           "pyyaml": yaml.__version__, "pillow": PIL.__version__}
    try:
        from isaacsim.core.version import get_version

        out["isaac_sim"] = ".".join(str(v) for v in get_version()[:3] if str(v) != "")
        out["isaac_sim_version_tuple"] = [str(v) for v in get_version()]
    except Exception:
        out["isaac_sim"] = None
    return out


# --------------------------------------------------------------------------- one environment-object pair

def save_png(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def failure_record(env_id, item, source, target, stage, kind, message, *, last_state=None, obstacle=None,
                   min_clearance=None, execution_started=False) -> dict:
    assert kind in tt.FAILURE_TYPES, kind
    return {"env_id": env_id, "instance_id": item["instance_id"], "class_name": item["class_name"], "source": source,
            "target": target, "failure_stage": stage, "failure_type": kind, "error_message": message,
            "last_valid_robot_state_rad": last_state, "collision_obstacle": obstacle, "min_clearance_m": min_clearance,
            "execution_started": bool(execution_started)}


def camera_intrinsics(cfg: tt.Phase3Config, scene) -> dict:
    height, width = scene.camera_resolution_hw
    return {"focal_length_mm": float(scene.camera_focal_length_mm),
            "horizontal_aperture_mm": float(cfg.raw["camera"]["horizontal_aperture_mm"]), "width": int(width), "height": int(height)}


def capture_at_view(env, checker, cfg, scene, target, center, points, q_expected=None) -> tuple[np.ndarray, dict, np.ndarray]:
    """RGB image, the camera pose at capture time with its error, and the geometric visibility for that pose."""
    image = env.capture_rgb()
    usd = env.camera_world_pose_usd()
    position, orientation = pose_error(make_transform(usd[:3, :3] @ USD_TO_OPTICAL, usd[:3, 3]), target.camera_pose_optical)
    q = env.get_joint_positions()
    geometric = tt.geometric_visibility(
        points, usd[:3, 3], usd[:3, :3], **camera_intrinsics(cfg, scene), center=center,
        table_bounds=tt.table_box_bounds(scene), robot_sphere_centers=checker.sphere_positions(q),
        robot_sphere_radii=checker.world_spheres.radii, max_points=int(cfg.raw["visibility"]["sample_points"]))
    record = {"camera_position_world_m": usd[:3, 3].tolist(), "camera_rotation_usd_world": usd[:3, :3].tolist(),
              "target_camera_position_world_m": target.camera_position.tolist(),
              "camera_position_error_m": position, "camera_orientation_error_deg": orientation,
              "joint_positions_rad": q.tolist(), "image_mean_rgb": image.reshape(-1, 3).mean(axis=0).tolist(),
              "geometric_visibility": geometric}
    if q_expected is not None:
        record["joint_error_rad"] = float(np.max(np.abs(q - np.asarray(q_expected))))
    return image, record, usd


def table_contact_control(env, kinematics, checker, planner, q_start, scene, reference_half, rng_seed: int, log) -> dict:
    """Positive control: drive the arm into the tabletop on purpose and require a PhysX contact with the table prim.

    The goal's deepest table penetration is required to lie outside the Phase 2 pedestal footprint when the
    tabletop is larger, so the control exercises the part of the collider that this environment adds.
    """
    rng = np.random.default_rng(rng_seed)
    table = next(o for o in checker.obstacles if o.name == "table")
    radii = checker.world_spheres.radii
    half = np.asarray(scene.table_half_extents_xy_m)
    larger = bool(np.any(half > np.asarray(reference_half) + 1e-9))
    goal = None
    for _ in range(20000):
        q = np.clip(q_start + rng.normal(0.0, 0.45, 7), kinematics.lower + 0.05, kinematics.upper - 0.05)
        spheres = checker.sphere_positions(q)
        depth = table.signed_distance(spheres) - radii
        index = int(np.argmin(depth))
        if depth[index] > -0.03:
            continue
        outside_reference = bool(np.any(np.abs(spheres[index][:2] - np.asarray(scene.mug_position_xy)) > np.asarray(reference_half)))
        if larger and not outside_reference:
            continue
        report = checker.check(q)
        if report.min_self_clearance_m > 0.0 and set(report.world_collisions) == {"table"}:
            goal = (q, float(depth[index]), spheres[index].tolist())
            break
    if goal is None:
        return {"status": "no colliding goal found", "detected": False}
    env.teleport(q_start, settle_steps=60)
    env.start_contact_monitor()
    TrajectoryExecutor(env, max_settle_steps=60).execute(planner.time_parameterize([q_start, goal[0]]))
    contacts = env.stop_contact_monitor()
    touching = [c for c in contacts if c["min_separation_m"] <= 0.0]
    colliders = sorted({c["scene_collider"] for c in touching})
    result = {"status": "run", "goal_q": goal[0].tolist(), "sphere_model_table_penetration_m": goal[1],
              "deepest_sphere_position_m": goal[2], "goal_outside_phase2_pedestal_footprint": larger,
              "physx_touching_contacts": len(touching), "physx_scene_colliders": colliders,
              "detected": any(c.endswith("/Table") for c in colliders)}
    log(f"  contact positive control: sphere model {goal[1]:.3f} m into the table at {np.round(goal[2], 3).tolist()}; "
        f"PhysX touching contacts {len(touching)} with {colliders}; detected={result['detected']}")
    env.teleport(q_start, settle_steps=120)
    return result


def annotate_overview(image, rotation, cfg, scene, kinematics, q, center, targets, views, paths, title) -> np.ndarray:
    """2-D overlay on the third-person screenshot: camera mount, viewing direction, target object, views, executed paths."""
    from PIL import Image, ImageDraw

    overview = cfg.raw["overview_camera"]
    height, width = overview["resolution_hw"]
    eye = np.asarray(overview["eye_m"], dtype=float)

    def project(points):
        pixels, depth = project_points_usd_camera(points, eye, rotation, focal_length_mm=float(overview["focal_length_mm"]),
                                                  horizontal_aperture_mm=20.955, width=width, height=height)
        return [(float(u), float(v)) for u, v in pixels], depth

    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for path in paths:                                           # executed camera paths (measured)
        pixels, depth = project(path)
        if np.all(depth > 0.05) and len(pixels) > 1:
            draw.line(pixels, fill=(255, 150, 0), width=2)
    for view in VIEW_IDS:                                        # the six target camera positions
        (pixel,), depth = project([targets[view].camera_position])
        if depth[0] <= 0.05:
            continue
        color = (60, 220, 90) if views[view]["feasible"] else (235, 60, 60)
        draw.ellipse((pixel[0] - 5, pixel[1] - 5, pixel[0] + 5, pixel[1] + 5), outline=color, width=2)
        draw.text((pixel[0] + 7, pixel[1] - 6), view, fill=color)
    (pixel,), depth = project([center])                          # target object
    if depth[0] > 0.05:
        draw.line((pixel[0] - 8, pixel[1], pixel[0] + 8, pixel[1]), fill=(255, 235, 0), width=2)
        draw.line((pixel[0], pixel[1] - 8, pixel[0], pixel[1] + 8), fill=(255, 235, 0), width=2)
        draw.text((pixel[0] + 9, pixel[1] + 4), "target object", fill=(255, 235, 0))
    pose = kinematics.camera_pose(q)                             # eye-in-hand camera: mount position and optical axis
    (cam, tip), depth = project([pose[:3, 3], pose[:3, 3] + 0.15 * pose[:3, 2]])
    if np.all(depth > 0.05):
        draw.line((cam, tip), fill=(0, 229, 255), width=3)
        draw.ellipse((cam[0] - 6, cam[1] - 6, cam[0] + 6, cam[1] + 6), fill=(0, 229, 255), outline=(10, 10, 10))
        draw.text((cam[0] + 9, cam[1] - 16), "eye-in-hand camera", fill=(0, 229, 255))
    draw.rectangle((0, 0, width, 34), fill=(12, 12, 14))
    draw.text((8, 4), title, fill=(235, 235, 235))
    draw.text((8, 18), "cyan: camera mount + viewing direction   yellow: target object   green/red: view feasible / not   "
                       "orange: executed camera paths", fill=(170, 175, 185))
    return np.asarray(canvas)


def run_pair(app, cfg: tt.Phase3Config, env_id: str, item: dict, pair_dir: Path, provenance: dict, args, log,
             run_contact_control: bool) -> dict:
    raw = cfg.raw
    scene = cfg.scene_config(env_id)
    environment = cfg.environments[env_id]
    started = time.time()
    kinematics = PandaKinematics(world_to_base=scene.world_to_base, mount=scene.mount, finger_opening_m=scene.finger_opening_m)
    summary = {"env_id": env_id, "environment_name": environment.name, "tabletop_size_xy_m": list(environment.size_xy_m),
               "instance_id": item["instance_id"], "class_name": item["class_name"],
               "provenance_fingerprint": provenance["fingerprint"], "mode": "cpu_only" if app is None else "isaac_sim",
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "views": None, "visibility": {}, "captures": [],
               "transitions": [], "failures": []}
    env = None
    try:
        object_cfg = raw["objects"]
        if app is not None:
            from simulation.robot_arm.tabletop_env import TabletopPandaEnv

            usd = Path(object_cfg["asset_root"]) / item["asset_path"]
            checksum = tt.file_sha256(usd)
            if checksum != item["usd_sha256"]:
                raise RuntimeError(f"USD checksum changed: {item['instance_id']}")
            spec = {"usd_path": usd.as_posix(), "rotation_xyz_deg": tuple(item["pose_euler_xyz_deg"]),
                    "max_dimension_m": float(object_cfg["max_dimension_m"])}
            env = TabletopPandaEnv(app, scene, object_spec=spec)
            if abs(float(object_cfg["yaw_deg"])) > 1e-12:
                env.set_mug_yaw(float(object_cfg["yaw_deg"]))
            points, triangles = env.object_mesh()
            reference, radial = env.reference_bounds, env.object_radial_extent
            simulator_bounds = env.scene_prim_bounds()
            geometry_source = "simulator mesh points"
            object_record = {"usd_path": usd.as_posix(), "usd_sha256": checksum, "object_scale": env.object_scale,
                             "rotation_xyz_deg": list(spec["rotation_xyz_deg"]), "yaw_deg": env.mug_yaw_deg,
                             "mesh_points": int(len(points)), "mesh_triangles": int(len(triangles))}
        else:
            size = np.asarray(scene.mug_nominal_size_m)
            x, y = scene.mug_position_xy
            lower = np.array([x - size[0] / 2, y - size[1] / 2, scene.table_top_height_m])
            grid = np.array([[a, b, c] for a in np.linspace(0, 1, 5) for b in np.linspace(0, 1, 5) for c in (0.0, 1.0)])
            points, triangles = lower + grid * size, None
            reference, radial, simulator_bounds = None, None, {}
            geometry_source = "nominal bounding box of the configured mug (no simulator)"
            object_record = {"usd_path": None, "usd_sha256": None, "object_scale": 1.0,
                             "rotation_xyz_deg": list(scene.mug_rotation_xyz_deg), "yaw_deg": 0.0}

        center, radius = scene.view_geometry(reference)
        center = np.asarray(center, dtype=float)
        targets = scene.view_targets(center, radius)
        obstacles = scene.obstacles(reference, radial)
        planning = scene.planning
        checker = CollisionChecker(kinematics, obstacles, world_margin_m=float(planning.get("world_margin_m", 0.02)),
                                   self_margin_m=float(planning.get("self_margin_m", 0.005)))
        planner = MotionPlanner(checker, PlannerSettings(**{k: v for k, v in planning.items()
                                                            if k in PlannerSettings.__dataclass_fields__}))
        consistency = tt.geometry_consistency(scene, obstacles, simulator_bounds.get("table"))
        if env is not None:
            consistency["simulator_table_has_physx_collider"] = env.scene_prim_has_collider("table")
            consistency["consistent"] = consistency["consistent"] and consistency["simulator_table_has_physx_collider"]
        support_cfg = raw["support"]
        support = tt.support_report(points, scene, contact_band_m=float(support_cfg["contact_band_m"]),
                                    height_tolerance_m=float(support_cfg["height_tolerance_m"]),
                                    min_edge_margin_m=float(support_cfg["min_edge_margin_m"]),
                                    other_obstacles=[o for o in obstacles if o.name not in ("table", "mug")])
        object_record.update(
            instance_id=item["instance_id"], class_name=item["class_name"], geometry_source=geometry_source,
            position_m=support["bounding_box_center_m"], bounds_m=support["bounds_m"], size_m=support["size_m"],
            object_center_m=center.tolist(), view_radius_m=float(radius), radial_extent_m=radial,
            collision_geometry=obstacle_to_dict(next(o for o in obstacles if o.name == "mug")), support=support)
        scene_record = {
            "env_id": env_id, "name": environment.name, "tabletop_size_xy_m": list(environment.size_xy_m),
            "table_top_height_m": scene.table_top_height_m, "table_bounds_m": [v.tolist() for v in tt.table_box_bounds(scene)],
            "object_placement": "center", "robot_base_position_m": list(scene.base_position_m), "robot_base_yaw_deg": scene.base_yaw_deg,
            "camera_mount_hand_to_optical": scene.mount.hand_to_optical.tolist(), "camera_intrinsics": camera_intrinsics(cfg, scene),
            "view_radius_scale": scene.view_radius_scale, "planning": dict(scene.planning), "ik": dict(raw["ik"]),
            "validation": dict(scene.validation), "execution": dict(raw["execution"]),
            "static_obstacles": [obstacle_to_dict(o) for o in obstacles if o.name != "mug"], "geometry_consistency": consistency,
            "simulator_prim_bounds_m": simulator_bounds,
            "simulator": env.scene_parameters() if env is not None else tt.NOT_VERIFIED,
        }
        pair_dir.mkdir(parents=True, exist_ok=True)
        tt.write_json(pair_dir / "object.json", object_record)
        tt.write_json(pair_dir / "scene_config.json", scene_record)
        if not (pair_dir.parent / "scene_config.json").exists():
            tt.write_json(pair_dir.parent / "scene_config.json", {**scene_record, "simulator": None,
                                                                 "note": "environment-level copy written with the first object; "
                                                                         "each object folder has its own scene_config.json"})
        summary.update(object=object_record, support=support, geometry_consistency=consistency)
        log(f"  object size {np.round(support['size_m'], 3).tolist()} center {np.round(center, 4).tolist()} radius {radius:.4f}; "
            f"supported={support['supported']} support margin {support['support_margin_m']:.4f} m "
            f"(footprint {support['footprint_margin_m']:.4f} m); geometry consistent={consistency['consistent']}")
        if not consistency["planner_matches_config"] or consistency["simulator_matches_config"] is False:
            raise RuntimeError(f"Tabletop geometry is inconsistent: {consistency}")

        if not support["supported"]:
            summary["failures"].append(failure_record(env_id, item, None, None, "object_support", "object_support_failure",
                                                      f"support checks failed: {support['failed_checks']}",
                                                      min_clearance=support["support_margin_m"]))
            return finish_pair(summary, pair_dir, started, log)

        # ---- six views
        documented = {v: np.asarray(scene.raw["views"]["start_configurations"][v], dtype=float) for v in VIEW_IDS}
        ik = raw["ik"]
        views = tt.evaluate_views(kinematics, checker, targets, documented, center, ik_settings=IKSettings(),
                                  global_random_seeds=int(ik["global_random_seeds"]), rng_seed=int(ik["rng_seed"]),
                                  max_optical_axis_error_deg=float(ik["max_optical_axis_error_deg"]))
        summary["views"] = views
        q_views = {v: np.asarray(views[v]["q"]) for v in VIEW_IDS}
        vis_cfg = raw["visibility"]
        for view in VIEW_IDS:
            record = views[view]
            log(f"  view {view:6s}: feasible={record['feasible']} source={record['ik_source'].split('_')[0]} "
                f"world {record['min_world_clearance_m']:.4f} m ({record['closest_obstacle']}) self {record['min_self_clearance_m']:.4f} m "
                f"limit margin {record['joint_limit_margin_rad']:.3f} rad change {record['change_from_documented_rad']:.3f} rad"
                + (f" [{record['failure_type']}: {record['failure_reason']}]" if record["failure_type"] else ""))
            if not record["feasible"]:
                summary["failures"].append(failure_record(
                    env_id, item, None, view, "view", record["failure_type"], record["failure_reason"],
                    obstacle=record["closest_obstacle"], min_clearance=record["min_world_clearance_m"]))
                summary["visibility"][view] = {"status": tt.NOT_VERIFIED, "reasons": ["view not reachable"]}
                continue
            if env is None:
                summary["visibility"][view] = {"status": tt.NOT_VERIFIED, "reasons": ["no simulator"]}
                continue
            env.teleport(q_views[view], settle_steps=120)
            image, capture, usd = capture_at_view(env, checker, cfg, scene, targets[view], center, points, q_views[view])
            save_png(pair_dir / "six_views" / f"{view.lower()}.png", image)
            silhouette = tt.silhouette_masks(points, triangles, usd[:3, 3], usd[:3, :3], **camera_intrinsics(cfg, scene))
            mask = silhouette.pop("mask")
            # Three more renders from the same pose: without the object, and the object alone / nothing with
            # the table, mount and robot hidden (reference for what the object looks like unobstructed).
            env.set_object_visible(False)
            hidden = env.capture_rgb()
            env.set_scene_visible(False)
            empty = env.capture_rgb()
            env.set_object_visible(True)
            alone = env.capture_rgb()
            env.set_scene_visible(True)
            save_png(pair_dir / "six_views" / f"{view.lower()}_without_object.png", hidden)
            save_png(pair_dir / "six_views" / f"{view.lower()}_object_alone.png", alone)
            image_check = tt.image_visibility(image, hidden, mask, object_alone=alone, empty_scene=empty,
                                              threshold=int(vis_cfg["image_difference_threshold"]))
            image_check["pose_drift_during_renders_rad"] = float(np.max(np.abs(env.get_joint_positions() - np.asarray(capture["joint_positions_rad"]))))
            verdict = tt.judge_visibility(capture["geometric_visibility"], silhouette, image_check,
                                          min_silhouette_fraction_in_image=float(vis_cfg["min_silhouette_fraction_in_image"]),
                                          min_image_visible_fraction=float(vis_cfg["min_image_visible_fraction"]))
            summary["visibility"][view] = {**verdict, "geometric": capture["geometric_visibility"], "silhouette": silhouette,
                                           "image_based": image_check}
            summary["captures"].append({"view_id": view, "context": "view_verification", "image": f"six_views/{view.lower()}.png",
                                        **{k: v for k, v in capture.items() if k != "geometric_visibility"}})
            if verdict["status"] == "failed":
                summary["failures"].append(failure_record(env_id, item, None, view, "visibility", "visibility_failure",
                                                          "; ".join(verdict["reasons"]), last_state=capture["joint_positions_rad"]))
            log(f"         capture pose err {capture['camera_position_error_m'] * 1000:.2f} mm / {capture['camera_orientation_error_deg']:.3f} deg; "
                f"in-FOV points {capture['geometric_visibility']['fraction_points_in_fov']:.3f}, silhouette in image "
                f"{silhouette['silhouette_fraction_in_image']:.3f}, image-visible {image_check['image_visible_fraction']:.3f} "
                f"(alone {image_check['object_alone_visible_fraction']:.3f}, unobstructed {image_check['unobstructed_fraction']:.3f}) "
                f"-> visibility {verdict['status']}")
        tt.write_json(pair_dir / "views.json", {"views": views, "visibility": summary["visibility"]})

        # ---- 30 directed transitions
        validation, execution_cfg = scene.validation, raw["execution"]
        pos_tol = float(validation.get("final_position_tolerance_m", 0.005))
        rot_tol = float(validation.get("final_orientation_tolerance_deg", 1.0))
        contact_tol = float(validation.get("physx_contact_separation_m", 0.0))
        pairs = [p for p in tt.PAIRS if args.transitions is None or f"{p[0]}:{p[1]}" in args.transitions]
        camera_paths = {}
        for source, target in pairs:
            name = tt.transition_name(source, target)
            directory = pair_dir / "transitions" / name
            row = {"env_id": env_id, "instance_id": item["instance_id"], "class_name": item["class_name"], "source": source,
                   "target": target, "stage_reached": "view", "plan_valid": False, "execution_started": False, "success": False,
                   "failure_types": [], "failure_reason": "",
                   "source_change_from_documented_rad": views[source]["change_from_documented_rad"],
                   "target_change_from_documented_rad": views[target]["change_from_documented_rad"],
                   "source_ik_source": views[source]["ik_source"], "target_ik_source": views[target]["ik_source"]}
            metrics = {"env_id": env_id, "instance_id": item["instance_id"], "source": source, "target": target,
                       "source_q_rad": views[source]["q"], "target_q_rad": views[target]["q"], "execution_started": False, "logs": {}}
            collision = {"planned": None, "executed": tt.NOT_VERIFIED, "note": "planned and executed clearances are computed "
                         "separately; the planned value is never used for the executed path"}
            failures = []
            blocked = [v for v in (source, target) if not views[v]["feasible"]]
            if blocked:
                view = blocked[0]
                failures.append(failure_record(env_id, item, source, target, "transition_blocked_by_view", views[view]["failure_type"],
                                               f"no valid configuration for {view}: {views[view]['failure_reason']}",
                                               obstacle=views[view]["closest_obstacle"],
                                               min_clearance=views[view]["min_world_clearance_m"]))
            else:
                planned = tt.plan_transition(planner, q_views[source], q_views[target])
                record = planned["record"]
                row.update({k: v for k, v in record.items() if k not in ("failure_type", "failure_reason", "planned_first_invalid")})
                row["stage_reached"] = "planning"
                trajectory = planned["trajectory"]
                metrics.update(planned=record)
                if planned["plan"].success:
                    metrics["planned_waypoints_rad"] = [np.asarray(q).tolist() for q in planned["plan"].path]
                    tt.write_planned_trajectory(directory / "planned_trajectory.csv", trajectory)
                    metrics["logs"]["planned"] = {"file": "planned_trajectory.csv", "rows": int(len(trajectory.times)),
                                                  "sha256": tt.file_sha256(directory / "planned_trajectory.csv")}
                    collision["planned"] = {"collision_free": record["planned_collision_free"],
                                            "within_joint_limits": record["planned_within_joint_limits"],
                                            "min_world_clearance_m": record["planned_min_world_clearance_m"],
                                            "min_self_clearance_m": record["planned_min_self_clearance_m"],
                                            "world_margin_m": checker.world_margin_m, "self_margin_m": checker.self_margin_m,
                                            "dense_samples": record["dense_check_samples"], "first_invalid": record["planned_first_invalid"]}
                if record["failure_type"]:
                    bad = record.get("planned_first_invalid") or {}
                    failures.append(failure_record(env_id, item, source, target, "planning", record["failure_type"],
                                                   record["failure_reason"], last_state=views[source]["q"],
                                                   obstacle=bad.get("closest_obstacle"), min_clearance=bad.get("min_world_clearance_m")))
                else:
                    row.update(plan_valid=True, stage_reached="planned")
                    if env is not None:
                        env.teleport(q_views[source], settle_steps=int(execution_cfg["teleport_settle_steps"]))
                        result = tt.execute_transition(
                            env, kinematics, checker, trajectory, targets[target].camera_pose_optical,
                            settle_tolerance_rad=float(execution_cfg["settle_tolerance_rad"]), position_tolerance_m=pos_tol,
                            orientation_tolerance_deg=rot_tol, contact_separation_m=contact_tol)
                        executed = result["metrics"]
                        executed["start_joint_error_rad"] = float(np.max(np.abs(result["start_q"] - q_views[source])))
                        row.update(execution_started=True, stage_reached="executed")
                        tt.write_executed_trajectory(directory / "executed_trajectory.csv", result["rows"])
                        metrics["logs"]["executed"] = {"file": "executed_trajectory.csv", "rows": len(result["rows"]),
                                                       "sha256": tt.file_sha256(directory / "executed_trajectory.csv")}
                        usd = env.camera_world_pose_usd()
                        usd_error = pose_error(make_transform(usd[:3, :3] @ USD_TO_OPTICAL, usd[:3, 3]),
                                               targets[target].camera_pose_optical)
                        executed.update(usd_camera_position_error_m=usd_error[0], usd_camera_orientation_error_deg=usd_error[1])
                        execution_failures = list(result["failures"])
                        if not execution_failures and (usd_error[0] > pos_tol or usd_error[1] > rot_tol):
                            execution_failures.append({"type": "pose_tolerance_failure",
                                                       "message": f"simulator camera pose error {usd_error[0]:.5f} m / {usd_error[1]:.4f} deg"})
                        for failure in execution_failures:
                            failures.append(failure_record(
                                env_id, item, source, target, "execution", failure["type"], failure["message"],
                                last_state=executed.get("last_robot_state_rad"), obstacle=failure.get("obstacle"),
                                min_clearance=executed.get("executed_min_world_clearance_m"), execution_started=True))
                        row.update({k: v for k, v in executed.items() if k not in ("last_robot_state_rad", "execution_started")})
                        metrics.update(executed=executed, execution_started=True)
                        collision["executed"] = {
                            "samples": executed["executed_samples"],
                            "min_world_clearance_m": executed.get("executed_min_world_clearance_m"),
                            "min_world_clearance_sample": executed.get("executed_min_world_clearance_sample"),
                            "min_world_clearance_obstacle": executed.get("executed_min_world_clearance_obstacle"),
                            "min_world_clearance_robot_frame": executed.get("executed_min_world_clearance_frame"),
                            "min_self_clearance_m": executed.get("executed_min_self_clearance_m"),
                            "min_self_clearance_sample": executed.get("executed_min_self_clearance_sample"),
                            "samples_below_planning_world_margin": executed.get("executed_samples_below_world_margin"),
                            "within_joint_limits": executed.get("executed_within_joint_limits"),
                            "physx_contacts": executed["physx_contacts"], "physx_contact_details": result["contacts"][:200],
                            "max_tracking_error_rad": executed.get("max_tracking_error_rad"),
                            "violations": [f for f in execution_failures if f["type"] in ("collision_failure", "physx_contact", "joint_limit_failure")],
                        }
                        if not execution_failures:
                            # The destination was reached: capture the eye-in-hand image there.
                            image, capture, _ = capture_at_view(env, checker, cfg, scene, targets[target], center, points)
                            save_png(directory / "image.png", image)
                            row.update(success=True, image=f"transitions/{name}/image.png",
                                       capture_position_error_m=capture["camera_position_error_m"],
                                       capture_orientation_error_deg=capture["camera_orientation_error_deg"],
                                       capture_fraction_points_in_fov=capture["geometric_visibility"]["fraction_points_in_fov"],
                                       capture_center_in_fov=capture["geometric_visibility"]["object_center_in_fov"])
                            metrics["capture"] = capture
                            summary["captures"].append({"view_id": target, "context": f"after {source}->{target}",
                                                        "image": f"transitions/{name}/image.png",
                                                        **{k: v for k, v in capture.items() if k != "geometric_visibility"}})
                            if source == "FRONT":
                                camera_paths[target] = np.array([r["camera_position_m"] for r in result["rows"]][::4])
            row["failure_types"] = [f["failure_type"] for f in failures]
            row["failure_reason"] = "; ".join(f["error_message"] for f in failures)
            metrics.update(failures=failures, success=row["success"], stage_reached=row["stage_reached"],
                           clocks={"simulation": ["planned_duration_s", "executed_duration_s"],
                                   "wall": ["planning_wall_s", "planner_time_s", "execution_wall_s"]})
            tt.write_json(directory / "motion_metrics.json", metrics)
            tt.write_json(directory / "collision_report.json", collision)
            row["executed_log_verified"] = tt.transition_log_status(directory)["executed_log_verified"]
            summary["transitions"].append(row)
            summary["failures"].extend(failures)
            if row["plan_valid"]:
                tail = (f"exec {row['executed_duration_s']:.2f} s track {row['max_tracking_error_rad']:.4f} rad clear "
                        f"{row['executed_min_world_clearance_m']:.4f}/{row['planned_min_world_clearance_m']:.4f} m contacts {row['physx_contacts']}"
                        if row["execution_started"] and row.get("executed_duration_s") is not None else "not executed")
                log(f"  {source:>6s} -> {target:6s}: success={row['success']} {row['plan_method']:11s} joint {row['joint_path_length_rad']:.3f} rad "
                    f"T {row['planned_duration_s']:.2f} s plan {row['planning_wall_s']:.2f} s; {tail}"
                    + (f" [{row['failure_reason']}]" if failures else ""))
            else:
                log(f"  {source:>6s} -> {target:6s}: NOT PLANNED [{row['failure_reason']}]")

        if env is not None:
            if run_contact_control and views["FRONT"]["feasible"]:
                control = table_contact_control(env, kinematics, checker, planner, q_views["FRONT"], scene,
                                                cfg.base.table_half_extents_xy_m, int(raw["seeds"]["contact_control_rng_seed"]), log)
                tt.write_json(pair_dir.parent / "contact_positive_control.json", {"instance_id": item["instance_id"], **control})
                summary["contact_positive_control"] = control
            anchor = next((v for v in VIEW_IDS if views[v]["feasible"]), None)
            if anchor is not None:
                overview = raw["overview_camera"]
                env.teleport(q_views[anchor], settle_steps=120)
                shot, rotation = env.capture_overview(overview["eye_m"], overview["look_at_m"], float(overview["focal_length_mm"]),
                                                      tuple(overview["resolution_hw"]))
                save_png(pair_dir / "scene_screenshot_raw.png", shot)
                title = (f"{env_id} {environment.name} {environment.size_xy_m[0]:.2f} x {environment.size_xy_m[1]:.2f} m   "
                         f"{item['class_name']} {item['instance_id'][-8:]}   arm at {anchor}")
                save_png(pair_dir / "scene_screenshot.png",
                         annotate_overview(shot, rotation, cfg, scene, kinematics, env.get_joint_positions(), center, targets, views,
                                           list(camera_paths.values()) if anchor == "FRONT" else [], title))
        return finish_pair(summary, pair_dir, started, log)
    finally:
        if env is not None:
            env.close()
            app.update()


def finish_pair(summary: dict, pair_dir: Path, started: float, log) -> dict:
    summary["classification"] = tt.classify_configuration(summary["support"], summary["views"], summary["transitions"],
                                                          summary["visibility"])
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["wall_time_s"] = time.time() - started
    tt.write_json(pair_dir / "pair_summary.json", summary)   # written last: its presence marks the pair complete
    executed = [t for t in summary["transitions"] if t["execution_started"]]
    log(f"  => {summary['classification']['category']} {summary['classification']['reasons']}; planned "
        f"{sum(t['plan_valid'] for t in summary['transitions'])}/{len(summary['transitions'])}, executed ok "
        f"{sum(t['success'] for t in executed)}/{len(executed)}, {summary['wall_time_s']:.0f} s")
    return summary


# --------------------------------------------------------------------------- run

def run(args) -> int:
    cfg = tt.load_phase3_config(args.config)
    mode = "cpu_only" if args.cpu_only else "isaac_sim"
    out = args.output or (DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + "_cpu") if args.cpu_only else DEFAULT_OUTPUT)
    objects = [nominal_object()] if args.cpu_only else load_objects(cfg)
    transitions = None if not args.transitions else set(args.transitions)
    args.transitions = transitions
    provenance = build_provenance(cfg, objects, mode, transitions)
    check_resume(out, provenance)             # before Isaac Sim starts: fail fast, write nothing
    env_ids = args.environments or list(cfg.environments)
    unknown = [e for e in env_ids if e not in cfg.environments]
    if unknown:
        raise SystemExit(f"Unknown environments: {unknown}")
    selected = [o for o in objects if not args.objects
                or any(o["instance_id"].endswith(k) or o["class_name"] == k for k in args.objects)]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    git = git_state()
    log_file = open(out / "run.log", "a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    app = None
    invocation = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "git": git, "environments": env_ids,
                  "objects": [o["instance_id"] for o in selected], "argv": sys.argv[1:], "pairs_run": [], "pairs_reused": [],
                  "pairs_set_aside": [], "errors": []}
    exit_code = 0
    try:
        if not args.cpu_only:
            from isaacsim import SimulationApp

            sys.argv = sys.argv[:1]                # Kit parses argv
            app = SimulationApp({"headless": True, "anti_aliasing": 0})   # render settings of the Phase 2 validation
            import carb.settings

            carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        invocation["versions"] = versions()
        log(f"Phase 3 tabletop run: mode {mode}, commit {git['commit'][:10]} clean={git['working_tree_clean']}, "
            f"fingerprint {provenance['fingerprint'][:12]}, output {out}")
        for env_id in env_ids:
            control_done = (out / env_id / "contact_positive_control.json").exists()
            for item in selected:
                pair_dir = out / env_id / item["instance_id"]
                if (pair_dir / "pair_summary.json").exists():
                    invocation["pairs_reused"].append(f"{env_id}/{item['instance_id']}")
                    continue
                moved = set_aside_incomplete(out, pair_dir, stamp)
                if moved is not None:
                    invocation["pairs_set_aside"].append(str(moved))
                    log(f"{env_id} {item['instance_id']}: interrupted attempt kept at {moved}")
                log(f"{env_id} {cfg.environments[env_id].name} {cfg.environments[env_id].size_xy_m} | {item['class_name']} {item['instance_id']}")
                try:
                    summary = run_pair(app, cfg, env_id, item, pair_dir, provenance, args, log,
                                       run_contact_control=not control_done and not args.skip_contact_control)
                    control_done = control_done or "contact_positive_control" in summary
                    invocation["pairs_run"].append(f"{env_id}/{item['instance_id']}")
                except Exception as error:   # a run error is not a feasibility result: keep it visible, leave the pair incomplete
                    traceback.print_exc()
                    traceback.print_exc(file=log_file)
                    message = f"{type(error).__name__}: {error}"
                    invocation["errors"].append({"pair": f"{env_id}/{item['instance_id']}", "error": message})
                    pair_dir.mkdir(parents=True, exist_ok=True)
                    tt.write_json(pair_dir / "pair_error.json", {"env_id": env_id, "instance_id": item["instance_id"],
                                                                 "class_name": item["class_name"], "error": message,
                                                                 "traceback": traceback.format_exc()})
                    log(f"  RUN ERROR (pair left incomplete): {message}")
                    exit_code = 1
    except BaseException:
        traceback.print_exc()
        traceback.print_exc(file=log_file)
        exit_code = 1
    finally:
        invocation["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        manifest_path = out / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
            "phase": cfg.raw["phase"], "provenance_fingerprint": provenance["fingerprint"], "provenance": provenance["details"],
            "config": cfg.raw, "base_scene_config": cfg.base.raw, "invocations": []}
        manifest["invocations"].append(invocation)
        tt.write_json(manifest_path, manifest)
        log(f"Invocation finished: {len(invocation['pairs_run'])} pair(s) run, {len(invocation['pairs_reused'])} reused, "
            f"{len(invocation['errors'])} error(s)")
        log_file.close()
        if app is not None:
            app.close()
    return exit_code


# --------------------------------------------------------------------------- report

def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v))
                             for k, v in row.items() if k in columns})


def write_matrix(path: Path, matrix: np.ndarray, fmt: str = "{:.4f}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source\\target", *VIEW_IDS])
        for view, row in zip(VIEW_IDS, matrix):
            writer.writerow([view, *("" if not np.isfinite(v) else fmt.format(float(v)) for v in row)])


TRANSITION_COLUMNS = [
    "env_id", "class_name", "instance_id", "source", "target", "stage_reached", "plan_valid", "execution_started", "success",
    "executed_log_verified", "failure_types", "failure_reason", "plan_method", "rrt_iterations", "n_waypoints",
    "collision_check_count", "planner_time_s", "planning_wall_s", "planned_duration_s", "joint_path_length_rad",
    "camera_path_length_m", "end_effector_path_length_m", "planned_min_world_clearance_m", "planned_min_self_clearance_m",
    "executed_duration_s", "execution_wall_s", "executed_samples", "settle_steps", "executed_joint_path_length_rad",
    "executed_camera_path_length_m", "executed_end_effector_path_length_m", "executed_min_world_clearance_m",
    "executed_min_world_clearance_obstacle", "executed_min_self_clearance_m", "executed_samples_below_world_margin",
    "executed_within_joint_limits", "physx_contacts", "max_tracking_error_rad", "final_joint_error_rad",
    "final_camera_position_error_m", "final_camera_orientation_error_deg", "usd_camera_position_error_m",
    "usd_camera_orientation_error_deg", "capture_position_error_m", "capture_orientation_error_deg",
    "capture_fraction_points_in_fov", "max_fk_hand_deviation_m", "end_effector_pose_source", "time_source",
    "source_ik_source", "target_ik_source", "source_change_from_documented_rad", "target_change_from_documented_rad",
    "endpoints_same_as_T0", "plan_method_T0", "image",
]


def load_pairs(out: Path, env_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """Completed pairs with their transition logs re-checked, plus the pairs that only have a run error."""
    pairs, errors = [], []
    for env_id in env_ids:
        for directory in sorted(p for p in (out / env_id).glob("*") if p.is_dir()) if (out / env_id).exists() else []:
            summary_path = directory / "pair_summary.json"
            if not summary_path.exists():
                error_path = directory / "pair_error.json"
                errors.append(json.loads(error_path.read_text(encoding="utf-8")) if error_path.exists()
                              else {"env_id": env_id, "instance_id": directory.name, "error": "incomplete pair folder (no summary)"})
                continue
            pair = json.loads(summary_path.read_text(encoding="utf-8"))
            for row in pair["transitions"]:
                status = tt.transition_log_status(directory / "transitions" / tt.transition_name(row["source"], row["target"]))
                row["executed_log_verified"] = status["executed_log_verified"]
                row["log_problems"] = status["problems"]
            pair["classification"] = tt.classify_configuration(pair["support"], pair["views"], pair["transitions"], pair["visibility"])
            pair["directory"] = directory
            pairs.append(pair)
    return pairs, errors


def report(args) -> int:
    cfg = tt.load_phase3_config(args.config)
    out = args.output or DEFAULT_OUTPUT
    env_ids = [e for e in cfg.environments if (out / e).exists()]
    pairs, errors = load_pairs(out, env_ids)
    if not pairs:
        raise SystemExit(f"No completed environment-object pairs in {out}")
    reference = {p["instance_id"]: p for p in pairs if p["env_id"] == "T0"}

    # ---- attribute differences to geometry, IK choice or planner behaviour (relative to T0, same object)
    for pair in pairs:
        base = reference.get(pair["instance_id"])
        base_rows = {(t["source"], t["target"]): t for t in base["transitions"]} if base else {}
        for row in pair["transitions"]:
            same = None
            if base and base["views"] and pair["views"]:
                same = all(np.max(np.abs(np.asarray(pair["views"][v]["q"]) - np.asarray(base["views"][v]["q"]))) < 1e-6
                           for v in (row["source"], row["target"]))
            row["endpoints_same_as_T0"] = same
            row["plan_method_T0"] = base_rows.get((row["source"], row["target"]), {}).get("plan_method")
            row["joint_path_length_rad_T0"] = base_rows.get((row["source"], row["target"]), {}).get("joint_path_length_rad")
            row["executed_duration_s_T0"] = base_rows.get((row["source"], row["target"]), {}).get("executed_duration_s")

    summaries, env_rows, effect_rows = {}, [], []
    for env_id in env_ids:
        group = [p for p in pairs if p["env_id"] == env_id]
        s = tt.summarize_environment(group)
        s["run_errors"] = [e for e in errors if e["env_id"] == env_id]
        summaries[env_id] = s
        size = cfg.environments[env_id].size_xy_m
        env_rows.append({
            "env_id": env_id, "name": cfg.environments[env_id].name, "tabletop_size_xy_m": f"{size[0]:.2f} x {size[1]:.2f}",
            "objects": s["objects"], "run_errors": len(s["run_errors"]),
            **{f"category_{c}": n for c, n in s["categories"].items()},
            "object_support": f"{s['object_support']['count']}/{s['object_support']['of']}",
            "view_ik_success": f"{s['view_ik']['count']}/{s['view_ik']['of']}",
            "view_feasible": f"{s['view_feasible']['count']}/{s['view_feasible']['of']}",
            "full_six_view_objects": f"{s['full_six_view']['count']}/{s['full_six_view']['of']}",
            "transitions_planned": f"{s['transition_planning']['count']}/{s['transition_planning']['of']}",
            "transitions_executed_ok_of_attempted": f"{s['transition_execution_of_attempted']['count']}/{s['transition_execution_of_attempted']['of']}",
            "transitions_executed_ok_of_all": f"{s['transition_execution_of_all']['count']}/{s['transition_execution_of_all']['of']}",
            "plan_direct": s["plan_methods"]["direct"], "plan_rrt_connect": s["plan_methods"]["rrt_connect"],
            "physx_contacts": s["physx_contacts"], "executed_sphere_model_collisions": s["executed_sphere_model_collisions"],
            "planned_min_world_clearance_m": s["planned_min_world_clearance_m"]["min"],
            "executed_min_world_clearance_m": s["executed_min_world_clearance_m"]["min"],
            "planned_min_self_clearance_m": s["planned_min_self_clearance_m"]["min"],
            "executed_min_self_clearance_m": s["executed_min_self_clearance_m"]["min"],
            "joint_path_length_rad_mean": s["joint_path_length_rad"]["mean"], "joint_path_length_rad_median": s["joint_path_length_rad"]["median"],
            "planned_duration_s_mean": s["planned_duration_s"]["mean"], "planned_duration_s_median": s["planned_duration_s"]["median"],
            "executed_duration_s_mean": s["executed_duration_s"]["mean"], "executed_duration_s_median": s["executed_duration_s"]["median"],
            "max_tracking_error_rad": s["max_tracking_error_rad"]["max"],
            "visibility_passed": f"{s['visibility']['count']}/{s['visibility']['of']}", "visibility_not_verified": s["visibility_not_verified"],
            "capture_position_error_m_median": s["capture_position_error_m"]["median"], "capture_position_error_m_max": s["capture_position_error_m"]["max"],
            "capture_orientation_error_deg_median": s["capture_orientation_error_deg"]["median"],
            "capture_orientation_error_deg_max": s["capture_orientation_error_deg"]["max"],
        })
        # Matched comparison with T0: the same object and transition, split by what changed.
        rows = [t for p in group for t in p["transitions"] if t["plan_valid"] and t.get("joint_path_length_rad_T0") is not None]
        for label, subset in (
            ("same endpoints, same planner method", [t for t in rows if t["endpoints_same_as_T0"] and t["plan_method"] == t["plan_method_T0"]]),
            ("same endpoints, planner method changed", [t for t in rows if t["endpoints_same_as_T0"] and t["plan_method"] != t["plan_method_T0"]]),
            ("IK configuration of an endpoint changed", [t for t in rows if t["endpoints_same_as_T0"] is False]),
        ):
            delta_path = [t["joint_path_length_rad"] - t["joint_path_length_rad_T0"] for t in subset]
            delta_time = [t["executed_duration_s"] - t["executed_duration_s_T0"] for t in subset
                          if t.get("executed_duration_s") is not None and t.get("executed_duration_s_T0") is not None]
            effect_rows.append({"env_id": env_id, "group": label, "transitions": len(subset),
                                "joint_path_delta_rad_mean": float(np.mean(delta_path)) if delta_path else None,
                                "joint_path_delta_rad_max_abs": float(np.max(np.abs(delta_path))) if delta_path else None,
                                "executed_time_delta_s_mean": float(np.mean(delta_time)) if delta_time else None,
                                "executed_time_delta_s_max_abs": float(np.max(np.abs(delta_time))) if delta_time else None})

    write_csv(out / "environment_summary.csv", env_rows, list(env_rows[0]))
    write_csv(out / "geometry_vs_ik_effects.csv", effect_rows, list(effect_rows[0]))
    view_rows = []
    for p in pairs:
        for view in VIEW_IDS:
            if p["views"] is None:
                view_rows.append({"env_id": p["env_id"], "class_name": p["class_name"], "instance_id": p["instance_id"], "view_id": view,
                                  "ik_success": "", "feasible": "", "failure_type": "object_support_failure",
                                  "failure_reason": "not evaluated: the tabletop cannot support the object"})
                continue
            v, vis = p["views"][view], p["visibility"].get(view, {})
            base = reference.get(p["instance_id"])
            view_rows.append({
                "env_id": p["env_id"], "class_name": p["class_name"], "instance_id": p["instance_id"], "view_id": view,
                "ik_success": v["ik_success"], "feasible": v["feasible"], "failure_type": v["failure_type"], "failure_reason": v["failure_reason"],
                "ik_source": v["ik_source"], "kinematic_solutions": v["kinematic_solutions"], "q_rad": v["q"],
                "position_residual_m": v["position_residual_m"], "orientation_residual_deg": v["orientation_residual_deg"],
                "within_joint_limits": v["within_joint_limits"], "joint_limit_margin_rad": v["joint_limit_margin_rad"],
                "min_world_clearance_m": v["min_world_clearance_m"], "closest_obstacle": v["closest_obstacle"],
                "closest_robot_frame": v["closest_robot_frame"], "min_self_clearance_m": v["min_self_clearance_m"],
                "change_from_documented_rad": v["change_from_documented_rad"],
                "change_from_T0_rad": (float(np.max(np.abs(np.asarray(v["q"]) - np.asarray(base["views"][view]["q"]))))
                                       if base and base["views"] else None),
                "optical_axis_error_deg": v["optical_axis_error_deg"],
                "target_camera_position_m": v["target"]["camera_position_world_m"],
                "target_camera_orientation_usd_wxyz": v["target"]["camera_orientation_usd_wxyz"],
                "target_hand_pose_world": v["target"]["hand_pose_world"],
                "visibility_status": vis.get("status"), "visibility_reasons": vis.get("reasons"),
                "geometric_center_in_fov": (vis.get("geometric") or {}).get("object_center_in_fov"),
                "geometric_fraction_points_in_fov": (vis.get("geometric") or {}).get("fraction_points_in_fov"),
                "geometric_bbox_fully_in_fov": (vis.get("geometric") or {}).get("bounding_box_fully_in_fov"),
                "geometric_fraction_behind_table": (vis.get("geometric") or {}).get("fraction_in_fov_points_behind_table"),
                "geometric_fraction_behind_robot_spheres": (vis.get("geometric") or {}).get("fraction_in_fov_points_behind_robot_spheres"),
                "silhouette_fraction_in_image": (vis.get("silhouette") or {}).get("silhouette_fraction_in_image"),
                "image_visible_fraction": (vis.get("image_based") or {}).get("image_visible_fraction"),
                "object_alone_visible_fraction": (vis.get("image_based") or {}).get("object_alone_visible_fraction"),
                "unobstructed_fraction": (vis.get("image_based") or {}).get("unobstructed_fraction"),
                "image_changed_fraction_outside_silhouette": (vis.get("image_based") or {}).get("changed_fraction_outside_silhouette"),
            })
    write_csv(out / "view_reachability.csv", view_rows, list(max(view_rows, key=len)))
    transitions = [t for p in pairs for t in p["transitions"]]
    write_csv(out / "transition_summary.csv", transitions, TRANSITION_COLUMNS)
    failures = [f for p in pairs for f in p["failures"]]
    failures += [{"env_id": e["env_id"], "instance_id": e["instance_id"], "class_name": e.get("class_name"), "failure_stage": "run",
                  "failure_type": "run_error", "error_message": e["error"], "execution_started": ""} for e in errors]
    write_csv(out / "failure_summary.csv", failures,
              ["env_id", "class_name", "instance_id", "source", "target", "failure_stage", "failure_type", "error_message",
               "collision_obstacle", "min_clearance_m", "execution_started", "last_valid_robot_state_rad"])
    counts = {}
    for f in failures:
        key = (f["env_id"], f["failure_stage"], f["failure_type"])
        counts[key] = counts.get(key, 0) + 1
    write_csv(out / "failure_counts.csv", [{"env_id": k[0], "failure_stage": k[1], "failure_type": k[2], "count": n}
                                           for k, n in sorted(counts.items())], ["env_id", "failure_stage", "failure_type", "count"])
    object_rows = []
    for p in pairs:
        o, s = p["object"], p["support"]
        object_rows.append({
            "env_id": p["env_id"], "class_name": p["class_name"], "instance_id": p["instance_id"], "category": p["classification"]["category"],
            "category_reasons": p["classification"]["reasons"], "usd_path": o["usd_path"], "usd_sha256": o["usd_sha256"],
            "object_scale": o["object_scale"], "rotation_xyz_deg": o["rotation_xyz_deg"], "yaw_deg": o["yaw_deg"], "position_m": o["position_m"],
            "bounds_m": o["bounds_m"], "size_m": o["size_m"], "object_center_m": o["object_center_m"], "view_radius_m": o["view_radius_m"],
            "radial_extent_m": o["radial_extent_m"], "collision_geometry": o["collision_geometry"], "supported": s["supported"],
            "support_failed_checks": s["failed_checks"], "support_margin_m": s["support_margin_m"],
            "support_margin_all_yaws_m": s["support_margin_all_yaws_m"], "footprint_margin_m": s["footprint_margin_m"],
            "bottom_height_error_m": s["bottom_height_error_m"], "geometry_consistent": p["geometry_consistency"]["consistent"],
            "views_feasible": sum(v["feasible"] for v in p["views"].values()) if p["views"] else 0,
            "transitions_planned": sum(t["plan_valid"] for t in p["transitions"]),
            "transitions_executed_ok": sum(t["success"] for t in p["transitions"]),
        })
    write_csv(out / "objects.csv", object_rows, list(object_rows[0]))
    capture_rows = [{"env_id": p["env_id"], "class_name": p["class_name"], "instance_id": p["instance_id"], **c}
                    for p in pairs for c in p["captures"]]
    write_csv(out / "captures.csv", capture_rows,
              ["env_id", "class_name", "instance_id", "view_id", "context", "image", "camera_position_error_m",
               "camera_orientation_error_deg", "joint_error_rad", "camera_position_world_m", "target_camera_position_world_m"])

    # ---- matrices
    matrices = out / "motion_cost_matrices"
    reach_rows = []
    for env_id in env_ids:
        group = [p for p in pairs if p["env_id"] == env_id and p["support"]["supported"]]
        rows = [t for p in group for t in p["transitions"]]
        write_matrix(matrices / f"{env_id}_planning_success_rate.csv", tt.transition_matrix(rows, lambda g: np.mean([t["plan_valid"] for t in g])))
        write_matrix(matrices / f"{env_id}_execution_success_rate.csv", tt.transition_matrix(rows, lambda g: np.mean([t["success"] for t in g])))

        def mean_of(key, only_success=True):
            def value(g):
                values = [t[key] for t in g if t.get(key) is not None and (t["success"] or not only_success)]
                return float(np.mean(values)) if values else None
            return value

        write_matrix(matrices / f"{env_id}_executed_motion_time_s_mean.csv", tt.transition_matrix(rows, mean_of("executed_duration_s")))
        write_matrix(matrices / f"{env_id}_planned_duration_s_mean.csv", tt.transition_matrix(rows, mean_of("planned_duration_s", False)))
        write_matrix(matrices / f"{env_id}_joint_path_length_rad_mean.csv", tt.transition_matrix(rows, mean_of("joint_path_length_rad", False)))
        write_matrix(matrices / f"{env_id}_executed_min_world_clearance_m_min.csv", tt.transition_matrix(
            rows, lambda g: min((t["executed_min_world_clearance_m"] for t in g if t.get("executed_min_world_clearance_m") is not None), default=None)))
        reach_rows.append({"env_id": env_id, "objects_supported": len(group),
                           **{v: sum(p["views"][v]["feasible"] for p in group) for v in VIEW_IDS}})
    write_csv(out / "view_reachability_matrix.csv", reach_rows, ["env_id", "objects_supported", *VIEW_IDS])

    payload = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "output": str(out), "environments": summaries,
               "pairs": len(pairs), "run_errors": errors, "geometry_vs_ik_effects": effect_rows,
               "categories_by_environment": {e: summaries[e]["categories"] for e in env_ids},
               "contact_positive_controls": {e: json.loads((out / e / "contact_positive_control.json").read_text(encoding="utf-8"))
                                             for e in env_ids if (out / e / "contact_positive_control.json").exists()},
               "log_integrity": {"transitions": len(transitions), "executed": sum(t["execution_started"] for t in transitions),
                                 "executed_logs_verified": sum(bool(t["executed_log_verified"]) for t in transitions),
                                 "problems": [{"env_id": t["env_id"], "instance_id": t["instance_id"], "transition": f"{t['source']}->{t['target']}",
                                               "problems": t["log_problems"]} for t in transitions if t["log_problems"]]}}
    tt.write_json(out / "report.json", payload)
    figures(out, cfg, env_ids, pairs, summaries)

    for row in env_rows:
        print(f"{row['env_id']:5s} {row['tabletop_size_xy_m']:12s} objects {row['objects']:2d} | "
              + " ".join(f"{c}={row['category_' + c]}" for c in tt.CATEGORIES)
              + f" | views {row['view_feasible']} plans {row['transitions_planned']} exec {row['transitions_executed_ok_of_attempted']} "
                f"contacts {row['physx_contacts']} vis {row['visibility_passed']}")
    print(f"logs verified: {payload['log_integrity']['executed_logs_verified']}/{payload['log_integrity']['executed']} executed transitions; "
          f"run errors: {len(errors)}")

    if args.publish_results:
        publish = args.publish_results
        publish.mkdir(parents=True, exist_ok=True)
        for name in ("environment_summary.csv", "view_reachability.csv", "view_reachability_matrix.csv", "transition_summary.csv",
                     "failure_summary.csv", "failure_counts.csv", "objects.csv", "captures.csv", "geometry_vs_ik_effects.csv",
                     "report.json", "run_manifest.json", "provenance.json"):
            if (out / name).exists():
                shutil.copy(out / name, publish / name)
        for folder in ("motion_cost_matrices", "figures"):
            if (out / folder).exists():
                shutil.copytree(out / folder, publish / folder, dirs_exist_ok=True)
        for env_id in env_ids:
            for name in ("scene_config.json", "contact_positive_control.json"):
                if (out / env_id / name).exists():
                    (publish / env_id).mkdir(exist_ok=True)
                    shutil.copy(out / env_id / name, publish / env_id / name)
        checksums = {}
        for path in sorted(out.glob("*/*/transitions/*/*.csv")) + sorted(out.glob("*/*/pair_summary.json")):
            checksums[path.relative_to(out).as_posix()] = tt.file_sha256(path)
        tt.write_json(publish / "raw_log_checksums.json", {
            "combined_sha256": hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest(),
            "files": len(checksums), "sha256": checksums})
        print(f"Published small results to {publish}")
    return 0


def figures(out: Path, cfg, env_ids, pairs, summaries) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except Exception as error:   # the CSV results do not depend on the figures
        print(f"figures skipped: {error}")
        return
    directory = out / "figures"
    directory.mkdir(exist_ok=True)
    labels = [f"{e}\n{cfg.environments[e].size_xy_m[0]:.2f}x{cfg.environments[e].size_xy_m[1]:.2f} m" for e in env_ids]
    colors = {"fully_feasible": "#2e9e5b", "partially_feasible": "#e0a030", "execution_failure": "#d04a4a",
              "not_verified": "#8a8f98", "object_support_failure": "#6b4fa0"}

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bottom = np.zeros(len(env_ids))
    for category in tt.CATEGORIES:
        values = np.array([summaries[e]["categories"][category] for e in env_ids], dtype=float)
        ax.bar(labels, values, bottom=bottom, color=colors[category], label=category.replace("_", " "))
        bottom += values
    ax.set_ylabel("object configurations")
    ax.set_title("Feasibility class per tabletop environment")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(directory / "feasibility_by_environment.png", dpi=150)
    plt.close(fig)

    def grid(name, title, value, fmt, cmap, vmin=None, vmax=None):
        fig, axes = plt.subplots(1, len(env_ids), figsize=(4.3 * len(env_ids), 4.4), squeeze=False)
        for ax, env_id in zip(axes[0], env_ids):
            rows = [t for p in pairs if p["env_id"] == env_id and p["support"]["supported"] for t in p["transitions"]]
            matrix = tt.transition_matrix(rows, value)
            image = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks(range(6), VIEW_IDS, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(6), VIEW_IDS, fontsize=7)
            for i in range(6):
                for j in range(6):
                    if np.isfinite(matrix[i, j]):
                        ax.text(j, i, fmt.format(matrix[i, j]), ha="center", va="center", fontsize=7)
            ax.set_title(f"{env_id}", fontsize=10)
            ax.set_xlabel("target")
            ax.set_ylabel("source")
            fig.colorbar(image, ax=ax, fraction=0.046)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(directory / name, dpi=150)
        plt.close(fig)

    def mean_success(key):
        def value(g):
            values = [t[key] for t in g if t.get(key) is not None and t["success"]]
            return float(np.mean(values)) if values else None
        return value

    grid("transition_execution_success.png", "Directed transition success (executed in Isaac Sim), fraction of objects",
         lambda g: float(np.mean([t["success"] for t in g])), "{:.2f}", "RdYlGn", 0.0, 1.0)
    grid("transition_planning_success.png", "Directed transition planning success, fraction of objects",
         lambda g: float(np.mean([t["plan_valid"] for t in g])), "{:.2f}", "RdYlGn", 0.0, 1.0)
    grid("transition_motion_time.png", "Mean executed robot motion time (simulation seconds), successful transitions",
         mean_success("executed_duration_s"), "{:.1f}", "viridis")
    grid("transition_joint_path.png", "Mean planned joint path length (rad), successful transitions",
         mean_success("joint_path_length_rad"), "{:.1f}", "viridis")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cmap = ListedColormap(["#d04a4a", "#2e9e5b"])
    order = sorted({(p["class_name"], p["instance_id"]) for p in pairs}, key=lambda k: (CLASS_NAMES.index(k[0]) if k[0] in CLASS_NAMES else 99, k[1]))
    matrix = np.full((len(env_ids) * 6, len(order)), np.nan)
    for p in pairs:
        if p["views"] is None:
            continue
        column = order.index((p["class_name"], p["instance_id"]))
        for k, view in enumerate(VIEW_IDS):
            matrix[env_ids.index(p["env_id"]) * 6 + k, column] = float(p["views"][view]["feasible"])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(env_ids) * 6), [f"{e} {v}" for e in env_ids for v in VIEW_IDS], fontsize=6)
    ax.set_xticks(range(len(order)), [f"{c}\n{i[-4:]}" for c, i in order], fontsize=6)
    for k in range(1, len(env_ids)):
        ax.axhline(k * 6 - 0.5, color="white", linewidth=2)
    ax.set_title("Six-view reachability (green: valid collision-free configuration; blank: not evaluated)")
    fig.tight_layout()
    fig.savefig(directory / "view_reachability.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    palette = ["#3b6fb6", "#2e9e5b", "#e0a030", "#d04a4a"]
    for index, env_id in enumerate(env_ids):
        rows = [t for p in pairs if p["env_id"] == env_id for t in p["transitions"] if t.get("executed_min_world_clearance_m") is not None]
        axes[0].scatter([t["planned_min_world_clearance_m"] for t in rows], [t["executed_min_world_clearance_m"] for t in rows],
                        s=7, alpha=0.5, color=palette[index % 4], label=env_id)
        axes[1].scatter([t["planned_min_self_clearance_m"] for t in rows], [t["executed_min_self_clearance_m"] for t in rows],
                        s=7, alpha=0.5, color=palette[index % 4], label=env_id)
    for ax, kind, margin in ((axes[0], "world", cfg.base.planning.get("world_margin_m", 0.02)), (axes[1], "self", cfg.base.planning.get("self_margin_m", 0.005))):
        low, high = ax.get_xlim()
        ax.plot([low, high], [low, high], color="#555", linewidth=0.8)
        ax.axhline(0.0, color="#d04a4a", linewidth=0.8)
        ax.axvline(margin, color="#888", linewidth=0.8, linestyle="--")
        ax.set_xlabel(f"planned minimum {kind} clearance (m)")
        ax.set_ylabel(f"executed minimum {kind} clearance (m)")
        ax.legend(fontsize=8)
    fig.suptitle("Planned versus executed clearance per transition (dashed: planning margin; red: contact)")
    fig.tight_layout()
    fig.savefig(directory / "planned_vs_executed_clearance.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, key, label in ((axes[0], "joint_path_length_rad", "planned joint path length (rad)"),
                           (axes[1], "executed_duration_s", "executed motion time (simulation s)")):
        data = [[t[key] for p in pairs if p["env_id"] == e for t in p["transitions"] if t["success"] and t.get(key) is not None] for e in env_ids]
        positions = [i + 1 for i, d in enumerate(data) if d]
        if positions:
            ax.boxplot([d for d in data if d], positions=positions, showfliers=True, flierprops={"markersize": 2})
        ax.set_xticks(range(1, len(env_ids) + 1), env_ids)
        ax.set_ylabel(label)
    fig.suptitle("Motion cost of successful transitions per environment")
    fig.tight_layout()
    fig.savefig(directory / "motion_cost_by_environment.png", dpi=150)
    plt.close(fig)

    # Representative scenes: the first object's annotated third-person screenshot and its FRONT / CLOSER images.
    try:
        from PIL import Image

        first = order[0][1]
        tiles = []
        for env_id in env_ids:
            base = out / env_id / first
            row = []
            for path, size in ((base / "scene_screenshot.png", (720, 540)), (base / "six_views" / "front.png", (540, 540)),
                               (base / "six_views" / "closer.png", (540, 540)), (base / "six_views" / "top.png", (540, 540))):
                row.append(Image.open(path).convert("RGB").resize(size) if path.exists() else Image.new("RGB", size, (40, 40, 44)))
            tiles.append(row)
        width = sum(t.size[0] for t in tiles[0])
        sheet = Image.new("RGB", (width, 540 * len(tiles)), (0, 0, 0))
        for r, row in enumerate(tiles):
            x = 0
            for tile in row:
                sheet.paste(tile, (x, r * 540))
                x += tile.size[0]
        sheet.save(directory / "representative_scenes.png")
    except Exception as error:
        print(f"representative scene sheet skipped: {error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", type=Path, default=tt.DEFAULT_PHASE3_CONFIG)
    p.add_argument("--output", type=Path, default=None, help="default: outputs/r2_phase3_tabletop (or ..._cpu)")
    p.add_argument("--environments", nargs="*", default=None, help="subset of T0 T1_A T1_B T2 (default: all)")
    p.add_argument("--objects", nargs="*", default=None, help="class names or instance-id suffixes (default: all 12)")
    p.add_argument("--transitions", nargs="*", default=None, help="subset like FRONT:LEFT (changes the provenance fingerprint)")
    p.add_argument("--cpu-only", action="store_true", help="plan the nominal mug without Isaac Sim")
    p.add_argument("--skip-contact-control", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--config", type=Path, default=tt.DEFAULT_PHASE3_CONFIG)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--publish-results", type=Path, default=None)
    args = parser.parse_args()
    return run(args) if args.mode == "run" else report(args)


if __name__ == "__main__":
    raise SystemExit(main())
