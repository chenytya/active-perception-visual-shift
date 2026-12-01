"""R2 Phase 3, stage 2: closed-loop Panda episodes under Low Light and Partial Occlusion.

Modes (run from the repository root)::

    python scripts/r2_phase3_stage2_visual_shift.py audit
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage2_visual_shift.py validate --part low_light
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage2_visual_shift.py validate --part occlusion
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage2_visual_shift.py run --stage pilot
    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_phase3_stage2_visual_shift.py run --stage extended
    python scripts/r2_phase3_stage2_visual_shift.py verify
    python scripts/r2_phase3_stage2_analysis.py

``audit`` reads the Methodology v3 records to establish what the original shifts were. ``validate``
checks the shifts in the robot scene before any policy runs. ``run`` executes the Phase 2 closed-loop
episode (``r2_robot_baselines.run_episode``, the same frozen-model worker and rules) in a shifted
scene. ``verify`` replays every episode from its saved images with freshly loaded frozen models.

The frozen models, the Phase 2 episode logs, the stage-1 results and the locked final test are never
written to; the final test is never read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.camera_views import VIEW_IDS  # noqa: E402
from simulation.robot_arm import tabletop as tt  # noqa: E402
from simulation.robot_arm import visual_shift as vs  # noqa: E402

DEFAULT_OUTPUT = ROOT / "outputs" / "r2_phase3_stage2"
STAGES = {"pilot": [0], "extended": [0, 1, 2, 3]}
STAGE2_FILES = ("scripts/r2_phase3_stage2_visual_shift.py", "simulation/robot_arm/visual_shift.py",
                "simulation/robot_arm/visual_shift_env.py", "simulation/robot_arm/tabletop.py", "simulation/robot_arm/tabletop_env.py",
                "configs/r2_phase3_stage2_visual_shift.yaml", "configs/r2_phase3_tabletop.yaml")


def baselines():
    """The Phase 2 runner module: episode loop, worker, frozen-model lookup, seeds, provenance helpers."""
    spec = importlib.util.spec_from_file_location("r2_robot_baselines", ROOT / "scripts" / "r2_robot_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)) for k, v in row.items()})


def build_provenance(base, cfg: dict) -> dict:
    """The Phase 2 fingerprint details (frozen models, protocol, Phase 2 code) plus the stage-2 files."""
    phase2 = base.build_provenance()["details"]
    details = {"phase": cfg["phase"], "phase2": phase2,
               "stage2_files_sha256": {f: base.text_sha((ROOT / f).read_bytes()) for f in STAGE2_FILES},
               "conditions": cfg["conditions"], "lighting": cfg["lighting"], "occluder": cfg["occluder"]}
    return {"fingerprint": hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest(), "details": details}


def check_resume(base, out: Path, provenance: dict) -> None:
    """Refuse to add episodes to a folder produced by a different experiment definition."""
    record = out / "provenance.json"
    episodes = list(out.glob("*/episodes/*/start_*/*/episode.json")) if out.exists() else []
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["fingerprint"] != provenance["fingerprint"]:
            raise SystemExit("Refusing to resume: this output folder was produced by a different experiment definition.\n"
                             f"  differing: {base.provenance_differences(saved, provenance)}\n  use a new --output folder.")
        for path in episodes:
            if json.loads(path.read_text(encoding="utf-8")).get("provenance_fingerprint") != provenance["fingerprint"]:
                raise SystemExit(f"Refusing to resume: {path} has a different provenance fingerprint")
    elif episodes:
        raise SystemExit("Refusing to resume: the output folder has episodes but no provenance.json. Use a new --output folder.")
    else:
        out.mkdir(parents=True, exist_ok=True)
        tt.write_json(record, {**provenance, "git": base.git_state(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})


def validation_provenance(base, cfg: dict) -> dict:
    return {"git": base.git_state(), "fingerprint": build_provenance(base, cfg)["fingerprint"],
            "stage2_files_sha256": {f: base.text_sha((ROOT / f).read_bytes()) for f in STAGE2_FILES}, "isaac_sim": cfg["isaac_sim_version"]}


def episode_directory(out: Path, condition: str, instance_id: str, start: int, method: str) -> Path:
    return out / condition / "episodes" / instance_id / f"start_{start:02d}" / method


# --------------------------------------------------------------------------- audit (CPU)

def nominal_front_occlusion(size, start_yaw_deg: float, radius_scale: float, rules: dict, vertical: str) -> float:
    """Share of the object's FRONT bounding rectangle hidden by the blocker (pinhole, camera at the center height).

    The blocker is nearer to the camera than the object, so it is magnified by d / (d - forward offset).
    Used only to compare the severity of the v3 placement with the robot placement; the measured
    visible fractions come from renders.
    """
    size = np.asarray(size, dtype=float)
    a = math.radians(start_yaw_deg)
    width = abs(math.cos(a)) * size[0] + abs(math.sin(a)) * size[1]
    height, largest = size[2], max(size)
    distance, forward = radius_scale * largest, rules["forward_offset_fraction"] * largest
    m = distance / (distance - forward)
    x0, x1 = (rules["lateral_offset_fraction"] - rules["width_fraction"] / 2) * width * m, (rules["lateral_offset_fraction"] + rules["width_fraction"] / 2) * width * m
    half = rules["height_fraction"] * height / 2
    z0, z1 = ((-half, half) if vertical == "v3_floating" else (-height / 2, -height / 2 + 2 * half))
    z0, z1 = z0 * m, z1 * m
    overlap_x = max(0.0, min(x1, width / 2) - max(x0, -width / 2))
    overlap_z = max(0.0, min(z1, height / 2) - max(z0, -height / 2))
    return float(overlap_x * overlap_z / (width * height))


def audit(args) -> int:
    """What were the Methodology v3 Low Light and Partial Occlusion conditions actually rendered with?"""
    from PIL import Image

    base = baselines()
    cfg = vs.load_stage2_config(args.config)
    out = args.output / "audit"
    v3 = base.V3
    groups = json.loads((v3 / "bank" / "groups.json").read_text(encoding="utf-8"))
    dev = {o["instance_id"]: o for o in base.dev_test_objects()}
    test = [g for g in groups if g["split"] == "test" and g["instance_id"] in dev]
    by_condition = {c: [g for g in test if g["condition"] == c] for c in ("iid_normal", "low_light", "partial_occlusion")}
    lighting = {c: Counter((g["scene_parameters"]["setup"]["light_scale"], g["scene_parameters"]["lighting"]["dome_intensity"],
                            g["scene_parameters"]["lighting"]["key_intensity"], g["scene_parameters"]["lighting"]["auto_exposure_enabled"])
                           for g in rows) for c, rows in by_condition.items()}
    rules = cfg["occluder"]
    occluder_rows, formula_errors = [], []
    for g in by_condition["partial_occlusion"]:
        scene = g["scene_parameters"]
        o, size, center, yaw = scene["occluder"], np.asarray(scene["object_size_m"]), np.asarray(scene["object_center_m"]), scene["setup"]["start_yaw_degrees"]
        a = math.radians(yaw)
        width = abs(math.cos(a)) * size[0] + abs(math.sin(a)) * size[1]
        expected_dims = [width * rules["width_fraction"], max(size) * rules["depth_fraction"], size[2] * rules["height_fraction"]]
        bearing, right = np.array([math.sin(a), -math.cos(a), 0.0]), np.array([math.cos(a), math.sin(a), 0.0])
        expected_position = center + bearing * max(size) * rules["forward_offset_fraction"] + right * width * rules["lateral_offset_fraction"]
        formula_errors.append(max(float(np.max(np.abs(np.asarray(o["dimensions"]) - expected_dims))),
                                  float(np.max(np.abs(np.asarray(o["world_position"]) - expected_position)))))
        bottom = o["world_position"][2] - o["dimensions"][2] / 2
        if g["start_index"] in (0, 1, 2, 3):
            occluder_rows.append({
                "instance_id": g["instance_id"], "class_name": g["class_name"], "start_index": g["start_index"], "start_yaw_deg": yaw,
                "v3_object_size_m": size.tolist(), "v3_radius_scale": scene["setup"]["radius_scale"],
                "v3_bottom_above_ground_m": bottom, "v3_bottom_above_ground_fraction_of_height": bottom / size[2],
                "v3_enabled": o["enabled"], "v3_fixed_in_world": o["fixed_in_world_during_episode"],
                "nominal_front_occlusion_v3": nominal_front_occlusion(size, yaw, scene["setup"]["radius_scale"], rules, "v3_floating"),
                "nominal_front_occlusion_robot_radius_v3_height": nominal_front_occlusion(size, yaw, 3.0, rules, "v3_floating"),
                "nominal_front_occlusion_robot": nominal_front_occlusion(size, yaw, 3.0, rules, "on_table")})
    # Brightness of the original dataset pairs (same object, start and view; Normal vs Low Light), dev_test starts 0-3.
    ratios = []
    normal = {(g["instance_id"], g["start_index"]): g for g in by_condition["iid_normal"]}
    for g in by_condition["low_light"]:
        if g["start_index"] not in (0, 1, 2, 3):
            continue
        n = normal[(g["instance_id"], g["start_index"])]
        for view, low_path, normal_path in zip(g["view_ids"], g["images"], n["images"]):
            with Image.open(Path(g["source_root"]) / low_path) as a, Image.open(Path(n["source_root"]) / normal_path) as b:
                low, ref = np.asarray(a.convert("RGB"), dtype=float), np.asarray(b.convert("RGB"), dtype=float)
            ratios.append({"instance_id": g["instance_id"], "start_index": g["start_index"], "view_id": view,
                           "mean_normal": float(ref.mean()), "mean_low_light": float(low.mean()), "mean_ratio": float(low.mean() / ref.mean())})
    # Original v3 images (same object, start and view; Normal vs Partial Occlusion), dev_test starts 0-3: share of the
    # object's pixels (pixels differing from the uniform border color) that change when the blocker is added. This is
    # NOT a valid occlusion measure: about 40% of the object pixels change even in views where the blocker does not
    # overlap the object, because the two dataset renders differ in shading. It is reported only to document that.
    v3_occlusion = []
    for g in by_condition["partial_occlusion"]:
        if g["start_index"] not in (0, 1, 2, 3):
            continue
        n = normal[(g["instance_id"], g["start_index"])]
        for view, occluded_path, normal_path in zip(g["view_ids"], g["images"], n["images"]):
            with Image.open(Path(g["source_root"]) / occluded_path) as a, Image.open(Path(n["source_root"]) / normal_path) as b:
                occluded, ref = np.asarray(a.convert("RGB"), dtype=np.int16), np.asarray(b.convert("RGB"), dtype=np.int16)
            border = np.concatenate((ref[0], ref[-1], ref[:, 0], ref[:, -1]))
            background = np.median(border, axis=0)
            mask = np.abs(ref - background).max(axis=2) > 12
            hidden = mask & (np.abs(ref - occluded).max(axis=2) > 8)
            count = int(mask.sum())
            v3_occlusion.append({"instance_id": g["instance_id"], "class_name": g["class_name"], "start_index": g["start_index"], "view_id": view,
                                 "visible_pixels_normal": count, "visible_pixels_occluded": int(count - hidden.sum()),
                                 "changed_object_pixel_fraction": float(hidden.sum() / count) if count else None,
                                 "border_uniform": bool(np.abs(border - background).max() <= 12)})
    v3_config = json.loads((v3 / "config.json").read_text(encoding="utf-8"))
    result = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "low_light": {
            "conflicting_specifications": {
                "configs/methodology_v3.yaml low_light_scale": v3_config.get("low_light_scale"),
                "simulation/dataset_protocol.make_capture_setup light_scale": 0.1,
                "configs/collection_v2.yaml low_light_scale": 0.1},
            "resolution": "The v3 dev_test low_light groups are simulator renders of the six_class_v2 collection. Every group records "
                          "light_scale 0.1 with dome 100 and key 150. methodology_v3.yaml's 0.35 is the pixel multiplier of the "
                          "synthetic-shift feature bank (policy/shift_bank.synthesize_views); v3 ran with synthetic_shifts false, "
                          "so it never produced an evaluated image.",
            "v3_synthetic_shifts": v3_config.get("synthetic_shifts"),
            "recorded_groups": {c: len(rows) for c, rows in by_condition.items()},
            "recorded_light_scale_dome_key_autoexposure": {c: {str(k): n for k, n in counter.items()} for c, counter in lighting.items()},
            "source_roots": sorted({g["source_root"] for g in by_condition["low_light"]}),
            "effective_low_light_scale": 0.1, "stage2_low_light_scale": cfg["lighting"]["low_light_scale"],
            "dataset_brightness_ratio_low_over_normal": {
                "images": len(ratios), "mean": float(np.mean([r["mean_ratio"] for r in ratios])),
                "min": float(np.min([r["mean_ratio"] for r in ratios])), "max": float(np.max([r["mean_ratio"] for r in ratios])),
                "mean_normal": float(np.mean([r["mean_normal"] for r in ratios])), "mean_low_light": float(np.mean([r["mean_low_light"] for r in ratios]))},
        },
        "partial_occlusion": {
            "source": "simulation/isaac_ycb_environment.IsaacYcbEnvironment.configure_capture",
            "fractions": {k: rules[k] for k in ("width_fraction", "depth_fraction", "height_fraction", "forward_offset_fraction", "lateral_offset_fraction")},
            "groups_checked_against_formula": len(formula_errors), "max_formula_error_m": float(max(formula_errors)),
            "all_enabled_and_fixed": all(g["scene_parameters"]["occluder"]["enabled"] and g["scene_parameters"]["occluder"]["fixed_in_world_during_episode"]
                                         for g in by_condition["partial_occlusion"]),
            "v3_blocker_floats": {"bottom_above_ground_fraction_of_object_height": float(np.mean([r["v3_bottom_above_ground_fraction_of_height"] for r in occluder_rows]))},
            "v3_scene": "free camera, empty scene, object normalized to 0.25 m, camera radius 4.0-5.4 x size; no collider, no support",
            "robot_adaptation": "same size and horizontal placement; bottom on the tabletop (lowered by 0.15 x object height); "
                                "rendered box with a PhysX collider, included in the planner obstacles",
            "v3_dataset_changed_object_pixel_fraction_by_view": {
                view: {"n": sum(r["view_id"] == view for r in v3_occlusion),
                       "mean": float(np.mean([r["changed_object_pixel_fraction"] for r in v3_occlusion if r["view_id"] == view])),
                       "min": float(np.min([r["changed_object_pixel_fraction"] for r in v3_occlusion if r["view_id"] == view])),
                       "max": float(np.max([r["changed_object_pixel_fraction"] for r in v3_occlusion if r["view_id"] == view]))} for view in VIEW_IDS},
            "v3_dataset_measurement": "UNRELIABLE as an occlusion measure: the v3 Normal and Partial Occlusion renders of a group differ in "
                                      "shading over the whole object (about 0.4 of the object pixels change in LEFT, RIGHT, TOP and BACK, "
                                      "where the blocker does not cover the object). The dataset has no object masks and no "
                                      "without-object renders, so the original occlusion cannot be measured per pixel from its images. "
                                      "The v3 blocker is compared through its geometry and by rendering it in the robot scene instead.",
            "nominal_front_occlusion_mean": {k: float(np.mean([r[k] for r in occluder_rows])) for k in
                                             ("nominal_front_occlusion_v3", "nominal_front_occlusion_robot_radius_v3_height", "nominal_front_occlusion_robot")},
        },
        "final_test_accessed": False,
    }
    if abs(cfg["lighting"]["low_light_scale"] - 0.1) > 1e-12 or set(lighting["low_light"]) != {(0.1, 100.0, 150.0, False)}:
        raise SystemExit(f"Low Light settings are not the recorded v3 settings: {lighting['low_light']}")
    tt.write_json(out / "audit.json", result)
    write_csv(out / "v3_occluder_severity.csv", occluder_rows)
    write_csv(out / "v3_low_light_brightness.csv", ratios)
    write_csv(out / "v3_dataset_changed_pixels.csv", v3_occlusion)
    print(json.dumps({"low_light_recorded": result["low_light"]["recorded_light_scale_dome_key_autoexposure"],
                      "dataset_brightness_ratio": result["low_light"]["dataset_brightness_ratio_low_over_normal"],
                      "occluder_formula_error_m": result["partial_occlusion"]["max_formula_error_m"],
                      "v3_floats_by": result["partial_occlusion"]["v3_blocker_floats"],
                      "v3_dataset_changed_pixels_by_view_UNRELIABLE": {k: round(v["mean"], 3) for k, v in
                                                       result["partial_occlusion"]["v3_dataset_changed_object_pixel_fraction_by_view"].items()},
                      "nominal_front_occlusion": result["partial_occlusion"]["nominal_front_occlusion_mean"]}, indent=1))
    return 0


# --------------------------------------------------------------------------- Isaac helpers

def start_app():
    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]                 # Kit parses argv
    app = SimulationApp({"headless": True, "anti_aliasing": 0})   # dataset / Phase 2 render settings
    import carb.settings

    carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
    return app


def object_spec(base, item: dict) -> dict:
    usd = base.BUNDLE / item["asset_path"]
    if base.sha(usd) != item["usd_sha256"]:
        raise RuntimeError(f"USD checksum changed: {item['instance_id']}")
    return {"usd_path": usd.as_posix(), "rotation_xyz_deg": tuple(item["pose_euler_xyz_deg"]), "max_dimension_m": base.OBJECT_MAX_DIMENSION_M}


def scene_for(cfg: dict, tabletop: str):
    """Phase 2 scene with the tabletop dimensions of ``tabletop`` (a stage-1 ID or a table of the stage-2 config)."""
    phase3 = tt.load_phase3_config(ROOT / cfg["tabletop_config"])
    base_id = cfg.get("tables", {}).get(tabletop, {}).get("base_tabletop", tabletop)
    return replace(phase3.scene_config(base_id), camera_resolution_hw=(512, 512))


def table_components(cfg: dict, tabletop: str, scene):
    """Slab and legs when ``tabletop`` is a legged table of the stage-2 config, else None (solid stage-1 block)."""
    spec = cfg.get("tables", {}).get(tabletop)
    return None if spec is None else vs.legged_table_components(scene, spec)


def make_env(app, base, cfg: dict, tabletop: str, scene, item: dict, env_class):
    lights = cfg["lighting"]
    return env_class(app, scene, object_spec=object_spec(base, item), normal_dome_intensity=lights["normal_dome_intensity"],
                     normal_key_intensity=lights["normal_key_intensity"], table_components=table_components(cfg, tabletop, scene))


def make_robot(env, cfg: dict, tabletop: str, scene):
    components = table_components(cfg, tabletop, scene)
    return vs.ShiftRobotViewEnvironment(env, scene, table_obstacles=None if components is None else vs.legged_table_obstacles(components))


def slab_bounds(cfg: dict, tabletop: str, scene):
    """The volume that can block a line of sight to an object on the table: the slab, or the whole solid block."""
    components = table_components(cfg, tabletop, scene)
    return tt.table_box_bounds(scene) if components is None else vs.component_bounds(components[0])


def start_yaw(base, instance_id: str, start: int) -> float:
    from simulation.dataset_protocol import make_capture_setup

    return make_capture_setup(instance_id, base.BASE_SEED + start, "iid_normal", start_index=start, start_count=base.START_COUNT).start_yaw_degrees


def configure_scene(env, robot, cfg: dict, condition: dict, yaw_deg: float) -> dict | None:
    """Object orientation, lights and blocker for one start; the arm is parked at FRONT first. Returns the blocker geometry."""
    env.teleport(robot.q_views["FRONT"], settle_steps=120)
    robot.current_view_id = "FRONT"
    env.set_occluder(None)
    env.set_mug_yaw(-yaw_deg)
    geometry = None
    if condition["occluder"]:
        geometry = vs.occluder_geometry(env.reference_bounds, yaw_deg, env.config.table_top_height_m, cfg["occluder"])
        env.set_occluder(geometry)
    robot.set_extra_obstacles(vs.occluder_obstacles(geometry) if geometry else [])
    env.set_light_scale(float(condition["light_scale"]))
    return geometry


def save_png(path: Path, image) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image)).save(path)


# --------------------------------------------------------------------------- validate (Isaac)

def validate(args) -> int:
    base = baselines()
    cfg = vs.load_stage2_config(args.config)
    out = args.output / "validation" / args.part
    out.mkdir(parents=True, exist_ok=True)
    objects = [o for o in base.dev_test_objects() if not args.objects or any(o["instance_id"].endswith(k) or o["class_name"] == k for k in args.objects)]
    log_file = open(out / "validate.log", "a", encoding="utf-8")

    def log(message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    app = start_app()
    code = 0
    try:
        from simulation.robot_arm.visual_shift_env import ShiftPandaEnv

        lights = cfg["lighting"]
        if args.part == "table":
            code = validate_table(app, base, cfg, objects, out, log, ShiftPandaEnv)
        elif args.part == "low_light":
            code = validate_low_light(app, base, cfg, objects, out, log, ShiftPandaEnv, lights)
        else:
            code = validate_occlusion(app, base, cfg, objects, out, log, ShiftPandaEnv, lights)
    except BaseException:
        traceback.print_exc()
        traceback.print_exc(file=log_file)
        code = 1
    finally:
        log_file.close()
        app.close()
    return code


def validate_low_light(app, base, cfg, objects, out, log, env_class, lights) -> int:
    """Matched Normal / Low Light eye-in-hand images at the six views (T2, start 0): darker, uncompensated, valid."""
    tabletop = cfg["conditions"]["low_light"]["tabletop"]
    scene = scene_for(cfg, tabletop)
    image_cfg = cfg["validation"]["image"]
    rows, parameters, unreachable = [], {}, []
    for item in objects:
        env = make_env(app, base, cfg, tabletop, scene, item, env_class)
        try:
            robot = make_robot(env, cfg, tabletop, scene)
            yaw = start_yaw(base, item["instance_id"], 0)
            configure_scene(env, robot, cfg, cfg["conditions"]["normal"], yaw)
            geometry_before = {"bounds": [np.asarray(b).tolist() for b in env.mug_bounds], "scene": env.scene_prim_bounds(),
                               "q_views": {v: q.tolist() for v, q in robot.q_views.items()}}
            for view in VIEW_IDS:
                if view not in robot.q_views:   # not reachable on this tabletop: no image can be taken there
                    unreachable.append({"instance_id": item["instance_id"], "class_name": item["class_name"], "view_id": view,
                                        "failure_type": robot.view_records[view]["failure_type"],
                                        "min_world_clearance_m": robot.view_records[view]["min_world_clearance_m"]})
                    continue
                env.teleport(robot.q_views[view], settle_steps=120)
                parameters["normal"] = env.set_light_scale(1.0)
                normal = env.capture_rgb()
                parameters["low_light"] = env.set_light_scale(float(lights["low_light_scale"]))
                low = env.capture_rgb()
                env.set_light_scale(1.0)
                folder = out / "images" / item["instance_id"]
                save_png(folder / f"{view.lower()}_normal.png", normal)
                save_png(folder / f"{view.lower()}_low_light.png", low)
                stats_n = vs.image_statistics(normal, saturated_value=image_cfg["saturated_value"], dark_value=image_cfg["dark_value"])
                stats_l = vs.image_statistics(low, saturated_value=image_cfg["saturated_value"], dark_value=image_cfg["dark_value"])
                comparison = vs.low_light_comparison(normal, low, scale=lights["low_light_scale"])
                limits = dict(max_saturated_fraction=image_cfg["max_saturated_fraction"], max_dark_fraction=image_cfg["max_dark_fraction"])
                rows.append({"instance_id": item["instance_id"], "class_name": item["class_name"], "view_id": view, **comparison,
                             "normal_saturated_fraction": stats_n["saturated_fraction"], "low_saturated_fraction": stats_l["saturated_fraction"],
                             "normal_dark_fraction": stats_n["dark_fraction"], "low_dark_fraction": stats_l["dark_fraction"],
                             "low_min": stats_l["min"], "low_max": stats_l["max"], "low_std": stats_l["std"],
                             "normal_problems": vs.judge_image(stats_n, **limits), "low_problems": vs.judge_image(stats_l, **limits)})
            geometry_after = {"bounds": [np.asarray(b).tolist() for b in env.mug_bounds], "scene": env.scene_prim_bounds(),
                              "q_views": {v: q.tolist() for v, q in robot.q_views.items()}}
            if geometry_before != geometry_after:
                raise RuntimeError("Scene geometry changed while switching the lights")
            mine = [r for r in rows if r["instance_id"] == item["instance_id"]]
            log(f"{item['class_name']:7s} {item['instance_id'][-8:]}: mean ratio {np.mean([r['mean_ratio'] for r in mine]):.3f} "
                f"(min {min(r['mean_ratio'] for r in mine):.3f}, max {max(r['mean_ratio'] for r in mine):.3f}); problems "
                f"{sum(bool(r['low_problems']) or bool(r['normal_problems']) for r in mine)}")
        finally:
            env.close()
            app.update()
    ratio = [r["mean_ratio"] for r in rows]
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "tabletop": cfg["conditions"]["low_light"]["tabletop"], "objects": len(objects),
        "image_pairs": len(rows), "unreachable_views_without_images": unreachable, "lighting_normal": parameters.get("normal"), "lighting_low_light": parameters.get("low_light"),
        "mean_ratio": {"mean": float(np.mean(ratio)), "min": float(np.min(ratio)), "max": float(np.max(ratio))},
        "all_darker": all(r["darker"] for r in rows), "any_compensated": any(r["compensated"] for r in rows),
        "invalid_images": sum(bool(r["low_problems"]) or bool(r["normal_problems"]) for r in rows),
        "max_low_saturated_fraction": float(max(r["low_saturated_fraction"] for r in rows)),
        "max_low_dark_fraction": float(max(r["low_dark_fraction"] for r in rows)),
        "geometry_unchanged_by_lighting": True,
        "motion_feasibility": "Low Light changes no geometry: scene, obstacles and view configurations are those of the T2 Normal "
                              "condition. Motion on T2 without the blocker was validated in stage 1 (71/72 views, 350/350 planned "
                              "transitions executed).",
        "passed": bool(all(r["darker"] for r in rows) and not any(r["compensated"] for r in rows)
                       and not any(r["low_problems"] or r["normal_problems"] for r in rows)
                       and parameters["low_light"]["auto_exposure_enabled"] is False),
    }
    summary["provenance"] = validation_provenance(base, cfg)
    tt.write_json(out / "low_light_validation.json", summary)
    write_csv(out / "low_light_images.csv", rows)
    log(f"LOW LIGHT VALIDATION {'PASSED' if summary['passed'] else 'FAILED'}: ratio {summary['mean_ratio']}, lights {parameters.get('low_light')}")
    return 0 if summary["passed"] else 1


def contact_control(env, robot, q_start, accept, *, sigma: float = 0.4, samples: int = 60000, rng_seed: int = 0) -> dict:
    """Drive the arm along a straight joint segment to a sampled goal that ``accept(q, path_reports)`` approves, and
    return the PhysX robot-scene contacts. Used for positive controls (a chosen collider must report contact) and
    for the negative control (free space where the stage-1 solid block used to be must report none)."""
    from simulation.robot_arm.motion_planner import TrajectoryExecutor

    rng = np.random.default_rng(rng_seed)
    kin, checker = robot.kinematics, robot.checker
    goal = None
    for _ in range(samples):
        q = np.clip(q_start + rng.normal(0.0, sigma, 7), kin.lower + 0.05, kin.upper - 0.05)
        details = accept(q, None, None)
        if details is None:
            continue
        path = checker.interpolate(q_start, q, 0.05)
        details = accept(q, [checker.check(x) for x in path], path)
        if details is not None:
            goal = (q, details)
            break
    if goal is None:
        return {"status": "no suitable goal found", "samples": samples}
    env.teleport(q_start, settle_steps=60)
    env.start_contact_monitor()
    TrajectoryExecutor(env, max_settle_steps=60).execute(robot.planner.time_parameterize([q_start, goal[0]]))
    touching = [c for c in env.stop_contact_monitor() if c["min_separation_m"] <= 0.0]
    env.teleport(q_start, settle_steps=120)
    return {"status": "run", "goal_q": goal[0].tolist(), **goal[1], "physx_touching_contacts": len(touching),
            "physx_scene_colliders": sorted({c["scene_collider"] for c in touching})}


def table_controls(env, robot, scene, log) -> dict:
    """PhysX controls for the legged table: the slab and a leg must report contact; the space under the slab must not."""
    from simulation.robot_arm.visual_shift_env import TABLE_ROOT

    checker = robot.checker
    radii = checker.world_spheres.radii
    by_name = {o.name: o for o in robot.obstacles}
    old_lower, old_upper = tt.table_box_bounds(scene)

    def only(names, depth_limit):
        def accept(q, reports, path):
            spheres = checker.sphere_positions(q)
            depth = min(float(np.min(by_name[n].signed_distance(spheres) - radii)) for n in names)
            if depth > depth_limit:
                return None
            if reports is not None and not all(set(r.world_collisions) <= set(names) and r.min_self_clearance_m > 0.0 for r in reports):
                return None
            return {"sphere_model_penetration_m": depth}
        return accept

    def under_slab(q, reports, path):
        spheres = checker.sphere_positions(q)
        inside = np.all((spheres > old_lower + radii[:, None] * 0) & (spheres < old_upper), axis=1) & (spheres[:, 2] < old_upper[2] - 0.06)
        margin = np.min(np.minimum(spheres[:, :2] - old_lower[:2], old_upper[:2] - spheres[:, :2]), axis=1)
        deep = inside & (margin > 0.03)        # sphere center well inside the footprint of the old solid block
        if not deep.any():
            return None
        if reports is not None and not all(r.valid for r in reports):   # the whole motion keeps every planning margin
            return None
        index = int(np.argmax(deep))
        return {"sphere_center_inside_old_block_m": spheres[index].tolist(), "sphere_radius_m": float(radii[index])}

    q_front = robot.q_views["FRONT"]
    controls = {"slab_contact": contact_control(env, robot, q_front, only(("tabletop",), -0.02)),
                "free_space_under_slab": contact_control(env, robot, q_front, under_slab, sigma=0.6)}
    # The leg control starts from the pose under the slab that the free-space control reached, and swings into a leg.
    under = controls["free_space_under_slab"].get("goal_q")
    controls["leg_contact"] = (contact_control(env, robot, np.asarray(under), only(vs.LEG_NAMES, -0.01), sigma=0.25) if under is not None
                               else {"status": "skipped: no pose under the slab was found"})
    controls["slab_contact"]["detected"] = f"{TABLE_ROOT}/tabletop" in controls["slab_contact"].get("physx_scene_colliders", [])
    controls["leg_contact"]["detected"] = any(c.startswith(f"{TABLE_ROOT}/leg_") for c in controls["leg_contact"].get("physx_scene_colliders", []))
    free = controls["free_space_under_slab"]
    free["no_contact"] = free["status"] == "run" and free["physx_touching_contacts"] == 0
    for name, c in controls.items():
        log(f"  control {name}: {c['status']}; contacts {c.get('physx_touching_contacts')} with {c.get('physx_scene_colliders')}; "
            + (f"detected={c['detected']}" if "detected" in c else f"no_contact={c['no_contact']}"))
    env.teleport(q_front, settle_steps=120)
    robot.current_view_id = "FRONT"
    return controls


def run_transitions(env, robot, key: dict, execute: bool) -> list[dict]:
    """Plan all directed transitions between the reachable views; execute them with per-step safety checks when asked."""
    rows = []
    for source, target in tt.PAIRS:
        row = {**key, "source": source, "target": target, "plan_valid": False, "plan_method": None, "plan_failure": None,
               "execution_started": False, "success": None}
        blocked = [v for v in (source, target) if v not in robot.q_views]
        if blocked:
            row["plan_failure"] = f"view {blocked[0]} unreachable ({robot.view_records[blocked[0]]['failure_type']})"
            rows.append(row)
            continue
        planned = tt.plan_transition(robot.planner, robot.q_views[source], robot.q_views[target])
        record = planned["record"]
        row.update(plan_valid=bool(record["plan_success"] and not record["failure_type"]), plan_method=record["plan_method"],
                   plan_failure=record["failure_type"] or None,
                   planned_min_world_clearance_m=record.get("planned_min_world_clearance_m"),
                   planned_min_self_clearance_m=record.get("planned_min_self_clearance_m"),
                   planned_duration_s=record.get("planned_duration_s"), joint_path_length_rad=record.get("joint_path_length_rad"))
        if row["plan_valid"] and execute:
            env.teleport(robot.q_views[source], settle_steps=90)
            result = tt.execute_transition(env, robot.kinematics, robot.checker, planned["trajectory"], robot.targets[target].camera_pose_optical)
            m = result["metrics"]
            row.update(execution_started=True, success=not result["failures"], execution_failures=[f["type"] for f in result["failures"]],
                       executed_duration_s=m.get("executed_duration_s"), physx_contacts=m.get("physx_contacts"),
                       executed_min_world_clearance_m=m.get("executed_min_world_clearance_m"),
                       executed_min_world_clearance_obstacle=m.get("executed_min_world_clearance_obstacle"),
                       executed_min_self_clearance_m=m.get("executed_min_self_clearance_m"),
                       max_tracking_error_rad=m.get("max_tracking_error_rad"),
                       final_camera_position_error_m=m.get("final_camera_position_error_m"),
                       executed_samples=m.get("executed_samples"))
        rows.append(row)
    return rows


def validate_table(app, base, cfg, objects, out, log, env_class) -> int:
    """T2-Table: geometry and collision consistency, object support, six-view reachability, all 30 transitions executed."""
    tabletop = cfg["tabletop"]
    scene = scene_for(cfg, tabletop)
    components = table_components(cfg, tabletop, scene)
    view_cfg = cfg["validation"]["table"]
    object_rows, view_rows, transition_rows, geometry, controls = [], [], [], None, None
    for index, item in enumerate(objects):
        env = make_env(app, base, cfg, tabletop, scene, item, env_class)
        try:
            robot = make_robot(env, cfg, tabletop, scene)
            report = vs.table_geometry_report(components, scene, simulator=env.table_state(), planner_obstacles=robot.obstacles,
                                              other_obstacles=[o for o in robot.obstacles if o.name == "robot_mount"])
            if geometry is None:
                geometry = report
            points, _ = env.object_mesh()
            support = tt.support_report(points, scene, other_obstacles=[o for o in robot.obstacles if o.name in ("robot_mount", "floor")])
            key = {"instance_id": item["instance_id"], "class_name": item["class_name"]}
            for view in VIEW_IDS:
                r = robot.view_records[view]
                row = {**key, "view_id": view, "reachable": r["feasible"], "failure_type": r["failure_type"], "failure_reason": r["failure_reason"],
                       "ik_source": r["ik_source"], "kinematic_solutions": r["kinematic_solutions"],
                       "min_world_clearance_m": r["min_world_clearance_m"], "closest_obstacle": r["closest_obstacle"],
                       "closest_robot_frame": r["closest_robot_frame"], "min_self_clearance_m": r["min_self_clearance_m"],
                       "joint_limit_margin_rad": r["joint_limit_margin_rad"], "change_from_documented_rad": r["change_from_documented_rad"]}
                if r["feasible"]:
                    env.teleport(robot.q_views[view], settle_steps=120)
                    image = env.capture_rgb()
                    error = robot.camera_pose_error(view)
                    save_png(out / "images" / item["instance_id"] / f"{view.lower()}.png", image)
                    stats = vs.image_statistics(image)
                    row.update(camera_position_error_m=error[0], camera_orientation_error_deg=error[1], image_mean=stats["mean"],
                               image_problems=vs.judge_image(stats, max_saturated_fraction=cfg["validation"]["image"]["max_saturated_fraction"],
                                                             max_dark_fraction=cfg["validation"]["image"]["max_dark_fraction"]))
                view_rows.append(row)
            rows = run_transitions(env, robot, key, execute=True)
            transition_rows.extend(rows)
            executed = [t for t in rows if t["execution_started"]]
            object_rows.append({**key, "supported": support["supported"], "support_failed_checks": support["failed_checks"],
                                "support_margin_m": support["support_margin_m"], "support_margin_all_yaws_m": support["support_margin_all_yaws_m"],
                                "bottom_height_error_m": support["bottom_height_error_m"], "geometry_consistent": report["consistent"],
                                "geometry_failed_checks": report["failed_checks"],
                                "views_reachable": sum(r["feasible"] for r in robot.view_records.values()),
                                "transitions_planned": sum(t["plan_valid"] for t in rows), "transitions_executed": len(executed),
                                "transitions_executed_ok": sum(bool(t["success"]) for t in executed),
                                "physx_contacts": int(sum(t.get("physx_contacts") or 0 for t in executed))})
            if index == 0:
                controls = table_controls(env, robot, scene, log)
                # Screenshots: the complete table with robot and object, and one representative blocker placement.
                env.teleport(robot.q_views["FRONT"], settle_steps=120)
                shot, _ = env.capture_overview(view_cfg["overview_eye_m"], view_cfg["overview_look_at_m"],
                                               float(view_cfg["overview_focal_length_mm"]), tuple(view_cfg["overview_resolution_hw"]))
                save_png(out / "screenshots" / "table_overview.png", shot)
                save_png(out / "screenshots" / "eye_in_hand_front.png", env.capture_rgb())
                geometry_occluder = vs.occluder_geometry(env.reference_bounds, 0.0, scene.table_top_height_m, cfg["occluder"])
                env.set_occluder(geometry_occluder)
                shot, _ = env.capture_overview(view_cfg["overview_eye_m"], view_cfg["overview_look_at_m"],
                                               float(view_cfg["overview_focal_length_mm"]), tuple(view_cfg["overview_resolution_hw"]))
                save_png(out / "screenshots" / "table_overview_with_occluder.png", shot)
                save_png(out / "screenshots" / "eye_in_hand_front_with_occluder.png", env.capture_rgb())
                env.set_occluder(None)
            o = object_rows[-1]
            worst = min((r for r in view_rows if r["instance_id"] == item["instance_id"] and r["reachable"]), key=lambda r: r["min_world_clearance_m"])
            log(f"{item['class_name']:7s} {item['instance_id'][-8:]}: supported={o['supported']} consistent={o['geometry_consistent']} "
                f"views {o['views_reachable']}/6 (closest {worst['view_id']} {worst['min_world_clearance_m']:.4f} m to {worst['closest_obstacle']}) "
                f"plans {o['transitions_planned']}/30 executed {o['transitions_executed_ok']}/{o['transitions_executed']} contacts {o['physx_contacts']}"
                + "".join(f" [{r['view_id']}: {r['failure_type']} {r['min_world_clearance_m']:.4f} m]" for r in view_rows
                          if r["instance_id"] == item["instance_id"] and not r["reachable"]))
        finally:
            env.close()
            app.update()
    executed = [t for t in transition_rows if t["execution_started"]]
    planned = [t for t in transition_rows if t["plan_valid"]]
    reachable = [r for r in view_rows if r["reachable"]]
    closest = Counter(t["executed_min_world_clearance_obstacle"] for t in executed)
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "tabletop": tabletop, "objects": len(object_rows), "geometry": geometry,
        "all_objects_geometry_consistent": all(o["geometry_consistent"] for o in object_rows),
        "objects_supported": sum(o["supported"] for o in object_rows),
        "views": len(view_rows), "views_reachable": len(reachable),
        "unreachable_views": [{k: r[k] for k in ("instance_id", "class_name", "view_id", "failure_type", "failure_reason", "min_world_clearance_m",
                                                 "closest_obstacle")} for r in view_rows if not r["reachable"]],
        "min_view_clearance_m": {v: float(min(r["min_world_clearance_m"] for r in reachable if r["view_id"] == v)) for v in VIEW_IDS
                                 if any(r["view_id"] == v for r in reachable)},
        "view_closest_obstacles": dict(Counter(r["closest_obstacle"] for r in reachable)),
        "transitions": len(transition_rows), "transitions_planned": len(planned),
        "plan_methods": dict(Counter(t["plan_method"] for t in planned)),
        "transitions_executed": len(executed), "transitions_executed_ok": sum(bool(t["success"]) for t in executed),
        "execution_failures": dict(Counter(f for t in executed for f in t.get("execution_failures", []))),
        "physx_contacts": int(sum(t.get("physx_contacts") or 0 for t in executed)),
        "min_planned_world_clearance_m": float(min(t["planned_min_world_clearance_m"] for t in planned)),
        "min_executed_world_clearance_m": float(min(t["executed_min_world_clearance_m"] for t in executed)),
        "min_planned_self_clearance_m": float(min(t["planned_min_self_clearance_m"] for t in planned)),
        "min_executed_self_clearance_m": float(min(t["executed_min_self_clearance_m"] for t in executed)),
        "max_tracking_error_rad": float(max(t["max_tracking_error_rad"] for t in executed)),
        "executed_closest_obstacle_counts": dict(closest),
        "executed_samples": int(sum(t.get("executed_samples") or 0 for t in executed)),
        "max_capture_position_error_m": float(max(r["camera_position_error_m"] for r in reachable)),
        "invalid_images": sum(bool(r.get("image_problems")) for r in reachable),
        "controls": controls,
    }
    summary["passed"] = bool(summary["all_objects_geometry_consistent"] and summary["objects_supported"] == len(object_rows)
                             and summary["transitions_executed_ok"] == len(executed) and summary["physx_contacts"] == 0
                             and controls["slab_contact"].get("detected") and controls["leg_contact"].get("detected")
                             and controls["free_space_under_slab"].get("no_contact"))
    summary["provenance"] = validation_provenance(base, cfg)
    tt.write_json(out / "table_validation.json", summary)
    write_csv(out / "table_objects.csv", object_rows)
    write_csv(out / "table_views.csv", view_rows)
    write_csv(out / "table_transitions.csv", transition_rows)
    log(f"TABLE VALIDATION {'PASSED' if summary['passed'] else 'FAILED'}: " + json.dumps({k: summary[k] for k in (
        "objects", "all_objects_geometry_consistent", "objects_supported", "views_reachable", "views", "transitions_planned", "transitions",
        "transitions_executed_ok", "transitions_executed", "physx_contacts", "min_planned_world_clearance_m", "min_executed_world_clearance_m",
        "max_tracking_error_rad")}) + f" unreachable {[(u['instance_id'][-6:], u['view_id']) for u in summary['unreachable_views']]}")
    return 0 if summary["passed"] else 1


def touches_nothing_else(checker, obstacles, names, path, reports, clearance_m: float = 0.004) -> bool:
    """Along ``path`` the sphere model stays clear of every obstacle outside ``names`` and of itself.

    Clear here means not touching (clearance above a few millimetres), not the planning margin: a control
    motion next to the tabletop is inside the 0.02 m margin by design.
    """
    radii = checker.world_spheres.radii
    others = [o for o in obstacles if o.name not in names]
    for q, report in zip(path, reports):
        spheres = checker.sphere_positions(q)
        if report.min_self_clearance_m <= 0.0 or not report.within_limits:
            return False
        if any(float(np.min(o.signed_distance(spheres) - radii)) < clearance_m for o in others):
            return False
    return True


def penetrates_only(checker, obstacles, names, depth_limit: float):
    """Goal filter for a positive contact control: a robot sphere is ``depth_limit`` deep in one of ``names`` and the
    straight motion to the goal touches nothing else in the sphere model."""
    radii = checker.world_spheres.radii
    targets = [o for o in obstacles if o.name in names]

    def accept(q, reports, path):
        spheres = checker.sphere_positions(q)
        depth = min(float(np.min(o.signed_distance(spheres) - radii)) for o in targets)
        if depth > depth_limit:
            return None
        if reports is not None and not touches_nothing_else(checker, obstacles, names, path, reports):
            return None
        return {"sphere_model_penetration_m": depth}
    return accept


def draw_planner_geometry(image, obstacles, cfg, rotation, title: str):
    """Overlay the planner's box obstacles (wireframes) on a third-person screenshot."""
    from PIL import Image, ImageDraw

    from simulation.robot_arm.camera_pose import project_points_usd_camera
    from simulation.robot_arm.motion_planner import BoxObstacle

    view = cfg["validation"]["table"]
    height, width = view["overview_resolution_hw"]
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    colors = {"occluder": (255, 60, 60), "occluder_post": (255, 60, 60), "tabletop": (0, 200, 255), "robot_mount": (160, 160, 160)}
    for obstacle in obstacles:
        if not isinstance(obstacle, BoxObstacle) or abs(obstacle.yaw_rad) > 1e-9:
            continue
        c, h = np.asarray(obstacle.center), np.asarray(obstacle.half_extents)
        corners = np.array([c + h * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pixels, depth = project_points_usd_camera(corners, np.asarray(view["overview_eye_m"], dtype=float), rotation,
                                                  focal_length_mm=float(view["overview_focal_length_mm"]), horizontal_aperture_mm=20.955,
                                                  width=width, height=height)
        if np.any(depth <= 0.05):
            continue
        color = colors.get(obstacle.name, (0, 200, 255))
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    draw.line((tuple(pixels[i]), tuple(pixels[j])), fill=color, width=2 if obstacle.name.startswith("occluder") else 1)
    draw.rectangle((0, 0, width, 20), fill=(12, 12, 14))
    draw.text((6, 4), title, fill=(235, 235, 235))
    return np.asarray(canvas)


def validate_occlusion(app, base, cfg, objects, out, log, env_class, lights) -> int:
    """Partial Occlusion on the stage-2 table: original v3 blocker versus robot-compatible placements.

    For every object and start orientation: the v3 blocker pose (reference, rendered only), each physical
    placement's support, object gap and rendered / PhysX / planner consistency, six-view reachability and
    clearances, the 30 directed transitions (planned for every start, executed for the configured starts),
    and the measured occlusion of the object from each view against the matched Normal render.
    """
    from simulation.robot_arm.visual_shift_env import OCCLUDER_PRIM

    condition, normal = cfg["conditions"]["partial_occlusion"], cfg["conditions"]["normal"]
    tabletop = condition["tabletop"]
    scene = scene_for(cfg, tabletop)
    rules, vcfg = cfg["occluder"], cfg["validation"]["occlusion"]
    threshold = int(cfg["validation"]["image_difference_threshold"])
    reference_variant, physical = vcfg["reference_variant"], list(vcfg["physical_variants"])
    variants = [reference_variant, *physical]
    intrinsics = dict(focal_length_mm=float(scene.camera_focal_length_mm), horizontal_aperture_mm=20.955, width=512, height=512)
    view_rows, scene_rows, transition_rows, controls = [], [], [], {}
    for item in objects:
        env = make_env(app, base, cfg, tabletop, scene, item, env_class)
        try:
            robot = make_robot(env, cfg, tabletop, scene)
            for start in condition["starts"]:
                yaw = start_yaw(base, item["instance_id"], start)
                configure_scene(env, robot, cfg, normal, yaw)          # matched Normal scene: same table, object, yaw and lights
                points, _ = env.object_mesh()
                key = {"instance_id": item["instance_id"], "class_name": item["class_name"], "start_index": start, "start_yaw_deg": yaw}
                normal_records, q_normal = dict(robot.view_records), dict(robot.q_views)
                geometries = {v: vs.occluder_geometry(env.reference_bounds, yaw, scene.table_top_height_m, rules, placement=v) for v in variants}
                mount = [o for o in robot.obstacles if o.name == "robot_mount"]
                records, messages = {}, []
                for variant in variants:
                    geometry = geometries[variant]
                    support = vs.occluder_support_report(geometry, scene, points, tolerance_m=float(rules["support_tolerance_m"]), other_obstacles=mount)
                    row = {**key, "variant": variant, "tabletop": tabletop, "occluder": geometry, "support": support,
                           "v3_panel_position_m": geometry["v3_panel_position_m"], "v3_panel_dimensions_m": geometry["v3_panel_dimensions_m"],
                           "v3_bottom_above_support_m": geometry["v3_bottom_above_support_m"], "panel_shift_from_v3_m": geometry["panel_shift_from_v3_m"],
                           "added_geometry": geometry["added_geometry"]}
                    if variant in physical:
                        env.teleport(q_normal["FRONT"], settle_steps=60)
                        env.set_occluder(geometry)
                        robot.set_extra_obstacles(vs.occluder_obstacles(geometry))
                        state = env.occluder_state()
                        planner = {o.name: o for o in robot.obstacles}
                        consistent = sorted(state["active_parts"]) == sorted(q["name"] for q in geometry["parts"]) == sorted(state["colliding_parts"])
                        for part in geometry["parts"]:
                            lo, hi = vs.part_bounds(part)
                            box = planner["occluder" if part["name"] == "panel" else f"occluder_{part['name']}"]
                            consistent = bool(consistent and np.allclose(state["parts"][part["name"]]["bounds_m"], [lo, hi], atol=1e-6)
                                              and np.allclose(box.center, part["center"], atol=1e-9)
                                              and np.allclose(box.half_extents, np.asarray(part["dimensions"]) / 2, atol=1e-9))
                        records[variant] = dict(robot.view_records)
                        radii = robot.checker.world_spheres.radii
                        for view, r in records[variant].items():
                            spheres = robot.checker.sphere_positions(np.asarray(r["q"]))
                            r["clearance_by_obstacle_m"] = {o.name: float(np.min(o.signed_distance(spheres) - radii)) for o in robot.obstacles}
                        rows = run_transitions(env, robot, {**key, "variant": variant}, execute=start in vcfg["executed_transition_starts"])
                        transition_rows.extend(rows)
                        after = env.occluder_state()
                        executed = [t for t in rows if t["execution_started"]]
                        row.update(simulator_occluder=state, rendered_physx_planner_consistent=consistent,
                                   occluder_fixed_during_execution=bool(after["parts"] == state["parts"]),
                                   views_reachable=sum(r["feasible"] for r in records[variant].values()),
                                   transitions_planned=sum(t["plan_valid"] for t in rows), transitions_executed=len(executed),
                                   transitions_executed_ok=sum(bool(t["success"]) for t in executed),
                                   physx_contacts=int(sum(t.get("physx_contacts") or 0 for t in executed)))
                        messages.append(f"{variant}: supported={support['supported']} gap {support['gap_to_object_m'] * 1000:.0f} mm consistent={consistent} "
                                        f"views {row['views_reachable']}/6 plans {row['transitions_planned']}/30"
                                        + (f" executed {row['transitions_executed_ok']}/{len(executed)}" if executed else ""))
                        if variant not in controls and "CLOSER" in robot.q_views:
                            names = tuple(o.name for o in vs.occluder_obstacles(geometry))
                            # The sphere model is conservative, so the goal must be deep enough for the real links to touch.
                            positive = contact_control(env, robot, robot.q_views["CLOSER"], penetrates_only(robot.checker, robot.obstacles, names, -0.03), sigma=0.3)
                            if positive["status"] != "run":
                                positive = contact_control(env, robot, robot.q_views["FRONT"], penetrates_only(robot.checker, robot.obstacles, names, -0.02), sigma=0.45)
                                positive["start_view"] = "FRONT"
                            positive["detected"] = any(c.startswith(OCCLUDER_PRIM) for c in positive.get("physx_scene_colliders", []))
                            # Negative control: the same motion with the blocker disabled must not touch the blocker prims.
                            start_view = "CLOSER" if positive.get("start_view", "CLOSER") == "CLOSER" else "FRONT"
                            env.set_occluder(None)
                            robot.set_extra_obstacles([])
                            negative = {"status": "skipped: the positive control found no goal"}
                            if positive["status"] == "run":
                                from simulation.robot_arm.motion_planner import TrajectoryExecutor

                                q_from, q_to = robot.q_views[start_view], np.asarray(positive["goal_q"])
                                env.teleport(q_from, settle_steps=60)
                                env.start_contact_monitor()
                                TrajectoryExecutor(env, max_settle_steps=60).execute(robot.planner.time_parameterize([q_from, q_to]))
                                touching = [c for c in env.stop_contact_monitor() if c["min_separation_m"] <= 0.0]
                                env.teleport(robot.q_views["FRONT"], settle_steps=120)
                                negative = {"status": "run", "same_motion_as_positive_control": True, "physx_touching_contacts": len(touching),
                                            "physx_scene_colliders": sorted({c["scene_collider"] for c in touching})}
                            negative["no_contact"] = negative["status"] == "run" and not any(
                                c.startswith(OCCLUDER_PRIM) for c in negative.get("physx_scene_colliders", []))
                            negative["disabled_state"] = env.occluder_state()
                            controls[variant] = {"contact_with_blocker": positive, "free_after_disabling": negative,
                                                 "scene": f"{item['instance_id']} start {start}"}
                            log(f"  controls {variant}: blocker contact {positive.get('physx_touching_contacts')} with {positive.get('physx_scene_colliders')} "
                                f"detected={positive['detected']}; same motion after disabling: contacts {negative.get('physx_touching_contacts')} with "
                                f"{negative.get('physx_scene_colliders')} no_blocker_contact={negative['no_contact']}")
                    scene_rows.append(row)
                # ---- measured occlusion: four renders per view and placement, all from the same camera pose
                env.set_occluder(None)
                robot.set_extra_obstacles([])
                folder = out / "images" / item["instance_id"] / f"start_{start:02d}"
                front = {}
                for view in VIEW_IDS:
                    base_row = {**key, "view_id": view, "reachable_normal": normal_records[view]["feasible"]}
                    if view not in q_normal:
                        for variant in variants:
                            view_rows.append({**base_row, "variant": variant, "measurement": "not measured: view unreachable on this table",
                                              "reachable": False, "reachability_failure_type": normal_records[view]["failure_type"],
                                              "reachability_failure_reason": normal_records[view]["failure_reason"],
                                              "min_world_clearance_m": normal_records[view]["min_world_clearance_m"],
                                              "closest_obstacle": normal_records[view]["closest_obstacle"]})
                        continue
                    env.teleport(q_normal[view], settle_steps=120)
                    q_before = env.get_joint_positions()
                    clear = env.capture_rgb()
                    usd = env.camera_world_pose_usd()
                    env.set_object_visible(False)
                    empty = env.capture_rgb()
                    save_png(folder / f"{view.lower()}_normal.png", clear)
                    geometric = tt.geometric_visibility(points, usd[:3, 3], usd[:3, :3], **intrinsics, center=robot.center,
                                                        table_bounds=slab_bounds(cfg, tabletop, scene),
                                                        robot_sphere_centers=robot.checker.sphere_positions(q_before),
                                                        robot_sphere_radii=robot.checker.world_spheres.radii)
                    sample = points[np.linspace(0, len(points) - 1, min(len(points), 4000)).astype(int)]
                    for variant in variants:
                        geometry = geometries[variant]
                        env.set_occluder(geometry, collide=False)     # rendering only: the arm is at rest at the view
                        occluded_empty = env.capture_rgb()
                        env.set_object_visible(True)
                        occluded = env.capture_rgb()
                        env.set_object_visible(False)
                        panel = np.asarray(geometry["parts"][0]["center"])
                        mask = vs.box_silhouette_mask(geometry["parts"], usd[:3, 3], usd[:3, :3], **intrinsics)
                        nearer = bool(np.linalg.norm(panel - usd[:3, 3]) < np.linalg.norm(robot.center - usd[:3, 3]))
                        visibility = vs.occlusion_visibility(clear, empty, occluded, occluded_empty, threshold=threshold, blocker_mask=mask, blocker_nearer=nearer)
                        behind = np.zeros(len(sample), dtype=bool)
                        for part in geometry["parts"]:
                            behind |= tt._segment_hits_box(usd[:3, 3], sample, *vs.part_bounds(part))
                        # Reliable: the object is in the image and the camera did not move between the four renders.
                        # A large image-only excess is reported separately (shadow or low-contrast pixels outside the silhouette).
                        drift = float(np.max(np.abs(env.get_joint_positions() - q_before)))
                        reliable = bool(visibility["visible_pixels_normal"] >= 200 and drift < 2e-3)
                        record = records.get(variant, normal_records)[view]
                        save_png(folder / f"{view.lower()}_{variant}.png", occluded)
                        view_rows.append({
                            **base_row, "variant": variant, "measurement": "measured", "reachable": record["feasible"],
                            "reachability_failure_type": record["failure_type"], "reachability_failure_reason": record["failure_reason"],
                            "min_world_clearance_m": record["min_world_clearance_m"], "closest_obstacle": record["closest_obstacle"],
                            "min_self_clearance_m": record["min_self_clearance_m"],
                            "clearance_to_occluder_m": min((v for k, v in record.get("clearance_by_obstacle_m", {}).items() if k.startswith("occluder")), default=None),
                            "clearance_to_object_m": record.get("clearance_by_obstacle_m", {}).get("mug"),
                            "clearance_to_tabletop_m": record.get("clearance_by_obstacle_m", {}).get("tabletop"),
                            "occluder_panel_dimensions_m": geometry["dimensions_m"], "occluder_panel_position_m": geometry["world_position_m"],
                            "v3_panel_position_m": geometry["v3_panel_position_m"], "panel_shift_from_v3_m": geometry["panel_shift_from_v3_m"],
                            "added_geometry": geometry["added_geometry"], **visibility, "measurement_reliable": reliable,
                            "shadow_sensitive": bool(visibility["image_only_excess"] > vcfg["unreliable_measure_disagreement"]),
                            "blocker_nearer_than_object": nearer, "geometric_fraction_points_behind_blocker": float(behind.mean()),
                            "object_center_in_fov": geometric["object_center_in_fov"], "fraction_points_in_fov": geometric["fraction_points_in_fov"],
                            "object_outside_fov": not geometric["object_center_in_fov"] or geometric["fraction_points_in_fov"] < 0.5,
                            "geometric_fraction_behind_robot_spheres": geometric["fraction_in_fov_points_behind_robot_spheres"],
                            "geometric_fraction_behind_table": geometric["fraction_in_fov_points_behind_table"],
                            "camera_pose_drift_rad": drift})
                        if view == "FRONT":
                            front[variant] = visibility["occlusion_fraction"]
                    env.set_occluder(None)
                    env.set_object_visible(True)
                for r in view_rows:
                    if r["instance_id"] == item["instance_id"] and r["start_index"] == start and r.get("occlusion_fraction") is not None:
                        r["front_occlusion_fraction"] = front.get(r["variant"])
                        r["less_occluded_than_front"] = bool(front.get(r["variant"], 0.0) - r["occlusion_fraction"] >= vcfg["alternative_view_gain_min"])
                mine = [r for r in view_rows if r["instance_id"] == item["instance_id"] and r["start_index"] == start and r.get("occlusion_fraction") is not None]
                log(f"{item['class_name']:7s} {item['instance_id'][-8:]} start {start} yaw {yaw:6.1f}: " + "; ".join(messages))
                for variant in variants:
                    log(f"    occlusion {variant:18s} " + " ".join(f"{r['view_id'][:2]}={r['occlusion_fraction']:.2f}" for r in mine if r["variant"] == variant)
                        + f"  unreliable {sum(not r['measurement_reliable'] for r in mine if r['variant'] == variant)}")
                if not (out / "screenshots" / "overview_normal.png").exists():
                    view_cfg = cfg["validation"]["table"]
                    shot_args = (view_cfg["overview_eye_m"], view_cfg["overview_look_at_m"], float(view_cfg["overview_focal_length_mm"]),
                                 tuple(view_cfg["overview_resolution_hw"]))
                    env.teleport(q_normal["FRONT"], settle_steps=120)
                    shot, rotation = env.capture_overview(*shot_args)
                    save_png(out / "screenshots" / "overview_normal.png", shot)
                    for variant in physical:
                        env.set_occluder(geometries[variant])
                        robot.set_extra_obstacles(vs.occluder_obstacles(geometries[variant]))
                        shot, rotation = env.capture_overview(*shot_args)
                        save_png(out / "screenshots" / f"overview_{variant}.png", shot)
                        save_png(out / "screenshots" / f"overview_{variant}_planner_geometry.png",
                                 draw_planner_geometry(shot, robot.obstacles, cfg, rotation,
                                                       f"{variant}: planner boxes (red: blocker, cyan: table)"))
                        save_png(out / "screenshots" / f"front_{variant}.png", env.capture_rgb())
                        if "RIGHT" in robot.q_views:
                            env.teleport(robot.q_views["RIGHT"], settle_steps=120)
                            save_png(out / "screenshots" / f"right_{variant}.png", env.capture_rgb())
                            env.teleport(q_normal["FRONT"], settle_steps=120)
                    env.set_occluder(None)
                    robot.set_extra_obstacles([])
                    save_png(out / "screenshots" / "front_normal.png", env.capture_rgb())
        finally:
            env.close()
            app.update()

    measured = [r for r in view_rows if r.get("occlusion_fraction") is not None]
    reference = {(r["instance_id"], r["start_index"], r["view_id"]): r for r in measured if r["variant"] == reference_variant}
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tabletop": tabletop, "scenes": len({(r["instance_id"], r["start_index"]) for r in scene_rows}),
               "reference_variant": reference_variant, "selected_variant": rules["vertical_placement"], "variants": {}, "controls": controls}
    for variant in variants:
        scenes = [r for r in scene_rows if r["variant"] == variant]
        rows = [r for r in measured if r["variant"] == variant]
        transitions = [t for t in transition_rows if t.get("variant") == variant]
        executed = [t for t in transitions if t["execution_started"]]
        planned = [t for t in transitions if t["plan_valid"]]
        fronts = [r for r in rows if r["view_id"] == "FRONT"]
        keys = {(r["instance_id"], r["start_index"]) for r in rows}
        entry = {
            "scenes": len(scenes), "supported": sum(r["support"]["supported"] for r in scenes),
            "support_failed_checks": dict(Counter(c for r in scenes for c in r["support"]["failed_checks"])),
            "bottom_above_table_m": {"min": float(min(r["support"]["bottom_above_table_m"] for r in scenes)),
                                     "max": float(max(r["support"]["bottom_above_table_m"] for r in scenes))},
            "v3_bottom_above_support_m": {"min": float(min(r["v3_bottom_above_support_m"] for r in scenes)),
                                          "max": float(max(r["v3_bottom_above_support_m"] for r in scenes))},
            "max_panel_shift_from_v3_m": float(max(np.max(np.abs(r["panel_shift_from_v3_m"])) for r in scenes)),
            "min_edge_margin_m": float(min(r["support"]["edge_margin_m"] for r in scenes)),
            "min_gap_to_object_m": float(min(r["support"]["gap_to_object_m"] for r in scenes)),
            "occlusion_fraction_by_view": {v: {"mean": float(np.mean([r["occlusion_fraction"] for r in rows if r["view_id"] == v])),
                                               "min": float(np.min([r["occlusion_fraction"] for r in rows if r["view_id"] == v])),
                                               "max": float(np.max([r["occlusion_fraction"] for r in rows if r["view_id"] == v])),
                                               "n": sum(r["view_id"] == v for r in rows)} for v in VIEW_IDS if any(r["view_id"] == v for r in rows)},
            "front_meaningfully_obstructed": sum(r["occlusion_fraction"] >= vcfg["front_meaningful_occlusion_min"] for r in fronts),
            "front_measurements": len(fronts),
            "scenes_with_a_less_occluded_alternative_view": sum(any(r["less_occluded_than_front"] for r in rows if (r["instance_id"], r["start_index"]) == k
                                                                    and r["view_id"] != "FRONT") for k in keys),
            "unreliable_measurements": sum(not r["measurement_reliable"] for r in rows), "measurements": len(rows),
            "shadow_sensitive_measurements": sum(r["shadow_sensitive"] for r in rows),
            "mean_image_only_excess": float(np.mean([r["image_only_excess"] for r in rows])),
            "views_object_outside_fov": sum(bool(r["object_outside_fov"]) for r in rows),
            "max_robot_sphere_obstruction": float(max(r["geometric_fraction_behind_robot_spheres"] for r in rows)),
        }
        if variant != reference_variant:
            deltas = [(r["view_id"], r["occlusion_fraction"] - reference[(r["instance_id"], r["start_index"], r["view_id"])]["occlusion_fraction"])
                      for r in rows if (r["instance_id"], r["start_index"], r["view_id"]) in reference]
            entry["occlusion_difference_from_v3_reference"] = {
                v: {"mean": float(np.mean([d for w, d in deltas if w == v])), "mean_abs": float(np.mean([abs(d) for w, d in deltas if w == v])),
                    "max_abs": float(np.max([abs(d) for w, d in deltas if w == v]))} for v in VIEW_IDS if any(w == v for w, _ in deltas)}
            all_views = [r for r in view_rows if r["variant"] == variant]
            entry.update(
                rendered_physx_planner_consistent=sum(bool(r.get("rendered_physx_planner_consistent")) for r in scenes),
                occluder_fixed_during_execution=sum(bool(r.get("occluder_fixed_during_execution")) for r in scenes),
                views=len(all_views), views_reachable=sum(bool(r["reachable"]) for r in all_views),
                unreachable_views=[{k: r.get(k) for k in ("instance_id", "class_name", "start_index", "view_id", "reachability_failure_type",
                                                          "min_world_clearance_m", "closest_obstacle")} for r in all_views if not r["reachable"]],
                min_clearance_to_occluder_m=float(min(r["clearance_to_occluder_m"] for r in all_views if r.get("clearance_to_occluder_m") is not None)),
                transitions=len(transitions), transitions_planned=len(planned),
                transitions_blocked_by_unreachable_view=sum(str(t["plan_failure"]).startswith("view ") for t in transitions),
                planning_failures=sum(t["plan_failure"] is not None and not str(t["plan_failure"]).startswith("view ") for t in transitions),
                plan_methods=dict(Counter(t["plan_method"] for t in planned)),
                transitions_executed=len(executed), transitions_executed_ok=sum(bool(t["success"]) for t in executed),
                execution_failures=dict(Counter(f for t in executed for f in t.get("execution_failures", []))),
                physx_contacts=int(sum(t.get("physx_contacts") or 0 for t in executed)),
                min_planned_world_clearance_m=float(min(t["planned_min_world_clearance_m"] for t in planned)),
                min_executed_world_clearance_m=float(min(t["executed_min_world_clearance_m"] for t in executed)) if executed else None,
                min_executed_self_clearance_m=float(min(t["executed_min_self_clearance_m"] for t in executed)) if executed else None,
                max_tracking_error_rad=float(max(t["max_tracking_error_rad"] for t in executed)) if executed else None,
                executed_closest_obstacle_counts=dict(Counter(t["executed_min_world_clearance_obstacle"] for t in executed)))
            control = controls.get(variant, {})
            entry["passed"] = bool(entry["supported"] == len(scenes) and entry["rendered_physx_planner_consistent"] == len(scenes)
                                   and entry["occluder_fixed_during_execution"] == len(scenes) and entry["planning_failures"] == 0
                                   and entry["transitions_executed_ok"] == len(executed) and entry["physx_contacts"] == 0
                                   and control.get("contact_with_blocker", {}).get("detected") and control.get("free_after_disabling", {}).get("no_contact"))
        summary["variants"][variant] = entry
    summary["passed"] = bool(summary["variants"][rules["vertical_placement"]].get("passed"))
    summary["provenance"] = validation_provenance(base, cfg)
    tt.write_json(out / "occlusion_validation.json", summary)
    tt.write_json(out / "occlusion_scenes.json", scene_rows)
    write_csv(out / "occlusion_views.csv", view_rows)
    write_csv(out / "occlusion_transitions.csv", transition_rows)
    for variant, e in summary["variants"].items():
        log(f"{variant}: supported {e['supported']}/{e['scenes']} FRONT occlusion {e['occlusion_fraction_by_view']['FRONT']['mean']:.3f} "
            f"[{e['occlusion_fraction_by_view']['FRONT']['min']:.3f}, {e['occlusion_fraction_by_view']['FRONT']['max']:.3f}] unreliable {e['unreliable_measurements']}"
            + ("" if variant == reference_variant else f" views {e['views_reachable']}/{e['views']} plans {e['transitions_planned']}/{e['transitions']} "
               f"executed {e['transitions_executed_ok']}/{e['transitions_executed']} contacts {e['physx_contacts']} passed={e['passed']}"))
    log(f"OCCLUSION VALIDATION ({rules['vertical_placement']}) {'PASSED' if summary['passed'] else 'FAILED'}")
    return 0 if summary["passed"] else 1


# --------------------------------------------------------------------------- run (Isaac)

def run(args) -> int:
    base = baselines()
    cfg = vs.load_stage2_config(args.config)
    out = args.output
    provenance = build_provenance(base, cfg)
    check_resume(base, out, provenance)       # before Isaac Sim starts: fail fast, write nothing
    git = base.git_state()
    unknown = [c for c in args.conditions if c not in cfg["conditions"]]
    if unknown:
        raise SystemExit(f"Unknown conditions: {unknown}")
    objects = [o for o in base.dev_test_objects() if not args.objects or any(o["instance_id"].endswith(k) or o["class_name"] == k for k in args.objects)]
    app = start_app()
    bridge = worker_log = None
    code = 0
    try:
        from integration.live_policy import JsonWorkerBridge
        from simulation.robot_arm.motion_planner import obstacle_to_dict
        from simulation.robot_arm.visual_shift_env import ShiftPandaEnv

        tag = "_".join(args.conditions)
        worker_log = open(out / f"worker_{tag}_{args.stage}.log", "w", encoding="utf-8")
        bridge = JsonWorkerBridge([str(args.worker_python), str(ROOT / "scripts" / "r2_robot_baselines.py"), "worker"], worker_log)
        models = base.frozen_models()
        lights = cfg["lighting"]
        invocation = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": args.stage, "conditions": args.conditions, "git": git,
                      "provenance_fingerprint": provenance["fingerprint"], "episodes_run": 0, "episodes_reused": 0, "errors": [],
                      "recognizer": {"sha256": base.sha(base.V3 / "recognizer" / "best.pt"),
                                     "calibration_sha256": base.sha(base.V3 / "recognizer" / "calibration.json")},
                      "policies": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in models.items()}, "isaac_sim": cfg["isaac_sim_version"]}
        for name in args.conditions:
            condition = cfg["conditions"][name]
            starts = [s for s in STAGES[args.stage] if s in condition["starts"]]
            scene = scene_for(cfg, condition["tabletop"])
            for item in objects:
                todo = [(s, m) for s in starts for m in base.METHODS
                        if not (episode_directory(out, name, item["instance_id"], s, m) / "episode.json").exists()]
                invocation["episodes_reused"] += len(starts) * len(base.METHODS) - len(todo)
                if not todo:
                    continue
                env = make_env(app, base, cfg, condition["tabletop"], scene, item, ShiftPandaEnv)
                robot = None
                try:
                    robot = make_robot(env, cfg, condition["tabletop"], scene)
                    for start in starts:
                        pending = [m for s, m in todo if s == start]
                        if not pending:
                            continue
                        yaw = start_yaw(base, item["instance_id"], start)
                        geometry = configure_scene(env, robot, cfg, condition, yaw)
                        lighting = env.lighting_parameters()
                        scene_record = {
                            "condition": name, "tabletop": condition["tabletop"], "table_bounds_m": [v.tolist() for v in tt.table_box_bounds(scene)],
                            "instance_id": item["instance_id"], "class_name": item["class_name"], "start_index": start, "start_yaw_deg": yaw,
                            "object_yaw_deg": -yaw, "lighting": lighting, "occluder": geometry, "simulator_occluder": env.occluder_state(),
                            "table": env.table_state(),
                            "object_scale": env.object_scale, "view_center_m": robot.center.tolist(), "view_radius_m": robot.radius,
                            "obstacles": [obstacle_to_dict(o) for o in robot.obstacles], "view_ik": robot.ik_report,
                            "infeasible_views": [v for v in VIEW_IDS if v not in robot.q_views], "camera_resolution_hw": [512, 512],
                            "provenance_fingerprint": provenance["fingerprint"]}
                        tt.write_json(out / name / "scenes" / item["instance_id"] / f"start_{start:02d}.json", scene_record)
                        if abs(lighting["light_scale"] - condition["light_scale"]) > 1e-12 or (geometry is not None) != bool(condition["occluder"]):
                            raise RuntimeError("Scene does not match the condition")
                        for method in pending:
                            meta = {"instance_id": item["instance_id"], "class_name": item["class_name"],
                                    "class_index": base.CLASS_NAMES.index(item["class_name"]), "stage_object": "dev_test",
                                    "start_index": start, "start_yaw_deg": yaw, "object_yaw_deg": -yaw, "condition": name,
                                    "tabletop": condition["tabletop"], "light_scale": lighting["light_scale"],
                                    "dome_intensity": lighting["dome_intensity"], "key_intensity": lighting["key_intensity"],
                                    "occluder_enabled": geometry is not None,
                                    "scene_record": f"scenes/{item['instance_id']}/start_{start:02d}.json",
                                    "git_commit": git["commit"], "git_tracked_files_modified": git["tracked_files_modified"],
                                    "provenance_fingerprint": provenance["fingerprint"],
                                    "episode_id": f"{name}/{item['instance_id']}/start_{start:02d}/{method}",
                                    "group_id": f"{item['instance_id']}_start_{start:03d}_{name}"}
                            directory = episode_directory(out, name, item["instance_id"], start, method)
                            if "FRONT" not in robot.q_views:   # the initial view itself cannot be reached: nothing is observed
                                episode = {**meta, "method": method, "views": [], "num_views": 0, "status": "failed", "correct": False,
                                           "termination_reason": "initial_view_infeasible", "motion_failure": "infeasible_viewpoint",
                                           "motion_success": False, "steps": []}
                                tt.write_json(directory / "episode.json", episode)
                            else:
                                episode = base.run_episode(robot, bridge, directory, method, meta)
                                if env.light_scale != condition["light_scale"]:
                                    raise RuntimeError("Light scale changed during an episode")
                            invocation["episodes_run"] += 1
                            print(f"[{invocation['episodes_run']:3d}] {name:17s} {item['class_name']:7s} {item['instance_id'][-6:]} s{start} {method:14s} "
                                  f"{'-'.join(episode['views']):30s} pred {episode.get('predicted_class', '-'):7s} ok={int(episode['correct'])} "
                                  f"{episode['termination_reason']:20s} sim {episode.get('robot_sim_time_s', 0.0):.2f}s"
                                  + (f" FAILED: {episode['motion_failure']}" if episode["status"] == "failed" else ""), flush=True)
                    tt.write_json(out / name / "moves" / f"{item['instance_id']}_{args.stage}.json", robot.moves)
                except Exception as error:   # a run error is not a result: the remaining episodes stay unrun and are listed
                    traceback.print_exc()
                    invocation["errors"].append({"condition": name, "instance_id": item["instance_id"], "error": f"{type(error).__name__}: {error}"})
                    code = 1
                finally:
                    env.close()
                    app.update()
        invocation["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tt.write_json(out / f"run_manifest_{tag}_{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}.json", invocation)
        print(f"STAGE {args.stage} {args.conditions} DONE: run {invocation['episodes_run']}, reused {invocation['episodes_reused']}, "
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


# --------------------------------------------------------------------------- verify (CPU)

def load_condition(out: Path, condition: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / condition / "episodes").glob("*/start_*/*/episode.json"))]


def verify(args) -> int:
    """Replay every stage-2 episode from its saved images with freshly loaded frozen models, and check the schedule.

    Also writes the single-image (unfused) probabilities of every observation, which the episode logs
    do not contain (they log the fused belief).
    """
    from PIL import Image

    from evaluation.stop_diagnostics import AlwaysStopPolicy
    from integration.live_policy import ObservedPolicyWorker
    from policy.actions import Action
    from policy.offline import FixedSequencePolicy, RandomPolicy
    from policy.train_bc import LearnedBCPolicy
    from policy.train_ppo import LearnedPPOPolicy
    from simulation.camera_views import CameraViewPlanner
    from vision.inference import ResNet18Recognizer

    base = baselines()
    cfg = vs.load_stage2_config(args.config)
    out = args.output
    provenance = build_provenance(base, cfg)
    saved = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    models = base.frozen_models()
    frozen = json.loads((base.V3 / "benchmark" / "selection_frozen.json").read_text(encoding="utf-8"))
    hashes = {"recognizer": base.sha(base.V3 / "recognizer" / "best.pt"), "calibration": base.sha(base.V3 / "recognizer" / "calibration.json"),
              **{k: base.sha(v["path"]) for k, v in models.items()}}
    problems = []
    if hashes["recognizer"] != frozen["recognizer"]["checkpoint_sha256"] or hashes["calibration"] != frozen["recognizer"]["calibration_sha256"]:
        problems.append("recognizer files differ from the v3 freeze")
    for name, entry in models.items():
        if hashes[name] != entry["sha256"]:
            problems.append(f"policy checkpoint {name} differs from the v3 freeze")
    if saved["fingerprint"] != provenance["fingerprint"]:
        problems.append(f"current code/config fingerprint differs from the run's: {base.provenance_differences(saved, provenance)}")
    recognizer = ResNet18Recognizer(base.V3 / "recognizer" / "best.pt", device="cpu", calibration_path=base.V3 / "recognizer" / "calibration.json")
    fixed = {"front_only": AlwaysStopPolicy(), "fixed_sequence": FixedSequencePolicy(),
             "bc_full": LearnedBCPolicy(models["bc_full"]["path"]), "ppo_bc_nostop": LearnedPPOPolicy(models["ppo_bc_nostop"]["path"])}
    engine = ObservedPolicyWorker(recognizer, fixed["front_only"])
    objects = base.dev_test_objects()
    stats = {"episodes": 0, "steps_replayed": 0, "max_probability_diff": 0.0, "action_mismatches": 0, "prediction_mismatches": 0,
             "termination_mismatches": 0, "images_missing": 0, "moves": 0, "moves_failed": 0, "physx_contacts": 0}
    schedule, observations, checksums, image_owner = {}, [], {}, {}
    for name, condition in cfg["conditions"].items():
        episodes = {(e["instance_id"], e["start_index"], e["method"]): e for e in load_condition(out, name)}
        expected = [(o["instance_id"], s, m) for o in objects for s in condition["starts"] for m in base.METHODS]
        missing = [k for k in expected if k not in episodes]
        extra = [k for k in episodes if k not in expected]
        schedule[name] = {"scheduled": len(expected), "present": len(episodes), "missing": len(missing), "unexpected": len(extra),
                          "completed": sum(e["status"] == "completed" for e in episodes.values()),
                          "failed": sum(e["status"] == "failed" for e in episodes.values()),
                          "failure_kinds": dict(Counter(e["motion_failure"] for e in episodes.values() if e["status"] == "failed"))}
        if missing or extra:
            problems.append(f"{name}: {len(missing)} scheduled episode(s) missing, {len(extra)} unexpected")
        for key, e in sorted(episodes.items()):
            directory = episode_directory(out, name, *key)
            label = f"{name}/{key[0]}/start_{key[1]:02d}/{key[2]}"
            checksums[label] = base.sha(directory / "episode.json")
            stats["episodes"] += 1
            if e.get("provenance_fingerprint") != saved["fingerprint"] or e.get("condition") != name or e.get("episode_id") != label:
                problems.append(f"{label}: identity or fingerprint mismatch")
            if abs(e.get("light_scale", -1) - condition["light_scale"]) > 1e-12 or bool(e.get("occluder_enabled")) != bool(condition["occluder"]) \
                    or e.get("tabletop") != condition["tabletop"]:
                problems.append(f"{label}: scene fields do not match the condition")
            if not e["steps"]:
                continue
            for text in base.check_episode_structure(e):
                problems.append(f"{label}: {text}")
            for m in (s["move"] for s in e["steps"] if s["move"] is not None):
                stats["moves"] += 1
                stats["moves_failed"] += int(not m.get("success", False))
                stats["physx_contacts"] += int(m.get("physx_robot_scene_contacts", 0))
            engine.policy = RandomPolicy(base.random_scene_seed(e["instance_id"], e["start_index"])) if e["method"] == "random" else fixed[e["method"]]
            engine.recognizer.reset()
            planner = CameraViewPlanner()
            planner.reset()
            for s in e["steps"]:
                image = directory / s["image"]
                if not image.exists():
                    stats["images_missing"] += 1
                    problems.append(f"{label}: image missing {s['image']}")
                    break
                digest = base.sha(image)
                if image_owner.setdefault(str(image), label) != label:
                    problems.append(f"{label}: image attributed to two episodes")
                with Image.open(image) as handle:
                    rgb = np.asarray(handle.convert("RGB"))
                single = recognizer.predict(rgb).class_probabilities
                result = engine.handle({"operation": "observe", "image_path": str(image.resolve()),
                                        "current_view": list(planner.current_view), "history_mask": list(planner.history_mask),
                                        "legal_action_mask": [bool(v) for v in planner.legal_action_mask]})
                stats["steps_replayed"] += 1
                stats["max_probability_diff"] = max(stats["max_probability_diff"],
                                                    float(np.max(np.abs(np.asarray(result["probabilities"]) - np.asarray(s["probabilities"])))))
                if planner.current_view_id != s["view_id"]:
                    problems.append(f"{label}: replayed view differs at step {s['index']}")
                if result["prediction"] != s["prediction"]:
                    stats["prediction_mismatches"] += 1
                    problems.append(f"{label}: replayed prediction differs at step {s['index']}")
                if result["action"] != s["action"]:
                    stats["action_mismatches"] += 1
                    problems.append(f"{label}: replayed action differs at step {s['index']}")
                if result["termination_reason"] != s["termination_reason"]:
                    stats["termination_mismatches"] += 1
                    problems.append(f"{label}: replayed termination differs at step {s['index']}")
                image_stats = vs.image_statistics(rgb)
                observations.append({"condition": name, "instance_id": e["instance_id"], "class_name": e["class_name"], "start_index": e["start_index"],
                                     "method": e["method"], "step": s["index"], "view_id": s["view_id"], "image_sha256": digest,
                                     "image_mean": image_stats["mean"], "image_constant": image_stats["constant"],
                                     "single_probabilities": [float(v) for v in single],
                                     "single_p_true": float(single[e["class_index"]]),
                                     "single_entropy": float(-np.sum(single * np.log(np.clip(single, 1e-12, 1.0)))),
                                     "single_correct": bool(int(np.argmax(single)) == e["class_index"]),
                                     "fused_p_true": float(s["probabilities"][e["class_index"]]), "fused_entropy": s["entropy"],
                                     "fused_correct": bool(s["prediction"] == e["class_index"])})
                if image_stats["constant"]:
                    problems.append(f"{label}: empty image at step {s['index']}")
                if result["termination_reason"] or result["action"] is None or s["action"] is None or s is e["steps"][-1]:
                    break
                planner.step(Action(s["action"]))
    combined = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    result = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "output": str(out), "fingerprint": saved["fingerprint"], "model_hashes": hashes,
              "model_hashes_match_v3_freeze": not any("freeze" in p for p in problems), "temperature": recognizer.temperature,
              "schedule": schedule, "statistics": stats, "episode_logs_sha256": combined, "problems": problems, "passed": not problems}
    tt.write_json(out / "verification.json", result)
    tt.write_json(out / "episode_log_checksums.json", {"combined_sha256": combined, "episode_json_sha256": checksums})
    tt.write_json(out / "observations.json", observations)
    print(json.dumps({"schedule": schedule, "statistics": stats}, indent=1))
    print(f"problems: {len(problems)}")
    for line in problems[:20]:
        print("  ", line)
    print("VERIFICATION", "PASSED" if not problems else "FAILED")
    return 0 if not problems else 1


def main() -> int:
    base_python = Path(r"C:\Users\PC\miniconda3\python.exe")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("audit", "validate", "run", "verify"))
    parser.add_argument("--config", type=Path, default=vs.DEFAULT_STAGE2_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--part", choices=("table", "low_light", "occlusion"), default="table")
    parser.add_argument("--stage", choices=tuple(STAGES), default="pilot")
    parser.add_argument("--conditions", nargs="+", default=["normal", "low_light", "partial_occlusion"])
    parser.add_argument("--objects", nargs="*", default=None, help="limit to class names or instance-id suffixes (debugging)")
    parser.add_argument("--worker-python", type=Path, default=base_python)
    args = parser.parse_args()
    return {"audit": audit, "validate": validate, "run": run, "verify": verify}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
