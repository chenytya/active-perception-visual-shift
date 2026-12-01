"""R2 Phase 3, stage 2: visual distribution shifts in the Panda scene (CPU core).

* the Methodology v3 partial-occlusion blocker expressed in the robot scene, with the one adaptation
  the robot needs (it stands on the tabletop instead of floating);
* a named-view robot environment that keeps infeasible views as recorded failures instead of raising,
  and plans around extra obstacles such as the blocker;
* image checks for the Low Light validation and the visible-fraction measure for occlusion.

The Low Light condition has no geometry: it only scales the two scene lights (see ``visual_shift_env``).
Nothing here imports Isaac Sim.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from simulation.camera_views import VIEW_IDS
from simulation.robot_arm import tabletop as tt
from simulation.robot_arm.kinematics import IKSettings
from simulation.robot_arm.motion_planner import BoxObstacle, CollisionChecker, MotionPlanner
from simulation.robot_arm.robot_views import MotionError, RobotViewEnvironment

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE2_CONFIG = ROOT / "configs" / "r2_phase3_stage2_visual_shift.yaml"


def load_stage2_config(path: Path | str = DEFAULT_STAGE2_CONFIG) -> dict:
    import yaml

    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    for name, condition in raw["conditions"].items():
        if condition["occluder"] and abs(float(condition["light_scale"]) - 1.0) > 1e-12:
            raise ValueError(f"{name}: Low Light and Partial Occlusion are evaluated independently, never combined")
        if condition["tabletop"] != raw["tabletop"]:
            raise ValueError(f"{name}: every stage-2 condition uses the {raw['tabletop']} tabletop")
    if raw["tabletop"] not in raw.get("tables", {}):
        raise ValueError("The stage-2 tabletop must be one of the configured tables")
    return raw


# --------------------------------------------------------------------------- four-legged table

LEG_NAMES = ("leg_front_left", "leg_front_right", "leg_rear_left", "leg_rear_right")   # front = -Y (FRONT view side), left = -X


def legged_table_components(scene, spec: dict) -> list[dict]:
    """Slab and four legs of a table whose top surface is the scene's tabletop (same width, depth and height).

    The slab spans the full tabletop; each leg runs from the floor to the underside of the slab, with its
    outer faces ``leg_inset_m`` inside the slab edge. Every component is an axis-aligned box and is used
    three times: as a rendered prim, as that prim's PhysX collider, and as a planner obstacle.
    """
    lower, upper = tt.table_box_bounds(scene)
    center_xy, half_xy, top = (lower[:2] + upper[:2]) / 2.0, (upper[:2] - lower[:2]) / 2.0, float(upper[2])
    thickness, (leg_x, leg_y), inset = float(spec["slab_thickness_m"]), spec["leg_size_xy_m"], float(spec["leg_inset_m"])
    leg_height = top - thickness
    if thickness <= 0 or leg_height <= 0 or min(leg_x, leg_y) <= 0 or inset < 0:
        raise ValueError("Invalid table dimensions")
    if 2 * (inset + leg_x) > 2 * half_xy[0] or 2 * (inset + leg_y) > 2 * half_xy[1]:
        raise ValueError("The legs do not fit under the slab")
    components = [{"name": "tabletop", "role": "slab", "center": [float(center_xy[0]), float(center_xy[1]), top - thickness / 2.0],
                   "half_extents": [float(half_xy[0]), float(half_xy[1]), thickness / 2.0], "color_rgb": list(spec["slab_color_rgb"])}]
    offset = (half_xy[0] - inset - leg_x / 2.0, half_xy[1] - inset - leg_y / 2.0)
    for name, (sx, sy) in zip(LEG_NAMES, ((-1, -1), (1, -1), (-1, 1), (1, 1))):
        components.append({"name": name, "role": "leg",
                           "center": [float(center_xy[0] + sx * offset[0]), float(center_xy[1] + sy * offset[1]), leg_height / 2.0],
                           "half_extents": [leg_x / 2.0, leg_y / 2.0, leg_height / 2.0], "color_rgb": list(spec["leg_color_rgb"])})
    return components


def component_bounds(component: dict) -> tuple[np.ndarray, np.ndarray]:
    center, half = np.asarray(component["center"], dtype=float), np.asarray(component["half_extents"], dtype=float)
    return center - half, center + half


def legged_table_obstacles(components: list[dict]) -> list[BoxObstacle]:
    return [BoxObstacle(c["name"], tuple(c["center"]), tuple(c["half_extents"])) for c in components]


def table_geometry_report(components: list[dict], scene, *, simulator: dict | None = None, planner_obstacles=None,
                          other_obstacles=(), tolerance_m: float = 1e-6) -> dict:
    """Is the table physically coherent, and do the rendered, PhysX and planner geometries agree?

    ``simulator`` is ``ShiftPandaEnv.table_state()``: per-component world bounds and collider flags read
    back from the stage, plus what became of the solid block of stage 1.
    """
    lower, upper = tt.table_box_bounds(scene)
    slab = next(c for c in components if c["role"] == "slab")
    legs = [c for c in components if c["role"] == "leg"]
    slab_lower, slab_upper = component_bounds(slab)
    checks = {
        "five_components": len(components) == 5 and len(legs) == 4,
        "slab_top_at_tabletop_height": abs(slab_upper[2] - upper[2]) <= tolerance_m,
        "slab_footprint_is_the_tabletop": bool(np.allclose(slab_lower[:2], lower[:2], atol=tolerance_m)
                                               and np.allclose(slab_upper[:2], upper[:2], atol=tolerance_m)),
        "legs_reach_the_slab_underside": all(abs(component_bounds(c)[1][2] - slab_lower[2]) <= tolerance_m for c in legs),
        "legs_do_not_pass_through_the_top": all(component_bounds(c)[1][2] <= slab_lower[2] + tolerance_m for c in legs),
        "legs_stand_on_the_floor": all(abs(component_bounds(c)[0][2]) <= tolerance_m for c in legs),
        "legs_inside_the_slab_footprint": all(bool(np.all(component_bounds(c)[0][:2] >= slab_lower[:2] - tolerance_m)
                                                   and np.all(component_bounds(c)[1][:2] <= slab_upper[:2] + tolerance_m)) for c in legs),
    }
    clearances = {}
    for obstacle in other_obstacles:   # robot mount etc.: the table must not touch them
        corners = np.concatenate([np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                                  for lo, hi in (component_bounds(c) for c in components)])
        clearances[obstacle.name] = float(np.min(obstacle.signed_distance(corners)))
    checks["clear_of_other_scene_geometry"] = all(v > 0.0 for v in clearances.values())
    report = {"components": components, "clearance_to_other_obstacles_m": clearances}
    if planner_obstacles is not None:
        by_name = {o.name: o for o in planner_obstacles}
        checks["planner_matches_components"] = all(
            c["name"] in by_name and np.allclose(by_name[c["name"]].center, c["center"], atol=tolerance_m)
            and np.allclose(by_name[c["name"]].half_extents, c["half_extents"], atol=tolerance_m) for c in components)
        checks["planner_has_no_solid_block"] = "table" not in by_name
    if simulator is not None:
        checks["simulator_matches_components"] = all(
            c["name"] in simulator["components"]
            and np.allclose(simulator["components"][c["name"]]["bounds_m"], [b.tolist() for b in component_bounds(c)], atol=tolerance_m)
            for c in components)
        checks["every_component_has_an_enabled_collider"] = all(
            v["has_collider"] and v["collision_enabled"] and v["visible"] for v in simulator["components"].values())
        checks["solid_block_removed"] = simulator["solid_block"]["active"] is False
        report["simulator"] = simulator
    else:
        report["simulator"] = tt.NOT_VERIFIED
    failed = [name for name, ok in checks.items() if not ok]
    return {**report, "checks": checks, "failed_checks": failed, "consistent": not failed and simulator is not None}


# --------------------------------------------------------------------------- occluder

PLACEMENTS = ("v3_floating", "v3_pose_with_post", "on_table")


def occluder_geometry(reference_bounds, start_yaw_deg: float, table_top_z: float, rules: dict, placement: str | None = None) -> dict:
    """The v3 blocker for one object and start orientation, in the robot scene.

    Methodology v3 (``IsaacYcbEnvironment.configure_capture``) keeps the object fixed and turns the
    camera ring by the start yaw; the blocker sits between the object and the start FRONT camera,
    offset to the camera's right, yawed with the start, and stays fixed in the world for the whole
    group. The robot scene keeps the camera views fixed and turns the object by minus the start yaw,
    so the same blocker is always on the FRONT side (-Y), offset along +X, and axis-aligned. It does
    not move when the camera moves.

    ``reference_bounds`` are the object's world bounds at yaw 0 (the v3 ``object_size``). The panel's
    size and horizontal placement follow the v3 fractions exactly in every placement:

    * ``v3_floating``: the original. The panel is centered on the object's center height, so its
      bottom is 0.15 x object height above the support surface. Not physically supported.
    * ``v3_pose_with_post``: the same panel at the same pose, plus a thin post from the tabletop to the
      panel's underside. The only added geometry is the post.
    * ``on_table``: the panel lowered by 0.15 x object height so that it stands on the tabletop.
    """
    placement = placement or rules.get("vertical_placement", "v3_pose_with_post")
    if placement not in PLACEMENTS:
        raise ValueError(f"Unknown occluder placement: {placement}")
    lower, upper = (np.asarray(v, dtype=float) for v in reference_bounds)
    size, center = upper - lower, (lower + upper) / 2.0
    angle = math.radians(start_yaw_deg)
    projected_width = abs(math.cos(angle)) * size[0] + abs(math.sin(angle)) * size[1]
    dimensions = np.array([projected_width * rules["width_fraction"], max(size) * rules["depth_fraction"],
                           size[2] * rules["height_fraction"]])
    forward = max(size) * rules["forward_offset_fraction"]
    lateral = projected_width * rules["lateral_offset_fraction"]
    v3_position = np.array([center[0] + lateral, center[1] - forward, center[2]])
    position = v3_position.copy()
    if placement == "on_table":
        position[2] = table_top_z + dimensions[2] / 2.0
    parts = [{"name": "panel", "center": position.tolist(), "dimensions": dimensions.tolist()}]
    if placement == "v3_pose_with_post":
        gap = float(position[2] - dimensions[2] / 2.0 - table_top_z)
        side = float(max(size) * rules.get("post_size_fraction", rules["depth_fraction"]))
        if gap > 1e-9:
            parts.append({"name": "post", "center": [float(position[0]), float(position[1]), table_top_z + gap / 2.0],
                          "dimensions": [side, side, gap]})
    lows = np.array([np.asarray(q["center"]) - np.asarray(q["dimensions"]) / 2.0 for q in parts])
    highs = np.array([np.asarray(q["center"]) + np.asarray(q["dimensions"]) / 2.0 for q in parts])
    return {
        "enabled": True, "placement": placement, "parts": parts,
        "world_position_m": position.tolist(), "dimensions_m": dimensions.tolist(), "world_yaw_deg": 0.0,
        "start_yaw_deg": float(start_yaw_deg), "projected_width_m": float(projected_width),
        "forward_offset_m": float(forward), "lateral_offset_m": float(lateral),
        "bounds_m": [lows.min(axis=0).tolist(), highs.max(axis=0).tolist()],
        "v3_panel_position_m": v3_position.tolist(), "v3_panel_dimensions_m": dimensions.tolist(),
        "v3_bottom_above_support_m": float(v3_position[2] - dimensions[2] / 2.0 - table_top_z),
        "panel_shift_from_v3_m": (position - v3_position).tolist(),
        "added_geometry": [q["name"] for q in parts if q["name"] != "panel"],
        "fixed_in_world_during_episode": True, "color_rgb": list(rules.get("color_rgb", (0.12, 0.14, 0.16))),
    }


def part_bounds(part: dict) -> tuple[np.ndarray, np.ndarray]:
    center, half = np.asarray(part["center"], dtype=float), np.asarray(part["dimensions"], dtype=float) / 2.0
    return center - half, center + half


def occluder_obstacles(geometry: dict) -> list[BoxObstacle]:
    """Planner boxes of the blocker: ``occluder`` (panel) and, when present, ``occluder_post``."""
    return [BoxObstacle("occluder" if q["name"] == "panel" else f"occluder_{q['name']}", tuple(q["center"]),
                        tuple(np.asarray(q["dimensions"]) / 2.0)) for q in geometry["parts"]]


def occluder_support_report(geometry: dict, scene, object_points=None, *, tolerance_m: float = 1e-4, other_obstacles=()) -> dict:
    """Is the blocker supported by the tabletop, clear of the object and clear of other scene geometry?

    Supported means: its lowest part rests on the tabletop, every part's footprint is on the tabletop,
    and the parts are stacked without a gap (the panel on the post, or the panel on the table).
    """
    lower, upper = (np.asarray(v, dtype=float) for v in geometry["bounds_m"])
    table_lower, table_upper = tt.table_box_bounds(scene)
    edge_margin = float(min(np.min(lower[:2] - table_lower[:2]), np.min(table_upper[:2] - upper[:2])))
    bottom_error = float(lower[2] - table_upper[2])
    panel = next(q for q in geometry["parts"] if q["name"] == "panel")
    panel_bottom = float(part_bounds(panel)[0][2])
    below = [float(part_bounds(q)[1][2]) for q in geometry["parts"] if q["name"] != "panel"]
    panel_gap = panel_bottom - (max(below) if below else float(table_upper[2]))
    checks = {"footprint_on_table": edge_margin >= 0.0, "bottom_on_table": abs(bottom_error) <= tolerance_m,
              "panel_rests_on_support": abs(panel_gap) <= tolerance_m,
              "above_table_surface": bottom_error >= -tolerance_m}
    object_gap = None
    if object_points is not None:
        points = np.asarray(object_points, dtype=float)
        object_gap = float(min(np.min(o.signed_distance(points)) for o in occluder_obstacles(geometry)))
        checks["clear_of_object"] = object_gap > 0.0
    corners = np.concatenate([np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                              for lo, hi in (part_bounds(q) for q in geometry["parts"])])
    clearances = {o.name: float(np.min(o.signed_distance(corners))) for o in other_obstacles}
    checks["clear_of_other_scene_geometry"] = all(v > 0.0 for v in clearances.values())
    failed = [name for name, ok in checks.items() if not ok]
    return {"supported": not failed, "failed_checks": failed, "checks": checks, "edge_margin_m": edge_margin,
            "bottom_above_table_m": bottom_error, "panel_gap_to_support_m": float(panel_gap), "gap_to_object_m": object_gap,
            "clearance_to_other_obstacles_m": clearances}


# --------------------------------------------------------------------------- robot view environment

class ShiftRobotViewEnvironment(RobotViewEnvironment):
    """``RobotViewEnvironment`` for the shifted scenes.

    Two differences from Phase 2, both needed because a scene may now contain the blocker:

    * the planner's obstacle list is the Phase 2 list plus ``extra_obstacles``;
    * a view without a valid collision-free configuration is recorded in ``view_records`` instead of
      aborting the object, and ``move_to`` that view raises ``MotionError("infeasible_viewpoint")``
      before anything is planned or executed. The Phase 2 episode loop turns that into a
      ``motion_failure`` termination. No other view is substituted.

    IK selection is the Phase 2 rule (``tabletop.evaluate_views``), and moving, execution and the
    success criteria are the unmodified ``RobotViewEnvironment.move_to``.
    """

    def __init__(self, env, config, *, extra_obstacles=(), table_obstacles=None, **kwargs) -> None:
        self.extra_obstacles = list(extra_obstacles)
        # When given, these boxes (slab and legs) replace the solid "table" block of the Phase 2 obstacle list.
        self.table_obstacles = None if table_obstacles is None else list(table_obstacles)
        self.view_records: dict = {}
        self.infeasible_requests = 0
        super().__init__(env, config, **kwargs)

    def refresh_geometry(self) -> dict:
        reference = getattr(self.env, "reference_bounds", self.env.mug_bounds)
        center, radius = self.config.view_geometry(reference)
        self.center, self.radius = np.asarray(center), float(radius)
        self.targets = self.config.view_targets(center, radius)
        planning = self.config.planning
        spec = getattr(self.env, "object_spec", None)
        scene_obstacles = self.config.obstacles(reference, getattr(self.env, "object_radial_extent", None) if spec else None)
        if self.table_obstacles is not None:
            scene_obstacles = [o for o in scene_obstacles if o.name != "table"] + list(self.table_obstacles)
        self.obstacles = scene_obstacles + list(self.extra_obstacles)
        self.checker = CollisionChecker(self.kinematics, self.obstacles,
                                        world_margin_m=float(planning.get("world_margin_m", 0.02)),
                                        self_margin_m=float(planning.get("self_margin_m", 0.005)))
        self.planner = MotionPlanner(self.checker, self.planner_settings)
        self.view_records = tt.evaluate_views(self.kinematics, self.checker, self.targets, self.documented, self.center,
                                              ik_settings=IKSettings())
        self.q_views = {v: np.asarray(r["q"], dtype=float) for v, r in self.view_records.items() if r["feasible"]}
        self.ik_report = {v: {"feasible": r["feasible"], "source": r["ik_source"], "failure_type": r["failure_type"],
                              "failure_reason": r["failure_reason"], "position_error_m": r["position_residual_m"],
                              "orientation_error_deg": r["orientation_residual_deg"],
                              "change_from_documented_rad": r["change_from_documented_rad"],
                              "min_world_clearance_m": r["min_world_clearance_m"], "min_self_clearance_m": r["min_self_clearance_m"],
                              "closest_obstacle": r["closest_obstacle"]} for v, r in self.view_records.items()}
        return self.ik_report

    def set_extra_obstacles(self, obstacles) -> dict:
        self.extra_obstacles = list(obstacles)
        return self.refresh_geometry()

    def move_to(self, view_id: str) -> dict:
        if view_id in VIEW_IDS and view_id not in self.q_views:
            self.infeasible_requests += 1
            record = self.view_records.get(view_id, {})
            # Nothing is planned or executed; the arm stays where it is.
            raise MotionError(f"View {view_id} has no valid collision-free configuration in this scene "
                              f"({record.get('failure_type')}: {record.get('failure_reason')})", "infeasible_viewpoint")
        return super().move_to(view_id)


# --------------------------------------------------------------------------- image checks

def image_statistics(image, *, saturated_value: int = 250, dark_value: int = 5) -> dict:
    """Validity statistics of one uint8 RGB image."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        return {"valid_array": False}
    luminance = image.astype(np.float64).mean(axis=2)
    return {"valid_array": True, "shape": list(image.shape), "mean": float(image.mean()), "std": float(image.std()),
            "mean_rgb": image.reshape(-1, 3).mean(axis=0).tolist(), "min": int(image.min()), "max": int(image.max()),
            "saturated_fraction": float((luminance >= saturated_value).mean()), "dark_fraction": float((luminance <= dark_value).mean()),
            "constant": bool(image.max() == image.min())}


def judge_image(stats: dict, *, max_saturated_fraction: float, max_dark_fraction: float) -> list[str]:
    """Reasons an image is not usable (empty list: usable). A dark image is expected under Low Light and is not a fault."""
    if not stats.get("valid_array"):
        return ["not a uint8 RGB array"]
    problems = []
    if stats["constant"]:
        problems.append("constant image (empty frame)")
    if stats["saturated_fraction"] > max_saturated_fraction:
        problems.append(f"saturated: {stats['saturated_fraction']:.2f} of the pixels")
    if stats["dark_fraction"] > max_dark_fraction:
        problems.append(f"black: {stats['dark_fraction']:.2f} of the pixels")
    return problems


def low_light_comparison(normal, low, *, scale: float) -> dict:
    """Did the image darken as a light scale of ``scale`` implies, and did nothing compensate for it?

    With exposure fixed, a scene lit only by the two scaled lights would darken linearly in radiance;
    the tone mapping and 8-bit output make the pixel ratio differ from ``scale``, so the measured ratio
    is reported rather than tested against a target. Compensation (auto exposure) would show as a
    ratio near 1.
    """
    normal, low = np.asarray(normal, dtype=np.float64), np.asarray(low, dtype=np.float64)
    ratio = float(low.mean() / max(normal.mean(), 1e-9))
    bright = normal.mean(axis=2) > 32
    pixel_ratio = low.mean(axis=2)[bright] / normal.mean(axis=2)[bright]
    return {"light_scale": float(scale), "mean_normal": float(normal.mean()), "mean_low_light": float(low.mean()),
            "mean_ratio": ratio, "median_pixel_ratio": float(np.median(pixel_ratio)) if bright.any() else None,
            "darker": bool(low.mean() < normal.mean()), "compensated": bool(ratio > 0.9),
            "fraction_pixels_darker": float((low.mean(axis=2) < normal.mean(axis=2)).mean())}


def changed_pixels(first, second, threshold: int = 8) -> np.ndarray:
    return np.abs(np.asarray(first, dtype=np.int16) - np.asarray(second, dtype=np.int16)).max(axis=2) > threshold


def box_silhouette_mask(parts: list[dict], camera_position, camera_rotation_usd, *, focal_length_mm: float,
                        horizontal_aperture_mm: float, width: int, height: int) -> np.ndarray:
    """Image mask of the blocker's boxes (convex hull of each box's projected corners)."""
    from PIL import Image, ImageDraw

    from simulation.robot_arm.camera_pose import project_points_usd_camera

    canvas = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for part in parts:
        lo, hi = part_bounds(part)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pixels, depth = project_points_usd_camera(corners, camera_position, camera_rotation_usd, focal_length_mm=focal_length_mm,
                                                  horizontal_aperture_mm=horizontal_aperture_mm, width=width, height=height)
        if np.any(depth <= 0.01):
            continue
        hull = tt.convex_hull_2d(pixels)
        if len(hull) >= 3:
            draw.polygon([tuple(float(v) for v in q) for q in hull], fill=1, outline=1)
    return np.asarray(canvas, dtype=bool)


def occlusion_visibility(with_object, without_object, with_object_occluded, without_object_occluded, *, threshold: int = 8,
                         blocker_mask=None, blocker_nearer: bool | None = None) -> dict:
    """Occlusion of the object by the blocker, from four renders at one camera pose.

    ``with_object`` / ``without_object``: the matched scene without the blocker, object shown and
    hidden. The pixels that differ are the object pixels of the Normal image (``visible_pixels_normal``).
    ``*_occluded``: the same two renders with the blocker present.

    ``occlusion_fraction = 1 - visible_pixels_occluded / visible_pixels_normal``.

    Two estimates of the hidden pixels are returned:

    * image only: a Normal object pixel is hidden when the two blocker renders agree there (the object
      makes no difference). This over-counts where the blocker is *behind* the object and has a
      similar color.
      It also over-counts object pixels that lose their contrast in the blocker's shadow.
    * geometry gated (the reported value when ``blocker_mask`` is given): the pixel must additionally
      lie inside the blocker's projected silhouette, with the blocker nearer to the camera than the
      object. A pixel outside the silhouette cannot be hidden by the blocker, so shadow and
      behind-the-object effects are excluded. ``image_only_excess`` is what the gate removed.
    """
    reference = changed_pixels(with_object, without_object, threshold)
    same_with_blocker = ~changed_pixels(with_object_occluded, without_object_occluded, threshold)
    count = int(reference.sum())
    hidden_image_only = reference & same_with_blocker
    out = {"visible_pixels_normal": count, "object_pixel_fraction_of_image": float(count / reference.size), "object_in_image": bool(count > 0),
           "occlusion_fraction_image_only": float(hidden_image_only.sum() / count) if count else None}
    if blocker_mask is not None:
        in_front = np.asarray(blocker_mask, dtype=bool) if blocker_nearer else np.zeros_like(reference)
        hidden = hidden_image_only & in_front
        out["method"] = "image differencing gated by the blocker's projected silhouette"
        out["blocker_silhouette_pixels"] = int(np.asarray(blocker_mask, dtype=bool).sum())
    else:
        hidden = hidden_image_only
        out["method"] = "image differencing only"
    visible = int(count - hidden.sum())
    out.update(visible_pixels_occluded=visible, visible_fraction=float(visible / count) if count else None,
               occlusion_fraction=float(hidden.sum() / count) if count else None,
               image_only_excess=float((hidden_image_only.sum() - hidden.sum()) / count) if count else None)
    return out


__all__ = ["DEFAULT_STAGE2_CONFIG", "LEG_NAMES", "ShiftRobotViewEnvironment", "component_bounds", "legged_table_components",
           "legged_table_obstacles", "table_geometry_report", "changed_pixels", "image_statistics", "judge_image",
           "load_stage2_config", "low_light_comparison", "occluder_geometry", "occluder_obstacles", "occluder_support_report",
           "occlusion_visibility", "PLACEMENTS", "box_silhouette_mask", "part_bounds"]
