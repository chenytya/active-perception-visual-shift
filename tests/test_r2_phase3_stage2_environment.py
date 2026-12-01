"""CPU tests for the R2 Phase 3 stage-2 environment: the four-legged T2-Table and the Partial Occlusion blocker.

They cover the table geometry and its planner obstacles, the v3 blocker placements and their support
checks, the occlusion measure, infeasible-view handling, the stage-2 configuration and the resume rule.
Nothing here starts Isaac Sim.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from simulation.camera_views import VIEW_IDS
from simulation.robot_arm import tabletop as tt
from simulation.robot_arm import visual_shift as vs
from simulation.robot_arm.camera_pose import look_at_rotation_usd
from simulation.robot_arm.robot_views import MotionError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("r2_phase3_stage2_visual_shift", ROOT / "scripts" / "r2_phase3_stage2_visual_shift.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cfg():
    return vs.load_stage2_config()


@pytest.fixture(scope="module")
def scene(script, cfg):
    return script.scene_for(cfg, "T2_Table")


@pytest.fixture(scope="module")
def components(script, cfg, scene):
    return script.table_components(cfg, "T2_Table", scene)


class FakeEnv:
    """Geometry-only stand-in for the simulator scene (nominal mug at yaw 0)."""

    physics_dt = 1.0 / 120.0

    def __init__(self, scene):
        size = np.asarray(scene.mug_nominal_size_m)
        lower = np.array([-size[0] / 2, -size[1] / 2, scene.table_top_height_m])
        self.mug_bounds = self.reference_bounds = (lower, lower + size)
        self.object_spec = {"usd_path": "x"}
        self.object_radial_extent = float(np.hypot(size[0], size[1]) / 2)
        self.mug_yaw_deg = 0.0
        self.q = np.zeros(7)

    def get_joint_positions(self):
        return self.q.copy()


# --------------------------------------------------------------------------- configuration

def test_stage2_uses_one_table_and_changes_one_factor_per_condition(cfg, script, scene) -> None:
    assert cfg["tabletop"] == "T2_Table" and list(cfg["conditions"]) == ["normal", "low_light", "partial_occlusion"]
    conditions = cfg["conditions"]
    assert {c["tabletop"] for c in conditions.values()} == {"T2_Table"} and all(c["starts"] == [0, 1, 2, 3] for c in conditions.values())
    assert (conditions["normal"]["light_scale"], conditions["normal"]["occluder"]) == (1.0, False)
    assert (conditions["low_light"]["light_scale"], conditions["low_light"]["occluder"]) == (0.1, False)
    assert (conditions["partial_occlusion"]["light_scale"], conditions["partial_occlusion"]["occluder"]) == (1.0, True)
    assert conditions["low_light"]["normal_reference"] == conditions["partial_occlusion"]["normal_reference"] == "normal"
    assert cfg["lighting"]["low_light_scale"] == 0.1 and cfg["lighting"]["auto_exposure"] is False
    # Same dimensions as the stage-1 T2 block, same robot, camera, views and safety margins as Phase 2.
    assert scene.table_half_extents_xy_m == (0.20, 0.15) and scene.table_top_height_m == 0.30
    base = tt.load_phase3_config().base
    for field in ("base_position_m", "base_yaw_deg", "camera_tilt_deg", "camera_position_in_hand_m", "camera_focal_length_mm",
                  "view_radius_scale", "planning", "ik", "validation"):
        assert getattr(scene, field) == getattr(base, field)
    assert scene.planning["world_margin_m"] == 0.02 and scene.planning["self_margin_m"] == 0.005
    assert STAGES_TOTAL(script, cfg) == (180, 720)


def STAGES_TOTAL(script, cfg):
    per_start = 12 * 5 * len(cfg["conditions"])
    return per_start * len(script.STAGES["pilot"]), per_start * len(script.STAGES["extended"])


def test_config_rejects_combined_shifts_and_mixed_tables(cfg, tmp_path) -> None:
    import yaml

    raw = json.loads(json.dumps(cfg))
    raw["conditions"]["partial_occlusion"]["light_scale"] = 0.1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="never combined"):
        vs.load_stage2_config(path)
    raw = json.loads(json.dumps(cfg))
    raw["conditions"]["low_light"]["tabletop"] = "T0"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="every stage-2 condition"):
        vs.load_stage2_config(path)


# --------------------------------------------------------------------------- four-legged table

def test_table_has_a_slab_and_four_legs_with_the_t2_dimensions(components, scene) -> None:
    assert [c["name"] for c in components] == ["tabletop", *vs.LEG_NAMES]
    slab_lower, slab_upper = vs.component_bounds(components[0])
    np.testing.assert_allclose(slab_upper - slab_lower, [0.40, 0.30, 0.02])
    assert slab_upper[2] == pytest.approx(0.30)
    for leg in components[1:]:
        lower, upper = vs.component_bounds(leg)
        np.testing.assert_allclose(upper - lower, [0.03, 0.03, 0.28])
        assert lower[2] == pytest.approx(0.0) and upper[2] == pytest.approx(slab_lower[2])       # floor to the slab underside
        assert np.all(np.abs(leg["center"][:2]) + 0.015 <= np.array([0.20, 0.15]) - 0.02 + 1e-12)   # inset from the edge
    signs = {(np.sign(c["center"][0]), np.sign(c["center"][1])) for c in components[1:]}
    assert signs == {(-1, -1), (1, -1), (-1, 1), (1, 1)}
    assert components[1]["name"] == "leg_front_left" and components[1]["center"][0] < 0 and components[1]["center"][1] < 0


def test_table_geometry_report_checks_planner_and_simulator(components, scene) -> None:
    base = [o for o in scene.obstacles(None)]
    mount = [o for o in base if o.name == "robot_mount"]
    planner = [o for o in base if o.name != "table"] + vs.legged_table_obstacles(components)
    good = {"components": {c["name"]: {"bounds_m": [b.tolist() for b in vs.component_bounds(c)], "has_collider": True,
                                       "collision_enabled": True, "visible": True} for c in components},
            "solid_block": {"active": False}}
    report = vs.table_geometry_report(components, scene, simulator=good, planner_obstacles=planner, other_obstacles=mount)
    assert report["consistent"] and not report["failed_checks"] and report["clearance_to_other_obstacles_m"]["robot_mount"] > 0.05
    # Without a simulator read-back nothing is declared consistent.
    assert not vs.table_geometry_report(components, scene, planner_obstacles=planner)["consistent"]
    # The solid stage-1 block left in the planner or in the simulator is detected.
    assert "planner_has_no_solid_block" in vs.table_geometry_report(components, scene, simulator=good, planner_obstacles=base
                                                                    + vs.legged_table_obstacles(components))["failed_checks"]
    leftover = {**good, "solid_block": {"active": True}}
    assert "solid_block_removed" in vs.table_geometry_report(components, scene, simulator=leftover, planner_obstacles=planner)["failed_checks"]
    # A component without an enabled collider, or at the wrong place, is detected.
    broken = json.loads(json.dumps(good))
    broken["components"]["leg_rear_right"]["collision_enabled"] = False
    assert "every_component_has_an_enabled_collider" in vs.table_geometry_report(components, scene, simulator=broken, planner_obstacles=planner)["failed_checks"]
    moved = json.loads(json.dumps(good))
    moved["components"]["tabletop"]["bounds_m"][1][2] = 0.31
    assert "simulator_matches_components" in vs.table_geometry_report(components, scene, simulator=moved, planner_obstacles=planner)["failed_checks"]
    # A leg that pokes through the top or does not reach the floor is detected.
    bad = json.loads(json.dumps(components))
    bad[2]["half_extents"][2] = 0.16
    bad[2]["center"][2] = 0.16
    failed = vs.table_geometry_report(bad, scene)["failed_checks"]
    assert "legs_do_not_pass_through_the_top" in failed and "legs_reach_the_slab_underside" in failed


def test_legged_table_replaces_the_solid_block_in_the_planner_and_frees_the_space_below(components, scene) -> None:
    robot = vs.ShiftRobotViewEnvironment(FakeEnv(scene), scene, table_obstacles=vs.legged_table_obstacles(components))
    names = [o.name for o in robot.obstacles]
    assert "table" not in names and {"tabletop", *vs.LEG_NAMES, "mug", "robot_mount", "floor"} <= set(names)
    solid = vs.ShiftRobotViewEnvironment(FakeEnv(scene), scene)
    assert "table" in [o.name for o in solid.obstacles]
    under = np.array([[0.0, 0.0, 0.14]])                       # the middle of the old solid block
    assert min(float(o.signed_distance(under)[0]) for o in robot.obstacles if o.name in ("tabletop", *vs.LEG_NAMES)) > 0.1
    assert next(o for o in solid.obstacles if o.name == "table").signed_distance(under)[0] < 0
    on_top = np.array([[0.1, 0.05, 0.299]])
    assert next(o for o in robot.obstacles if o.name == "tabletop").signed_distance(on_top)[0] < 0
    # The six views of the nominal mug are the same configurations on both tables (the legs are out of the way).
    assert set(robot.q_views) == set(solid.q_views) == set(VIEW_IDS)
    for view in VIEW_IDS:
        np.testing.assert_allclose(robot.q_views[view], solid.q_views[view], atol=1e-9)


# --------------------------------------------------------------------------- occluder

BOUNDS = (np.array([-0.05, -0.04, 0.30]), np.array([0.05, 0.04, 0.40]))


def test_occluder_follows_the_v3_formula_in_every_placement(cfg) -> None:
    rules = cfg["occluder"]
    for yaw in (0.0, 30.0, 143.0, 270.0):
        a = np.radians(yaw)
        width = abs(np.cos(a)) * 0.10 + abs(np.sin(a)) * 0.08
        geometries = {p: vs.occluder_geometry(BOUNDS, yaw, 0.30, rules, placement=p) for p in vs.PLACEMENTS}
        for g in geometries.values():
            np.testing.assert_allclose(g["dimensions_m"], [width * 0.35, 0.10 * 0.05, 0.10 * 0.7])
            np.testing.assert_allclose(g["world_position_m"][:2], [width * 0.22, -0.10 * 0.75])      # right of the camera, toward FRONT
            np.testing.assert_allclose(g["v3_panel_position_m"], [width * 0.22, -0.075, 0.35])
            assert g["v3_bottom_above_support_m"] == pytest.approx(0.15 * 0.10) and g["fixed_in_world_during_episode"]
        floating, post, table = (geometries[p] for p in vs.PLACEMENTS)
        assert floating["world_position_m"][2] == pytest.approx(0.35) and floating["added_geometry"] == [] and len(floating["parts"]) == 1
        # The supported version keeps the v3 panel exactly and adds only a post below it.
        assert post["parts"][0] == floating["parts"][0] and post["panel_shift_from_v3_m"] == [0.0, 0.0, 0.0] and post["added_geometry"] == ["post"]
        np.testing.assert_allclose(post["parts"][1]["dimensions"], [0.005, 0.005, 0.015])
        lo, hi = vs.part_bounds(post["parts"][1])
        assert lo[2] == pytest.approx(0.30) and hi[2] == pytest.approx(vs.part_bounds(post["parts"][0])[0][2])
        # The lowered version moves the panel down by 0.15 x height and adds nothing.
        assert table["panel_shift_from_v3_m"][2] == pytest.approx(-0.015) and table["added_geometry"] == []
        assert vs.part_bounds(table["parts"][0])[0][2] == pytest.approx(0.30)
    assert cfg["occluder"]["vertical_placement"] == "on_table"
    with pytest.raises(ValueError, match="Unknown occluder placement"):
        vs.occluder_geometry(BOUNDS, 0.0, 0.30, rules, placement="hanging")


def test_occluder_support_reports_the_original_incompatibility(cfg, scene) -> None:
    rules = cfg["occluder"]
    points = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.04, 0.04) for z in (0.30, 0.40)])
    floating = vs.occluder_support_report(vs.occluder_geometry(BOUNDS, 0.0, 0.30, rules, placement="v3_floating"), scene, points)
    assert not floating["supported"] and set(floating["failed_checks"]) == {"bottom_on_table", "panel_rests_on_support"}
    assert floating["bottom_above_table_m"] == pytest.approx(0.015)
    for placement in ("v3_pose_with_post", "on_table"):
        report = vs.occluder_support_report(vs.occluder_geometry(BOUNDS, 0.0, 0.30, rules, placement=placement), scene, points)
        assert report["supported"] and report["edge_margin_m"] > 0.05 and 0.03 < report["gap_to_object_m"] < 0.05
    # On the 0.13 m reference pedestal the blocker would stand beyond the edge.
    pedestal = tt.load_phase3_config().scene_config("T0")
    off = vs.occluder_support_report(vs.occluder_geometry(BOUNDS, 0.0, 0.30, rules, placement="on_table"), pedestal, points)
    assert "footprint_on_table" in off["failed_checks"]
    # A blocker that cuts into the object is reported.
    inside = np.array([[0.02, -0.075, 0.35]])
    cut = vs.occluder_support_report(vs.occluder_geometry(BOUNDS, 0.0, 0.30, rules, placement="on_table"), scene, np.vstack((points, inside)))
    assert "clear_of_object" in cut["failed_checks"] and cut["gap_to_object_m"] < 0


def test_occluder_planner_boxes_match_the_parts(cfg) -> None:
    geometry = vs.occluder_geometry(BOUNDS, 40.0, 0.30, cfg["occluder"], placement="v3_pose_with_post")
    boxes = vs.occluder_obstacles(geometry)
    assert [b.name for b in boxes] == ["occluder", "occluder_post"]
    for box, part in zip(boxes, geometry["parts"]):
        np.testing.assert_allclose(box.center, part["center"])
        np.testing.assert_allclose(box.half_extents, np.asarray(part["dimensions"]) / 2)
    assert [b.name for b in vs.occluder_obstacles(vs.occluder_geometry(BOUNDS, 40.0, 0.30, cfg["occluder"], placement="on_table"))] == ["occluder"]


def test_infeasible_view_is_recorded_and_never_executed_or_substituted(components, scene) -> None:
    env = FakeEnv(scene)
    robot = vs.ShiftRobotViewEnvironment(env, scene, table_obstacles=vs.legged_table_obstacles(components))
    assert len(robot.q_views) == 6 and robot.infeasible_requests == 0
    # A wall across the FRONT side makes CLOSER (and possibly more) unreachable without touching the other records.
    from simulation.robot_arm.motion_planner import BoxObstacle

    closer = robot.targets["CLOSER"].camera_position
    report = robot.set_extra_obstacles([BoxObstacle("occluder", tuple(closer), (0.05, 0.05, 0.05))])
    assert "CLOSER" not in robot.q_views and report["CLOSER"]["feasible"] is False
    assert robot.view_records["CLOSER"]["failure_type"] == "collision_failure" and "occluder" in robot.view_records["CLOSER"]["failure_reason"]
    moves_before = len(robot.moves)
    with pytest.raises(MotionError) as error:
        robot.move_to("CLOSER")
    assert error.value.kind == "infeasible_viewpoint" and robot.infeasible_requests == 1 and len(robot.moves) == moves_before
    for view, record in robot.view_records.items():       # a reachable view always keeps the unchanged margins
        assert not record["feasible"] or (record["min_world_clearance_m"] >= 0.02 and record["min_self_clearance_m"] >= 0.005)
    robot.set_extra_obstacles([])
    assert len(robot.q_views) == 6


# --------------------------------------------------------------------------- measurements

def test_occlusion_fraction_uses_normal_and_occluded_object_pixels() -> None:
    background = np.full((60, 60, 3), 200, dtype=np.uint8)
    normal = background.copy()
    normal[20:40, 20:40] = (150, 40, 30)                         # 400 object pixels
    occluded = normal.copy()
    occluded[20:40, 30:40] = (90, 95, 100)                       # the blocker covers the right half
    occluded_empty = background.copy()
    occluded_empty[20:40, 30:40] = (90, 95, 100)
    mask = np.zeros((60, 60), dtype=bool)
    mask[20:40, 30:40] = True
    result = vs.occlusion_visibility(normal, background, occluded, occluded_empty, blocker_mask=mask, blocker_nearer=True)
    assert result["visible_pixels_normal"] == 400 and result["visible_pixels_occluded"] == 200
    assert result["occlusion_fraction"] == pytest.approx(0.5) == 1 - result["visible_pixels_occluded"] / result["visible_pixels_normal"]
    assert result["image_only_excess"] == 0.0
    # A shadow that removes the object's contrast outside the blocker silhouette is not counted as occlusion.
    shadowed = occluded.copy()
    shadowed[20:25, 20:30] = (200, 200, 200)
    shadow_empty = occluded_empty.copy()
    with_shadow = vs.occlusion_visibility(normal, background, shadowed, shadow_empty, blocker_mask=mask, blocker_nearer=True)
    assert with_shadow["occlusion_fraction"] == pytest.approx(0.5) and with_shadow["image_only_excess"] == pytest.approx(50 / 400)
    assert with_shadow["occlusion_fraction_image_only"] == pytest.approx(0.625)
    # A blocker behind the object hides nothing, whatever its color.
    behind = vs.occlusion_visibility(normal, background, normal, occluded_empty, blocker_mask=mask, blocker_nearer=False)
    assert behind["occlusion_fraction"] == 0.0
    similar = normal.copy()
    behind_same_color = background.copy()
    behind_same_color[20:40, 30:40] = (150, 40, 30)
    assert vs.occlusion_visibility(normal, background, similar, behind_same_color, blocker_mask=mask, blocker_nearer=False)["occlusion_fraction"] == 0.0
    # No object pixels: nothing is invented.
    empty = vs.occlusion_visibility(background, background, background, background, blocker_mask=mask, blocker_nearer=True)
    assert empty["occlusion_fraction"] is None and empty["object_in_image"] is False


def test_blocker_silhouette_mask_projects_the_box() -> None:
    part = {"name": "panel", "center": [0.0, 0.0, 0.35], "dimensions": [0.04, 0.005, 0.07]}
    eye = np.array([0.0, -0.35, 0.35])
    mask = vs.box_silhouette_mask([part], eye, look_at_rotation_usd(eye, np.array([0.0, 0.0, 0.35])), focal_length_mm=20.0,
                                  horizontal_aperture_mm=20.955, width=128, height=128)
    rows, cols = np.where(mask)
    scale = 128 * 20.0 / 20.955 / 0.3475                      # pixels per metre at the panel's front face
    assert abs((cols.max() - cols.min() + 1) - 0.04 * scale) <= 2 and abs((rows.max() - rows.min() + 1) - 0.07 * scale) <= 2
    assert abs(cols.mean() - 63.5) < 1 and abs(rows.mean() - 63.5) < 1
    behind = np.array([0.0, 0.35, 0.35])
    away = vs.box_silhouette_mask([part], behind, look_at_rotation_usd(behind, np.array([0.0, 1.0, 0.35])), focal_length_mm=20.0,
                                  horizontal_aperture_mm=20.955, width=128, height=128)
    assert not away.any()


def test_low_light_image_checks() -> None:
    rng = np.random.default_rng(0)
    normal = rng.integers(120, 240, (32, 32, 3), dtype=np.uint8)
    low = (normal * 0.35).astype(np.uint8)
    comparison = vs.low_light_comparison(normal, low, scale=0.1)
    assert comparison["darker"] and not comparison["compensated"] and comparison["mean_ratio"] == pytest.approx(0.35, abs=0.01)
    assert vs.low_light_comparison(normal, normal, scale=0.1)["compensated"]           # exposure that cancels the shift
    limits = dict(max_saturated_fraction=0.5, max_dark_fraction=0.98)
    assert vs.judge_image(vs.image_statistics(low), **limits) == []                    # dark is expected, not a fault
    assert vs.judge_image(vs.image_statistics(np.zeros((8, 8, 3), np.uint8)), **limits) != []
    assert "saturated" in vs.judge_image(vs.image_statistics(np.full((8, 8, 3), 255, np.uint8)), **limits)[1]
    assert vs.judge_image(vs.image_statistics(np.zeros((8, 8), np.uint8)), **limits) == ["not a uint8 RGB array"]


# --------------------------------------------------------------------------- provenance and schedule

def test_nominal_front_occlusion_and_resume_rule(script, cfg, tmp_path) -> None:
    rules = cfg["occluder"]
    v3 = script.nominal_front_occlusion([0.10, 0.08, 0.10], 0.0, 4.7, rules, "v3_floating")
    robot = script.nominal_front_occlusion([0.10, 0.08, 0.10], 0.0, 3.0, rules, "v3_floating")
    assert 0.2 < v3 < robot < 0.5                              # a nearer camera magnifies the blocker
    assert script.episode_directory(tmp_path, "low_light", "obj", 2, "bc_full") == tmp_path / "low_light" / "episodes" / "obj" / "start_02" / "bc_full"

    class Base:
        @staticmethod
        def git_state():
            return {"commit": "x"}

        @staticmethod
        def provenance_differences(old, new):
            return ["details"]

    a, b = {"fingerprint": "a", "details": {}}, {"fingerprint": "b", "details": {}}
    out = tmp_path / "run"
    script.check_resume(Base, out, a)
    script.check_resume(Base, out, a)
    with pytest.raises(SystemExit, match="different experiment definition"):
        script.check_resume(Base, out, b)
    episode = script.episode_directory(out, "normal", "obj", 0, "random")
    tt.write_json(episode / "episode.json", {"provenance_fingerprint": "other"})
    with pytest.raises(SystemExit, match="different provenance fingerprint"):
        script.check_resume(Base, out, a)
    (out / "provenance.json").unlink()
    with pytest.raises(SystemExit, match="no provenance.json"):
        script.check_resume(Base, out, a)
