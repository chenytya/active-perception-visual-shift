"""CPU tests for the R2 Phase 3 tabletop feasibility study (configs/r2_phase3_tabletop.yaml).

They cover the tabletop configurations, object support, view and transition records, trajectory
logging and its integrity checks, failure reporting, visibility checks, classification, and the
provenance / resume rules. Nothing here starts Isaac Sim.
"""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from simulation.camera_views import VIEW_IDS
from simulation.robot_arm import tabletop as tt
from simulation.robot_arm.camera_pose import look_at_rotation_usd
from simulation.robot_arm.kinematics import PandaKinematics
from simulation.robot_arm.motion_planner import CollisionChecker, MotionPlanner, PlannerSettings
from simulation.robot_arm.panda_env import load_scene_config

ROOT = Path(__file__).resolve().parents[1]
INTRINSICS = dict(focal_length_mm=20.0, horizontal_aperture_mm=20.955, width=128, height=128)


def _script():
    spec = importlib.util.spec_from_file_location("r2_phase3_tabletop_feasibility", ROOT / "scripts" / "r2_phase3_tabletop_feasibility.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cfg():
    return tt.load_phase3_config()


def _stack(scene):
    """Kinematics, checker, planner, targets and documented configurations for the nominal mug of a scene."""
    kinematics = PandaKinematics(world_to_base=scene.world_to_base, mount=scene.mount, finger_opening_m=scene.finger_opening_m)
    center, radius = scene.view_geometry(None)
    checker = CollisionChecker(kinematics, scene.obstacles(None), world_margin_m=scene.planning["world_margin_m"],
                               self_margin_m=scene.planning["self_margin_m"])
    planner = MotionPlanner(checker, PlannerSettings(**{k: v for k, v in scene.planning.items()
                                                        if k in PlannerSettings.__dataclass_fields__}))
    documented = {v: np.asarray(scene.raw["views"]["start_configurations"][v], dtype=float) for v in VIEW_IDS}
    return kinematics, checker, planner, scene.view_targets(center, radius), documented, np.asarray(center)


@pytest.fixture(scope="module")
def t0(cfg):
    scene = cfg.scene_config("T0")
    kinematics, checker, planner, targets, documented, center = _stack(scene)
    views = tt.evaluate_views(kinematics, checker, targets, documented, center)
    return {"scene": scene, "kinematics": kinematics, "checker": checker, "planner": planner, "targets": targets,
            "documented": documented, "center": center, "views": views}


class FakeRobot:
    """Robot double for the executor: follows its position target with a first-order lag."""

    physics_dt = 1.0 / 120.0

    def __init__(self, q, gain=1.0, fail_at=None, contacts=(), with_velocity=True):
        self.q = np.array(q, dtype=float)
        self.target = self.q.copy()
        self.gain, self.fail_at, self.contacts = gain, fail_at, list(contacts)
        self.steps = 0
        self.previous = self.q.copy()
        if with_velocity:
            self.get_joint_velocities = lambda: (self.q - self.previous) / self.physics_dt

    def get_joint_positions(self):
        return self.q.copy()

    def set_joint_position_targets(self, q, qd=None):
        self.target = np.array(q, dtype=float)

    def step(self):
        self.steps += 1
        if self.fail_at is not None and self.steps == self.fail_at:
            raise RuntimeError("simulated drive fault")
        self.previous = self.q.copy()
        self.q = self.q + self.gain * (self.target - self.q)

    def sim_time(self):
        return 5.0 + self.steps * self.physics_dt

    def start_contact_monitor(self):
        pass

    def stop_contact_monitor(self):
        return self.contacts


def _execute(t0, source="FRONT", target="CLOSER", **robot_kwargs):
    q_a, q_b = (np.asarray(t0["views"][v]["q"]) for v in (source, target))
    planned = tt.plan_transition(t0["planner"], q_a, q_b)
    robot = FakeRobot(q_a, **robot_kwargs)
    result = tt.execute_transition(robot, t0["kinematics"], t0["checker"], planned["trajectory"],
                                   t0["targets"][target].camera_pose_optical)
    return planned, result, robot


# --------------------------------------------------------------------------- configuration and geometry

def test_t0_reproduces_the_phase2_scene_and_base_config_is_untouched(cfg) -> None:
    base = load_scene_config()
    scene = cfg.scene_config("T0")
    assert scene.table_half_extents_xy_m == base.table_half_extents_xy_m == (0.065, 0.065)
    assert scene.obstacles(None) == base.obstacles(None)
    # Only the validation camera resolution differs from the base scene (512 px, as in the Phase 2 runs).
    assert replace(scene, camera_resolution_hw=base.camera_resolution_hw) == base
    assert list(cfg.environments) == ["T0", "T1_A", "T1_B", "T2"]
    assert [cfg.environments[e].size_xy_m for e in cfg.environments] == [(0.13, 0.13), (0.20, 0.20), (0.26, 0.26), (0.40, 0.30)]


def test_every_environment_keeps_robot_camera_views_and_safety_parameters(cfg) -> None:
    base = cfg.base
    for env_id in cfg.environments:
        scene = cfg.scene_config(env_id)
        for field in ("base_position_m", "base_yaw_deg", "camera_tilt_deg", "camera_position_in_hand_m", "camera_focal_length_mm",
                      "view_radius_scale", "table_top_height_m", "planning", "ik", "validation", "mug_position_xy"):
            assert getattr(scene, field) == getattr(base, field), (env_id, field)
        assert scene.planning["world_margin_m"] == 0.02
        # Same object center and radius -> the same six camera targets on every tabletop.
        for view in VIEW_IDS:
            np.testing.assert_allclose(scene.view_targets()[view].camera_pose_optical, base.view_targets()[view].camera_pose_optical)


def test_config_rejects_a_t0_that_differs_from_phase2_and_non_center_placement(cfg, tmp_path) -> None:
    import yaml

    raw = json.loads(json.dumps(cfg.raw))
    raw["environments"]["T0"]["tabletop_size_xy_m"] = [0.14, 0.13]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="T0 must reproduce"):
        tt.load_phase3_config(path)
    raw = json.loads(json.dumps(cfg.raw))
    raw["environments"]["T2"]["object_placement"] = "corner"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="center"):
        tt.load_phase3_config(path)


def test_tabletop_obstacle_matches_config_and_simulator_bounds(cfg) -> None:
    for env_id, environment in cfg.environments.items():
        scene = cfg.scene_config(env_id)
        obstacles = scene.obstacles(None)
        lower, upper = tt.table_box_bounds(scene)
        np.testing.assert_allclose(upper - lower, [*environment.size_xy_m, 0.30])
        report = tt.geometry_consistency(scene, obstacles, (lower, upper))
        assert report["planner_matches_config"] and report["simulator_matches_config"] is True and report["consistent"]
        # Without a simulator read-back the geometry is not reported as consistent.
        unverified = tt.geometry_consistency(scene, obstacles, None)
        assert unverified["simulator_matches_config"] == tt.NOT_VERIFIED and not unverified["consistent"]
        # A simulator table of the wrong size (for example the Phase 2 pedestal under a T2 config) is detected.
        if env_id != "T0":
            wrong = tt.geometry_consistency(scene, obstacles, tt.table_box_bounds(cfg.scene_config("T0")))
            assert wrong["simulator_matches_config"] is False and not wrong["consistent"]
    stale = tt.geometry_consistency(cfg.scene_config("T2"), cfg.scene_config("T0").obstacles(None), None)
    assert not stale["planner_matches_config"]


# --------------------------------------------------------------------------- object support

def _box_points(center_xy, size, bottom):
    grid = np.array([[a, b, c] for a in np.linspace(-0.5, 0.5, 7) for b in np.linspace(-0.5, 0.5, 7) for c in np.linspace(0, 1, 4)])
    return np.array([center_xy[0], center_xy[1], bottom]) + grid * np.asarray(size)


def test_support_validation_accepts_centered_objects_and_reports_margins(cfg) -> None:
    scene = cfg.scene_config("T0")
    report = tt.support_report(_box_points((0, 0), (0.117, 0.08, 0.06), 0.30), scene,
                               other_obstacles=[o for o in scene.obstacles(None) if o.name not in ("table", "mug")])
    assert report["supported"] and not report["failed_checks"]
    assert report["support_margin_m"] == pytest.approx(0.065 - 0.0585)
    assert report["footprint_margin_m"] == pytest.approx(0.065 - 0.0585)
    # Rotating the object about the vertical axis could put a corner over the pedestal edge: reported, not assumed.
    assert report["support_margin_all_yaws_m"] < 0.0 < report["support_margin_m"]
    assert tt.support_report(_box_points((0, 0), (0.117, 0.08, 0.06), 0.30), cfg.scene_config("T2"))["support_margin_all_yaws_m"] > 0.0


def test_support_validation_reports_each_failure(cfg) -> None:
    scene = cfg.scene_config("T0")
    off_edge = tt.support_report(_box_points((0.03, 0), (0.117, 0.08, 0.06), 0.30), scene)
    assert not off_edge["supported"] and "support_region_on_table" in off_edge["failed_checks"]
    assert off_edge["support_margin_m"] == pytest.approx(0.065 - 0.0885)
    floating = tt.support_report(_box_points((0, 0), (0.05, 0.05, 0.05), 0.31), scene)
    assert floating["failed_checks"] == ["bottom_at_table_height"]
    sunk = tt.support_report(_box_points((0, 0), (0.05, 0.05, 0.05), 0.29), scene)
    assert {"bottom_at_table_height", "no_table_penetration"} <= set(sunk["failed_checks"])
    # A wide top on a narrow foot: the support region is on the table, the footprint overhangs (reported, not failed).
    foot = _box_points((0, 0), (0.04, 0.04, 0.02), 0.30)
    top = _box_points((0, 0), (0.16, 0.16, 0.02), 0.32)
    mushroom = tt.support_report(np.vstack((foot, top)), scene)
    assert mushroom["supported"] and mushroom["footprint_margin_m"] < 0.0 < mushroom["support_margin_m"]
    # A foot far from the bounding-box center: the center is not above the support region.
    leaning = tt.support_report(np.vstack((_box_points((-0.04, 0), (0.02, 0.02, 0.02), 0.30), _box_points((0.02, 0), (0.08, 0.02, 0.02), 0.32))), scene)
    assert "center_above_support_region" in leaning["failed_checks"]
    # Intersection with other scene geometry (the robot mount) is a failure.
    mount = next(o for o in scene.obstacles(None) if o.name == "robot_mount")
    on_mount = tt.support_report(_box_points(mount.center[:2], (0.05, 0.05, 0.4), 0.0), scene, other_obstacles=[mount])
    assert "no_other_scene_intersection" in on_mount["failed_checks"]


def test_convex_hull_and_point_in_polygon() -> None:
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.2, 0.9]])
    hull = tt.convex_hull_2d(square)
    assert len(hull) == 4
    assert tt.point_in_convex_polygon((0.5, 0.5), hull) and tt.point_in_convex_polygon((1.0, 0.3), hull)
    assert not tt.point_in_convex_polygon((1.2, 0.5), hull)
    assert not tt.point_in_convex_polygon((0.5, 0.0), tt.convex_hull_2d(np.array([[0, 0], [1, 0], [0.5, 0]])))   # degenerate


# --------------------------------------------------------------------------- views

def test_six_views_are_feasible_on_t0_with_the_documented_configurations(t0) -> None:
    for view in VIEW_IDS:
        record = t0["views"][view]
        assert record["feasible"] and record["ik_success"] and not record["failure_type"]
        assert record["ik_source"].startswith("local_refinement") and record["change_from_documented_rad"] < 1e-3
        assert record["within_joint_limits"] and record["joint_limit_margin_rad"] > 0.1
        assert record["min_world_clearance_m"] >= 0.02 and record["min_self_clearance_m"] >= 0.005
        assert record["position_residual_m"] < 1.5e-4 and record["optical_axis_error_deg"] < 0.1
        assert len(record["q"]) == 7 and np.asarray(record["target"]["hand_pose_world"]).shape == (4, 4)


def test_view_failures_are_recorded_with_a_type_instead_of_raising(cfg, t0) -> None:
    scene = cfg.scene_config("T0")
    # Unreachable: the same views around a point 2 m away.
    far = scene.view_targets(np.array([2.0, 2.0, 0.34]), scene.view_radius_m)
    records = tt.evaluate_views(t0["kinematics"], t0["checker"], far, t0["documented"], np.array([2.0, 2.0, 0.34]), global_random_seeds=4)
    assert all(not r["feasible"] and not r["ik_success"] for r in records.values())
    assert {r["failure_type"] for r in records.values()} <= {"ik_failure", "joint_limit_failure"}
    assert all(r["kinematic_solutions"] == 0 and r["failure_reason"] for r in records.values())
    # Reachable but blocked: a tabletop so wide that it reaches under the robot base.
    blocked_scene = replace(scene, table_half_extents_xy_m=(0.32, 0.32))
    kinematics, checker, _, targets, documented, center = _stack(blocked_scene)
    blocked = tt.evaluate_views(kinematics, checker, targets, documented, center, global_random_seeds=8)
    collisions = [r for r in blocked.values() if r["failure_type"] == "collision_failure"]
    assert collisions and all("table" in r["failure_reason"] and not r["feasible"] for r in collisions)
    for r in blocked.values():   # a feasible view always keeps the unchanged margins
        assert not r["feasible"] or (r["min_world_clearance_m"] >= 0.02 and r["min_self_clearance_m"] >= 0.005)


# --------------------------------------------------------------------------- transitions

def test_directed_transitions_are_planned_and_reported_independently(t0) -> None:
    assert len(tt.PAIRS) == 30 and ("FRONT", "LEFT") in tt.PAIRS and ("LEFT", "FRONT") in tt.PAIRS
    q = {v: np.asarray(t0["views"][v]["q"]) for v in VIEW_IDS}
    forward = tt.plan_transition(t0["planner"], q["FRONT"], q["BACK"])
    backward = tt.plan_transition(t0["planner"], q["BACK"], q["FRONT"])
    for planned, start, goal in ((forward, "FRONT", "BACK"), (backward, "BACK", "FRONT")):
        record = planned["record"]
        assert record["plan_success"] and not record["failure_type"] and record["plan_method"] in ("direct", "rrt_connect")
        assert record["planned_collision_free"] and record["planned_within_joint_limits"]
        assert record["planned_min_world_clearance_m"] >= 0.02 and record["planned_min_self_clearance_m"] >= 0.005
        assert record["collision_check_count"] >= record["dense_check_samples"] > 0
        assert record["planned_duration_s"] > 0 and record["joint_path_length_rad"] > 0 and record["camera_path_length_m"] > 0
        np.testing.assert_allclose(planned["trajectory"].positions[0], q[start])
        np.testing.assert_allclose(planned["trajectory"].positions[-1], q[goal])


def test_a_transition_that_cannot_be_planned_keeps_its_failure_record(t0) -> None:
    invalid = np.asarray(t0["views"]["FRONT"]["q"]).copy()
    invalid[3] = 0.5   # panda_joint4 cannot be positive
    assert not t0["checker"].is_valid(invalid)
    planned = tt.plan_transition(t0["planner"], t0["views"]["FRONT"]["q"], invalid)
    assert planned["trajectory"] is None and not planned["record"]["plan_success"]
    assert planned["record"]["failure_type"] == "planning_failure" and "invalid" in planned["record"]["failure_reason"]


# --------------------------------------------------------------------------- trajectory logging

def test_planned_trajectory_round_trips_through_csv(t0, tmp_path) -> None:
    planned = tt.plan_transition(t0["planner"], t0["views"]["FRONT"]["q"], t0["views"]["TOP"]["q"])
    trajectory = planned["trajectory"]
    tt.write_planned_trajectory(tmp_path / "planned_trajectory.csv", trajectory)
    data = tt.read_trajectory(tmp_path / "planned_trajectory.csv")
    np.testing.assert_array_equal(data["time_s"], trajectory.times)
    np.testing.assert_array_equal(np.column_stack([data[f"q{j}_rad"] for j in range(1, 8)]), trajectory.positions)
    np.testing.assert_array_equal(data["qd3_fd_rad_s"][0], 0.0)
    np.testing.assert_allclose(data["qd3_fd_rad_s"][5], (trajectory.positions[5, 2] - trajectory.positions[4, 2]) / (trajectory.times[5] - trajectory.times[4]))


def test_executed_trajectory_records_every_step_with_simulator_timestamps(t0, tmp_path) -> None:
    planned, result, robot = _execute(t0)
    rows, metrics = result["rows"], result["metrics"]
    assert not result["failures"] and len(rows) == robot.steps == metrics["executed_samples"]
    assert metrics["time_source"] == "simulator_clock" and metrics["end_effector_pose_source"] == "forward_kinematics_of_measured_joints"
    np.testing.assert_allclose([r["sim_time_s"] for r in rows], 5.0 + np.arange(1, len(rows) + 1) / 120.0)
    assert rows[0]["phase"] == "track" and metrics["executed_duration_s"] == pytest.approx(len(rows) / 120.0)
    assert metrics["max_tracking_error_rad"] == pytest.approx(0.0, abs=1e-12) and metrics["final_camera_position_error_m"] < 1e-3
    # Planned and executed clearances are separate numbers computed from separate samples.
    assert metrics["executed_min_world_clearance_m"] == pytest.approx(planned["record"]["planned_min_world_clearance_m"], abs=5e-3)
    assert metrics["executed_min_world_clearance_obstacle"] in {o.name for o in t0["checker"].obstacles}
    tt.write_executed_trajectory(tmp_path / "executed_trajectory.csv", rows)
    data = tt.read_trajectory(tmp_path / "executed_trajectory.csv")
    assert tuple(data) == tt.EXECUTED_COLUMNS and len(data["sample"]) == len(rows)
    np.testing.assert_array_equal(data["sim_time_s"], [r["sim_time_s"] for r in rows])
    np.testing.assert_array_equal(np.column_stack([data[f"q{j}_rad"] for j in range(1, 8)]), np.array([r["q"] for r in rows]))
    np.testing.assert_array_equal(data["min_world_clearance_m"], [r["min_world_clearance_m"] for r in rows])
    assert np.isfinite(data["qd1_rad_s"]).all() and np.isnan(data["fk_ee_deviation_m"]).all()   # no simulator pose in the double


def test_values_the_robot_cannot_measure_stay_empty_and_are_not_invented(t0, tmp_path) -> None:
    _, result, _ = _execute(t0, with_velocity=False)
    assert all(r["qd"] is None for r in result["rows"])
    tt.write_executed_trajectory(tmp_path / "executed_trajectory.csv", result["rows"])
    data = tt.read_trajectory(tmp_path / "executed_trajectory.csv")
    assert np.isnan(data["qd1_rad_s"]).all() and np.isfinite(data["q1_rad"]).all()


def _save_transition(directory, planned, result):
    tt.write_planned_trajectory(directory / "planned_trajectory.csv", planned["trajectory"])
    tt.write_executed_trajectory(directory / "executed_trajectory.csv", result["rows"])
    tt.write_json(directory / "motion_metrics.json", {
        "execution_started": True, "executed": result["metrics"],
        "logs": {"planned": {"file": "planned_trajectory.csv", "rows": len(planned["trajectory"].times),
                             "sha256": tt.file_sha256(directory / "planned_trajectory.csv")},
                 "executed": {"file": "executed_trajectory.csv", "rows": len(result["rows"]),
                              "sha256": tt.file_sha256(directory / "executed_trajectory.csv")}}})


def test_missing_or_altered_execution_logs_are_not_verified(t0, tmp_path) -> None:
    planned, result, _ = _execute(t0)
    _save_transition(tmp_path, planned, result)
    assert tt.transition_log_status(tmp_path) == {"complete": True, "problems": [], "executed_log_verified": True}
    text = (tmp_path / "executed_trajectory.csv").read_text(encoding="utf-8")
    (tmp_path / "executed_trajectory.csv").write_text("\n".join(text.splitlines()[:-20]) + "\n", encoding="utf-8")   # truncated
    status = tt.transition_log_status(tmp_path)
    assert not status["complete"] and not status["executed_log_verified"] and "checksum" in status["problems"][0]
    (tmp_path / "executed_trajectory.csv").unlink()
    status = tt.transition_log_status(tmp_path)
    assert not status["executed_log_verified"] and status["problems"] == ["executed_trajectory.csv missing"]
    # Execution claimed without any recorded trajectory.
    tt.write_json(tmp_path / "motion_metrics.json", {"execution_started": True, "logs": {}})
    assert not tt.transition_log_status(tmp_path)["executed_log_verified"]
    (tmp_path / "motion_metrics.json").unlink()
    assert tt.transition_log_status(tmp_path)["problems"] == ["motion_metrics.json missing"]


# --------------------------------------------------------------------------- execution failures

def test_execution_exception_is_an_execution_failure_and_keeps_the_recorded_samples(t0) -> None:
    _, result, _ = _execute(t0, fail_at=20)
    assert [f["type"] for f in result["failures"]] == ["execution_failure"]
    assert "simulated drive fault" in result["failures"][0]["message"]
    assert result["metrics"]["executed_samples"] == 19 and len(result["metrics"]["last_robot_state_rad"]) == 7


def test_physx_contact_and_unsettled_arm_fail_the_transition(t0) -> None:
    contact = {"time_s": 5.2, "robot_actor": "/World/Panda/panda_hand", "scene_collider": "/World/Table", "type": "x", "min_separation_m": -0.001}
    far = {**contact, "min_separation_m": 0.004}     # reported by PhysX but not touching
    _, result, _ = _execute(t0, contacts=[contact, far])
    assert [f["type"] for f in result["failures"]] == ["physx_contact"] and result["failures"][0]["obstacle"] == "/World/Table"
    assert result["metrics"]["physx_contacts"] == 1 and result["metrics"]["physx_contact_reports"] == 2
    assert sum(r["physx_contacts"] for r in result["rows"]) == 1
    _, stuck, _ = _execute(t0, gain=0.0)             # the arm never moves
    types = [f["type"] for f in stuck["failures"]]
    assert "execution_failure" in types and "pose_tolerance_failure" in types
    assert stuck["metrics"]["max_tracking_error_rad"] > 0.1


def test_executed_path_through_an_obstacle_is_a_collision_failure_even_if_the_plan_was_clear(t0) -> None:
    q_a, q_b = np.asarray(t0["views"]["FRONT"]["q"]), np.asarray(t0["views"]["CLOSER"]["q"])
    planned = tt.plan_transition(t0["planner"], q_a, q_b)
    # Judge the same measured path against a scene whose tabletop is much larger than the planned one.
    big = replace(t0["scene"], table_half_extents_xy_m=(0.45, 0.45), table_top_height_m=0.45)
    checker = CollisionChecker(t0["kinematics"], big.obstacles(None), world_margin_m=0.02, self_margin_m=0.005)
    result = tt.execute_transition(FakeRobot(q_a), t0["kinematics"], checker, planned["trajectory"], t0["targets"]["CLOSER"].camera_pose_optical)
    failure = next(f for f in result["failures"] if f["type"] == "collision_failure")
    assert failure["obstacle"] == "table" and result["metrics"]["executed_min_world_clearance_m"] < 0.0
    assert planned["record"]["planned_min_world_clearance_m"] >= 0.02


# --------------------------------------------------------------------------- visibility

def _cube(center, half, n=9):
    line = np.linspace(-half, half, n)
    return np.asarray(center) + np.array([[x, y, z] for x in line for y in line for z in line])


def test_geometric_visibility_separates_field_of_view_from_obstruction() -> None:
    center = np.array([0.0, 0.0, 0.35])
    points = _cube(center, 0.04)
    eye = np.array([0.0, -0.35, 0.35])
    rotation = look_at_rotation_usd(eye, center)
    table = (np.array([-0.2, -0.15, 0.0]), np.array([0.2, 0.15, 0.30]))
    clear = tt.geometric_visibility(points, eye, rotation, **INTRINSICS, center=center, table_bounds=table)
    assert clear["object_center_in_fov"] and clear["all_points_in_fov"] and clear["bounding_box_fully_in_fov"]
    assert clear["fraction_in_fov_points_behind_table"] == 0.0 and clear["fraction_in_fov_points_behind_robot_spheres"] == 0.0
    # A camera below the tabletop looks through the table: in the field of view, but obstructed.
    low_eye = np.array([0.0, -0.35, 0.20])
    low = tt.geometric_visibility(points, low_eye, look_at_rotation_usd(low_eye, center), **INTRINSICS, center=center, table_bounds=table)
    assert low["object_center_in_fov"] and low["fraction_in_fov_points_behind_table"] > 0.5
    # A sphere between camera and object obstructs; the sphere around the camera itself is ignored.
    spheres = np.array([[0.0, -0.18, 0.35], eye])
    blocked = tt.geometric_visibility(points, eye, rotation, **INTRINSICS, center=center, table_bounds=table,
                                      robot_sphere_centers=spheres, robot_sphere_radii=np.array([0.05, 0.03]))
    assert 0.3 < blocked["fraction_in_fov_points_behind_robot_spheres"] <= 1.0
    # Center in view is not the same as the whole object in view.
    near_eye = np.array([0.0, -0.07, 0.35])
    near = tt.geometric_visibility(points, near_eye, look_at_rotation_usd(near_eye, center), **INTRINSICS, center=center, table_bounds=table)
    assert near["object_center_in_fov"] and not near["all_points_in_fov"] and near["fraction_points_in_fov"] < 1.0
    away = tt.geometric_visibility(points, eye, look_at_rotation_usd(eye, np.array([0.0, -1.0, 0.35])), **INTRINSICS, center=center, table_bounds=table)
    assert not away["object_center_in_fov"] and away["fraction_points_in_fov"] == 0.0


def test_silhouette_and_image_based_visibility() -> None:
    quad = np.array([[-0.05, 0.0, 0.30], [0.05, 0.0, 0.30], [0.05, 0.0, 0.40], [-0.05, 0.0, 0.40]])
    triangles = tt.fan_triangles([4], [0, 1, 2, 3])
    assert triangles.tolist() == [[0, 1, 2], [0, 2, 3]]
    eye, center = np.array([0.0, -0.35, 0.35]), np.array([0.0, 0.0, 0.35])
    silhouette = tt.silhouette_masks(quad, triangles, eye, look_at_rotation_usd(eye, center), **INTRINSICS)
    mask = silhouette["mask"]
    expected = (0.10 / 0.35 * 128 * 20.0 / 20.955) ** 2          # projected side length squared, in pixels
    assert silhouette["silhouette_fraction_in_image"] == 1.0 and mask.sum() == pytest.approx(expected, rel=0.12)
    near = np.array([0.0, -0.08, 0.35])
    clipped = tt.silhouette_masks(quad, triangles, near, look_at_rotation_usd(near, center), **INTRINSICS)
    assert clipped["silhouette_fraction_in_image"] < 0.8 and clipped["mask"].all()

    background = np.full((128, 128, 3), 200, dtype=np.uint8)
    shown = background.copy()
    shown[mask] = (30, 60, 90)
    full = tt.image_visibility(shown, background, mask)
    assert full["image_visible_fraction"] == 1.0 and full["changed_fraction_outside_silhouette"] == 0.0
    half = background.copy()
    rows = np.where(mask.any(axis=1))[0]
    upper = mask & (np.arange(128)[:, None] < rows.mean())
    half[upper] = (30, 60, 90)                                   # the lower half is hidden behind something
    partial = tt.image_visibility(half, background, mask)
    assert partial["image_visible_fraction"] == pytest.approx(0.5, abs=0.06)
    # The one-pixel outline of the rasterized mask does not count against thin objects.
    thin = np.zeros((128, 128), dtype=bool)
    thin[20:100, 60:65] = True
    drawn = background.copy()
    drawn[20:100, 61:64] = 0
    assert tt.image_visibility(drawn, background, thin)["image_visible_fraction"] == 1.0

    # An asset part that does not render from this side (here: the lower half) is not an obstruction: with
    # the object-alone reference, only pixels that are visible alone but hidden in the full scene count.
    asset = tt.image_visibility(half, background, mask, object_alone=half, empty_scene=background)
    assert asset["image_visible_fraction"] == pytest.approx(0.5, abs=0.06) and asset["unobstructed_fraction"] == 1.0
    assert asset["object_alone_visible_fraction"] == pytest.approx(0.5, abs=0.06)
    occluded = tt.image_visibility(half, background, mask, object_alone=shown, empty_scene=background)
    assert occluded["unobstructed_fraction"] == pytest.approx(0.5, abs=0.06)
    judge = dict(min_silhouette_fraction_in_image=0.5, min_image_visible_fraction=0.9)
    assert tt.judge_visibility({"object_center_in_fov": True}, silhouette, asset, **judge)["status"] == "passed"
    assert tt.judge_visibility({"object_center_in_fov": True}, silhouette, occluded, **judge)["status"] == "failed"

    passed = tt.judge_visibility({"object_center_in_fov": True}, silhouette, full, min_silhouette_fraction_in_image=0.5, min_image_visible_fraction=0.9)
    assert passed == {"status": "passed", "geometric_fov_passed": True, "image_based_passed": True, "reasons": []}
    hidden = tt.judge_visibility({"object_center_in_fov": True}, silhouette, partial, min_silhouette_fraction_in_image=0.5, min_image_visible_fraction=0.9)
    assert hidden["status"] == "failed" and hidden["geometric_fov_passed"] and hidden["image_based_passed"] is False
    geometric_only = tt.judge_visibility({"object_center_in_fov": True}, None, None, min_silhouette_fraction_in_image=0.5, min_image_visible_fraction=0.9)
    assert geometric_only["status"] == tt.NOT_VERIFIED       # a geometric pass alone is not an image-based validation
    assert tt.judge_visibility(None, None, None, min_silhouette_fraction_in_image=0.5, min_image_visible_fraction=0.9)["status"] == tt.NOT_VERIFIED


# --------------------------------------------------------------------------- classification and aggregation

def _transitions(**overrides):
    rows = []
    for source, target in tt.PAIRS:
        rows.append({"source": source, "target": target, "stage_reached": "executed", "plan_valid": True, "execution_started": True,
                     "success": True, "executed_log_verified": True, "plan_method": "direct", "physx_contacts": 0,
                     "planned_min_world_clearance_m": 0.03, "planned_min_self_clearance_m": 0.05, "executed_min_world_clearance_m": 0.029,
                     "executed_min_self_clearance_m": 0.05, "joint_path_length_rad": 2.0, "planned_duration_s": 2.0, "executed_duration_s": 2.3,
                     "executed_joint_path_length_rad": 2.0, "max_tracking_error_rad": 0.004, **overrides})
    return rows


SUPPORTED = {"supported": True, "failed_checks": []}
VIEWS_OK = {v: {"feasible": True, "ik_success": True} for v in VIEW_IDS}
VISIBLE = {v: {"status": "passed"} for v in VIEW_IDS}


def test_classification_covers_every_category() -> None:
    classify = tt.classify_configuration
    assert classify(SUPPORTED, VIEWS_OK, _transitions(), VISIBLE) == {"category": "fully_feasible", "reasons": []}
    assert classify({"supported": False, "failed_checks": ["support_region_on_table"]}, None, [], None)["category"] == "object_support_failure"
    views = {**VIEWS_OK, "CLOSER": {"feasible": False, "ik_success": False}}
    assert classify(SUPPORTED, views, _transitions(), VISIBLE)["category"] == "partially_feasible"
    unplanned = _transitions()
    unplanned[3].update(stage_reached="planning", plan_valid=False, execution_started=False, success=False)
    assert classify(SUPPORTED, VIEWS_OK, unplanned, VISIBLE)["category"] == "partially_feasible"
    assert classify(SUPPORTED, VIEWS_OK, _transitions(), {**VISIBLE, "TOP": {"status": "failed"}})["category"] == "partially_feasible"
    failed = _transitions()
    failed[7].update(success=False)
    result = classify(SUPPORTED, VIEWS_OK, failed, VISIBLE)
    assert result["category"] == "execution_failure" and "->" in result["reasons"][0]
    # Planning-only results are never fully feasible.
    planned_only = _transitions(stage_reached="planned", execution_started=False, success=False, executed_log_verified=False)
    assert classify(SUPPORTED, VIEWS_OK, planned_only, VISIBLE)["category"] == tt.NOT_VERIFIED
    assert classify(SUPPORTED, VIEWS_OK, _transitions(), {})["category"] == tt.NOT_VERIFIED            # visibility not checked
    assert classify(SUPPORTED, VIEWS_OK, _transitions()[:10], VISIBLE)["category"] == tt.NOT_VERIFIED   # 20 transitions missing
    unlogged = _transitions()
    unlogged[0]["executed_log_verified"] = False
    assert classify(SUPPORTED, VIEWS_OK, unlogged, VISIBLE)["category"] == tt.NOT_VERIFIED              # measured trajectory missing


def test_environment_summary_counts_failures_and_never_drops_a_configuration() -> None:
    def pair(support, views, transitions, visibility, failures=()):
        return {"support": support, "views": views, "transitions": transitions, "visibility": visibility, "captures": [],
                "failures": list(failures), "classification": tt.classify_configuration(support, views, transitions, visibility)}

    failed = _transitions()
    failed[0].update(success=False, physx_contacts=3)
    unplanned = _transitions()
    unplanned[1].update(stage_reached="planning", plan_valid=False, execution_started=False, success=False)
    pairs = [
        pair(SUPPORTED, VIEWS_OK, _transitions(), VISIBLE),
        pair(SUPPORTED, VIEWS_OK, failed, VISIBLE, [{"failure_type": "physx_contact"}]),
        pair(SUPPORTED, VIEWS_OK, unplanned, VISIBLE, [{"failure_type": "planning_failure"}]),
        pair({"supported": False, "failed_checks": ["support_region_on_table"]}, None, [], None, [{"failure_type": "object_support_failure"}]),
    ]
    summary = tt.summarize_environment(pairs)
    assert summary["objects"] == 4 and sum(summary["categories"].values()) == 4
    assert summary["categories"] == {"fully_feasible": 1, "partially_feasible": 1, "execution_failure": 1, "not_verified": 0,
                                     "object_support_failure": 1}
    assert summary["object_support"] == {"count": 3, "of": 4, "rate": 0.75}
    assert summary["transition_planning"]["count"] == 89 and summary["transition_planning"]["of"] == 90
    assert summary["transition_execution_of_attempted"] == {"count": 88, "of": 89, "rate": pytest.approx(88 / 89)}
    assert summary["transition_execution_of_all"]["of"] == 90 and summary["physx_contacts"] == 3
    assert summary["failures_by_type"] == {"physx_contact": 1, "planning_failure": 1, "object_support_failure": 1}
    matrix = tt.transition_matrix(failed + unplanned, lambda g: float(np.mean([t["success"] for t in g])))
    assert np.isnan(np.diag(matrix)).all() and np.nanmin(matrix) == 0.5 and np.sum(np.isfinite(matrix)) == 30


# --------------------------------------------------------------------------- provenance and resume

def test_provenance_fingerprint_tracks_configuration_assets_and_selection(cfg) -> None:
    script = _script()
    objects = script.load_objects(cfg)
    assert len(objects) == 12 and {o["split"] for o in objects} == {"dev_test"}
    assert [o["class_name"] for o in objects] == [c for c in script.CLASS_NAMES for _ in range(2)]
    base = script.build_provenance(cfg, objects, "isaac_sim", None)
    assert base["fingerprint"] == script.build_provenance(cfg, objects, "isaac_sim", None)["fingerprint"]
    assert set(script.CODE_FILES) == set(base["details"]["files_sha256"]) and all((ROOT / f).exists() for f in script.CODE_FILES)
    changed = [dict(o) for o in objects]
    changed[0]["usd_sha256"] = "0" * 64
    for other in (script.build_provenance(cfg, changed, "isaac_sim", None), script.build_provenance(cfg, objects, "cpu_only", None),
                  script.build_provenance(cfg, objects, "isaac_sim", {"FRONT:LEFT"}), script.build_provenance(cfg, objects[:6], "isaac_sim", None)):
        assert other["fingerprint"] != base["fingerprint"] and script.provenance_differences(base, other)


def test_resume_is_refused_for_a_different_or_unknown_experiment_definition(cfg, tmp_path) -> None:
    script = _script()
    objects = script.load_objects(cfg)
    provenance = script.build_provenance(cfg, objects, "isaac_sim", None)
    out = tmp_path / "run"
    script.check_resume(out, provenance)                         # new folder: records the fingerprint
    assert json.loads((out / "provenance.json").read_text(encoding="utf-8"))["fingerprint"] == provenance["fingerprint"]
    pair = out / "T0" / "obj"
    tt.write_json(pair / "object.json", {})
    tt.write_json(pair / "pair_summary.json", {"provenance_fingerprint": provenance["fingerprint"]})
    script.check_resume(out, provenance)                         # same definition: allowed
    other = script.build_provenance(cfg, objects, "isaac_sim", {"FRONT:LEFT"})
    with pytest.raises(SystemExit, match="different experiment definition"):
        script.check_resume(out, other)
    tt.write_json(pair / "pair_summary.json", {"provenance_fingerprint": "something else"})
    with pytest.raises(SystemExit, match="different provenance fingerprint"):
        script.check_resume(out, provenance)
    (out / "provenance.json").unlink()
    with pytest.raises(SystemExit, match="no provenance.json"):
        script.check_resume(out, provenance)


def test_interrupted_pairs_are_set_aside_and_completed_pairs_are_never_overwritten(tmp_path) -> None:
    script = _script()
    out = tmp_path / "run"
    pair = out / "T2" / "obj"
    tt.write_json(pair / "object.json", {"partial": True})
    moved = script.set_aside_incomplete(out, pair, "20261123_120000")
    assert not pair.exists() and json.loads((moved / "object.json").read_text(encoding="utf-8")) == {"partial": True}
    assert script.set_aside_incomplete(out, pair, "20261123_120001") is None
    source = (ROOT / "scripts" / "r2_phase3_tabletop_feasibility.py").read_text(encoding="utf-8")
    assert source.index('(pair_dir / "pair_summary.json").exists()') < source.index("set_aside_incomplete(out, pair_dir, stamp)")


def test_failure_records_use_the_documented_categories() -> None:
    script = _script()
    item = {"instance_id": "obj", "class_name": "mug"}
    record = script.failure_record("T2", item, "FRONT", "CLOSER", "execution", "physx_contact", "touched the table",
                                   last_state=[0.0] * 7, obstacle="/World/Table", min_clearance=-0.001, execution_started=True)
    assert {"env_id", "instance_id", "source", "target", "failure_stage", "failure_type", "error_message",
            "last_valid_robot_state_rad", "collision_obstacle", "min_clearance_m", "execution_started"} <= set(record)
    with pytest.raises(AssertionError):
        script.failure_record("T2", item, None, None, "view", "unknown_failure", "x")
    assert set(tt.FAILURE_TYPES) == {"object_support_failure", "ik_failure", "joint_limit_failure", "collision_failure", "planning_failure",
                                     "execution_failure", "physx_contact", "pose_tolerance_failure", "visibility_failure"}
