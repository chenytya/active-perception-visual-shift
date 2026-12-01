"""R2 eye-in-hand Franka Panda: transforms, IK, planning and camera checks.

Every test here runs on the CPU with NumPy only, except
``test_isaac_sim_demo_end_to_end``, which runs only when ``R2_ISAAC_PYTHON`` points at
an Isaac Sim 6.1 ``python.bat``/``python.sh`` (it is skipped in CI).
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- helpers

def _dh_flange(q):
    """Independent Craig (modified) DH model of the Panda up to the flange."""
    a = [0, 0, 0, 0.0825, -0.0825, 0, 0.088, 0]
    d = [0.333, 0, 0.316, 0, 0.384, 0, 0, 0.107]
    alpha = [0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2, 0]
    transform = np.eye(4)
    for i in range(8):
        theta = q[i] if i < 7 else 0.0
        ca, sa, ct, st = math.cos(alpha[i]), math.sin(alpha[i]), math.cos(theta), math.sin(theta)
        transform = transform @ np.array([[ct, -st, 0, a[i]], [st * ca, ct * ca, -sa, -sa * d[i]],
                                          [st * sa, ct * sa, ca, ca * d[i]], [0, 0, 0, 1.0]])
    return transform


@pytest.fixture(scope="module")
def scene():
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.motion_planner import CollisionChecker
    from simulation.robot_arm.panda_env import load_scene_config

    config = load_scene_config()
    kinematics = PandaKinematics(world_to_base=config.world_to_base, mount=config.mount)
    checker = CollisionChecker(kinematics, config.obstacles(), world_margin_m=config.planning["world_margin_m"],
                               self_margin_m=config.planning["self_margin_m"])
    targets = config.view_targets()
    q_views = {v: np.asarray(q) for v, q in config.raw["views"]["start_configurations"].items()}
    return config, kinematics, checker, targets, q_views


# --------------------------------------------------------------------------- coordinate transformations

def test_quaternion_and_rotation_helpers_round_trip() -> None:
    from simulation.robot_arm.camera_pose import (matrix_from_quat_wxyz, quat_wxyz_from_matrix, rotation_distance_deg,
                                                  rotation_log, rpy_matrix)

    rng = np.random.default_rng(3)
    for _ in range(50):
        rotation = rpy_matrix(*rng.uniform(-math.pi, math.pi, 3))
        quaternion = quat_wxyz_from_matrix(rotation)
        assert quaternion[0] >= 0 and np.isclose(np.linalg.norm(quaternion), 1.0)
        assert np.allclose(matrix_from_quat_wxyz(quaternion), rotation, atol=1e-12)
        angle = np.linalg.norm(rotation_log(rotation))
        assert np.isclose(math.degrees(angle), rotation_distance_deg(np.eye(3), rotation), atol=1e-9)
    flip = rpy_matrix(math.pi, 0, 0)  # 180 deg edge case
    assert np.isclose(np.linalg.norm(rotation_log(flip)), math.pi)


def test_look_at_matches_isaac_camera_convention() -> None:
    from simulation.robot_arm.camera_pose import look_at_rotation_usd

    eye, target = np.array([0.3, -0.4, 0.2]), np.array([0.0, 0.0, 0.1])
    rotation = look_at_rotation_usd(eye, target)
    forward = (target - eye) / np.linalg.norm(target - eye)
    assert np.allclose(-rotation[:, 2], forward)          # USD camera looks along -Z
    assert abs(rotation[2, 0]) < 1e-12                    # image right stays horizontal
    assert rotation[2, 1] > 0                             # image up points to world +Z
    assert np.isclose(np.linalg.det(rotation), 1.0)
    # Straight down: Isaac falls back to +Y up, which is the identity orientation.
    assert np.allclose(look_at_rotation_usd([0, 0, 1], [0, 0, 0]), np.eye(3))


def test_view_positions_reuse_existing_definitions_and_yaw() -> None:
    from simulation.camera_views import VIEW_IDS, CameraViewPlanner
    from simulation.robot_arm.camera_pose import view_camera_position

    center, radius = (0.1, -0.2, 0.3), 0.35
    for view in VIEW_IDS:
        assert np.allclose(view_camera_position(view, center, radius), CameraViewPlanner.view_position(view, center, radius))
        rotated = view_camera_position(view, center, radius, start_yaw_degrees=37.0)
        assert np.isclose(np.linalg.norm(rotated - center), np.linalg.norm(np.subtract(CameraViewPlanner.view_position(view, center, radius), center)))
        assert np.isclose(rotated[2], CameraViewPlanner.view_position(view, center, radius)[2])
    # Same rotation sense as IsaacYcbEnvironment.camera_position: FRONT (0,-r) -> (r sin, -r cos).
    front = view_camera_position("FRONT", (0, 0, 0), 1.0, start_yaw_degrees=90.0)
    assert np.allclose(front, (1.0, 0.0, 0.0), atol=1e-12)


def test_view_targets_look_at_center_and_compose_with_mount() -> None:
    from simulation.robot_arm.camera_pose import USD_TO_OPTICAL, CameraMount, build_view_targets, invert_transform, make_transform, rot_z

    center = np.array([0.0, 0.0, 0.34])
    base = make_transform(rot_z(0.7), (-0.3, -0.3, 0.24))
    for mount in (CameraMount(), CameraMount.tilted(90.0, (0.07, -0.035, 0.03))):
        targets = build_view_targets(center, 0.35, mount=mount, world_to_base=base)
        for view, target in targets.items():
            optical = target.camera_pose_optical
            to_center = (center - optical[:3, 3]) / np.linalg.norm(center - optical[:3, 3])
            assert np.allclose(optical[:3, 2], to_center, atol=1e-12), view
            assert np.allclose(optical[:3, :3], target.camera_rotation_usd @ USD_TO_OPTICAL)
            assert np.allclose(target.hand_pose_world @ mount.hand_to_optical, optical)
            assert np.allclose(base @ target.hand_pose_base, target.hand_pose_world)
            assert np.allclose(invert_transform(invert_transform(optical)), optical)
        expected = {"FRONT": 0.35, "LEFT": 0.35, "RIGHT": 0.35, "TOP": 0.35, "BACK": 0.35, "CLOSER": 0.175}
        for view, distance in expected.items():
            assert np.isclose(np.linalg.norm(targets[view].camera_position - center), distance)


def test_camera_mounts_match_urdf_and_tilt_definition() -> None:
    from simulation.robot_arm.camera_pose import CameraMount, realsense_mount_hand_to_optical, tilted_mount_hand_to_optical

    realsense = realsense_mount_hand_to_optical()
    assert np.allclose(realsense[:3, 3], (0.0473116, -0.035, 0.0360562), atol=1e-7)
    assert np.allclose(realsense[:3, 2], (0, 0, 1), atol=1e-12)     # optical axis = hand approach
    assert np.allclose(tilted_mount_hand_to_optical(0.0)[:3, :3], realsense[:3, :3], atol=1e-12)
    side = tilted_mount_hand_to_optical(90.0, (0.07, -0.035, 0.03))
    assert np.allclose(side[:3, 2], (1, 0, 0), atol=1e-12)           # optical axis = hand +X
    assert np.allclose(side[:3, 1], (0, 0, 1), atol=1e-12)           # image down = hand approach
    usd = CameraMount(side).hand_to_usd
    assert np.allclose(-usd[:3, 2], side[:3, 2])                     # USD camera looks along -Z


# --------------------------------------------------------------------------- kinematics / IK

def test_forward_kinematics_matches_independent_dh_model() -> None:
    from simulation.robot_arm.kinematics import PandaKinematics

    kinematics = PandaKinematics()
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = rng.uniform(kinematics.lower, kinematics.upper)
        assert np.allclose(kinematics.frame_pose(q, "panda_link8"), _dh_flange(q), atol=1e-12)
    hand = kinematics.hand_pose(np.zeros(7))
    assert np.allclose(hand[:3, 3], (0.088, 0.0, 0.333 + 0.316 + 0.384 - 0.107), atol=1e-12)


def test_jacobian_matches_finite_differences() -> None:
    from simulation.robot_arm.camera_pose import rotation_log
    from simulation.robot_arm.kinematics import PandaKinematics

    kinematics = PandaKinematics()
    q = np.array([0.3, -0.5, 0.4, -2.0, 0.6, 1.7, 0.2])
    jac = kinematics.jacobian(q, "camera")
    base, eps = kinematics.camera_pose(q), 1e-7
    numeric = np.zeros((6, 7))
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = eps
        moved = kinematics.camera_pose(q + dq)
        numeric[:3, i] = (moved[:3, 3] - base[:3, 3]) / eps
        numeric[3:, i] = rotation_log(moved[:3, :3] @ base[:3, :3].T) / eps
    assert np.allclose(jac, numeric, atol=1e-5)


def test_ik_recovers_reachable_poses_within_joint_limits() -> None:
    from simulation.robot_arm.kinematics import IKSettings, PandaKinematics

    kinematics = PandaKinematics()
    rng = np.random.default_rng(7)
    settings = IKSettings(max_iterations=300)
    for _ in range(10):
        q_true = rng.uniform(kinematics.lower + 0.2, kinematics.upper - 0.2)
        target = kinematics.camera_pose(q_true)
        result = kinematics.solve_ik(target, seeds=[q_true + rng.normal(0, 0.3, 7)], random_seeds=16, settings=settings)
        assert result.success, result.message
        assert result.position_error_m < 2e-4 and result.orientation_error_deg < 0.1
        assert kinematics.within_limits(result.q)
        check = kinematics.validate_pose(result.q, target)
        assert check["valid"]


def test_ik_reports_unreachable_targets_and_limit_violations() -> None:
    from simulation.robot_arm.camera_pose import make_transform
    from simulation.robot_arm.kinematics import IKSettings, PandaKinematics

    kinematics = PandaKinematics()
    far = make_transform(np.eye(3), (2.0, 0.0, 0.5))
    result = kinematics.solve_ik(far, random_seeds=4, settings=IKSettings(max_iterations=60))
    assert not result.success and result.position_error_m > 0.5
    q = np.array([0.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0])  # joint 4 above its upper limit (-0.0698)
    assert not kinematics.within_limits(q)
    assert kinematics.limit_violation(q)[3] > 0.16
    assert not kinematics.validate_pose(q, kinematics.camera_pose(q))["valid"]


def test_consistent_configuration_selection_prefers_one_branch() -> None:
    from simulation.robot_arm.kinematics import select_consistent_configurations

    near, far = np.zeros(7), np.full(7, 2.0)
    # Near branch: summed pairwise distance ~1.06; far branch: ~5.3 (C's far solution is 1 rad away).
    candidates = {"A": [far, near], "B": [near + 0.1, far], "C": [far + 1.0, near - 0.1]}
    picks = select_consistent_configurations(candidates)
    chosen = [candidates[v][picks[v]] for v in candidates]
    assert all(np.max(np.abs(q)) < 0.2 for q in chosen)


# --------------------------------------------------------------------------- collision checking / planning

def test_obstacle_signed_distances() -> None:
    from simulation.robot_arm.motion_planner import BoxObstacle, CylinderObstacle, FloorObstacle

    box = BoxObstacle("box", (0, 0, 0), (0.5, 0.5, 0.5))
    assert np.allclose(box.signed_distance(np.array([[1.0, 0, 0], [0, 0, 0], [1.0, 1.0, 0.5]])), [0.5, -0.5, math.sqrt(0.5)])
    rotated = BoxObstacle("rotated", (0, 0, 0), (1.0, 0.1, 0.1), yaw_rad=math.pi / 2)
    assert np.isclose(rotated.signed_distance(np.array([[0.0, 0.9, 0.0]]))[0], -0.1)
    cylinder = CylinderObstacle("cyl", (0, 0, 0), 0.1, 0.2)
    assert np.allclose(cylinder.signed_distance(np.array([[0.3, 0, 0.1], [0, 0, 0.5], [0, 0, 0.1]])), [0.2, 0.3, -0.1])
    assert np.isclose(FloorObstacle().signed_distance(np.array([[0, 0, 0.25]]))[0], 0.25)


def test_collision_checker_detects_world_and_respects_limits() -> None:
    from simulation.robot_arm.kinematics import PANDA_READY_CONFIGURATION, PandaKinematics
    from simulation.robot_arm.motion_planner import BoxObstacle, CollisionChecker, FloorObstacle

    kinematics = PandaKinematics()
    free = CollisionChecker(kinematics, [FloorObstacle()], world_margin_m=0.01)
    assert free.check(PANDA_READY_CONFIGURATION).valid
    hand = kinematics.hand_pose(PANDA_READY_CONFIGURATION)[:3, 3]
    blocked = CollisionChecker(kinematics, [FloorObstacle(), BoxObstacle("block", tuple(hand), (0.05, 0.05, 0.05))])
    report = blocked.check(PANDA_READY_CONFIGURATION)
    assert not report.valid and report.world_collisions == ["block"]
    outside = PANDA_READY_CONFIGURATION.copy()
    outside[3] = 0.2
    assert not free.check(outside).valid and not free.check(outside).within_limits


def test_self_collision_pairs_follow_ignore_list() -> None:
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.motion_planner import CollisionChecker

    checker = CollisionChecker(PandaKinematics(), [])
    frames = checker.self_spheres.frames
    pairs = {frozenset((frames[i], frames[j])) for i, j in checker._pairs}
    assert frozenset(("panda_link5", "panda_hand")) not in pairs
    assert frozenset(("camera", "panda_hand")) not in pairs
    assert frozenset(("panda_link1", "panda_hand")) in pairs
    assert frozenset(("camera", "panda_link3")) in pairs


def test_planner_finds_collision_free_path_around_obstacle() -> None:
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.motion_planner import BoxObstacle, CollisionChecker, FloorObstacle, MotionPlanner, PlannerSettings

    kinematics = PandaKinematics()
    q_a = np.array([-1.2, 0.3, 0.0, -1.8, 0.0, 2.1, 0.8])
    q_b = np.array([1.2, 0.3, 0.0, -1.8, 0.0, 2.1, 0.8])
    mid = kinematics.hand_pose((q_a + q_b) / 2)[:3, 3]
    wall = BoxObstacle("wall", (mid[0], mid[1], mid[2] - 0.05), (0.08, 0.08, 0.12))
    checker = CollisionChecker(kinematics, [FloorObstacle(), wall], world_margin_m=0.01)
    planner = MotionPlanner(checker, PlannerSettings(rng_seed=1, rrt_max_iterations=4000))
    assert not checker.edge_valid(q_a, q_b, 0.02)
    plan = planner.plan(q_a, q_b)
    assert plan.success and plan.method == "rrt_connect"
    assert np.allclose(plan.path[0], q_a) and np.allclose(plan.path[-1], q_b)
    assert checker.path_report(plan.path, 0.02)["collision_free"]
    direct = MotionPlanner(CollisionChecker(kinematics, [FloorObstacle()])).plan(q_a, q_b)
    assert direct.success and direct.method == "direct" and len(direct.path) == 2


def test_planner_rejects_invalid_start_or_goal() -> None:
    from simulation.robot_arm.kinematics import PANDA_READY_CONFIGURATION, PandaKinematics
    from simulation.robot_arm.motion_planner import CollisionChecker, FloorObstacle, MotionPlanner

    planner = MotionPlanner(CollisionChecker(PandaKinematics(), [FloorObstacle()]))
    bad = PANDA_READY_CONFIGURATION.copy()
    bad[1] = 1.76
    bad[3] = -0.5  # folds the arm into the floor
    result = planner.plan(PANDA_READY_CONFIGURATION, bad)
    assert not result.success and "goal configuration invalid" in result.message


def test_time_parameterization_respects_limits() -> None:
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.motion_planner import CollisionChecker, MotionPlanner, PlannerSettings, trapezoid_fraction

    kinematics = PandaKinematics()
    settings = PlannerSettings(velocity_scale=0.5, acceleration_scale=0.3, sample_dt_s=1 / 240)
    planner = MotionPlanner(CollisionChecker(kinematics, []), settings)
    path = [np.zeros(7) - 0.5, np.array([0.5, 0.2, 0.0, -1.0, 0.3, 1.0, 0.0]), np.array([0.6, 0.2, 0.1, -1.2, 0.3, 1.0, 0.4])]
    path[0][3] = -2.0
    trajectory = planner.time_parameterize(path)
    velocity = np.diff(trajectory.positions, axis=0) / np.diff(trajectory.times)[:, None]
    acceleration = np.diff(velocity, axis=0) / np.diff(trajectory.times)[1:, None]
    assert np.all(np.abs(velocity) <= kinematics.velocity_limits * 0.5 * 1.02)
    assert np.all(np.abs(acceleration) <= kinematics.acceleration_limits * 0.3 * 1.1)
    assert np.allclose(trajectory.positions[0], path[0]) and np.allclose(trajectory.positions[-1], path[-1])
    s = [trapezoid_fraction(t, 1.0) for t in np.linspace(0, 1, 101)]
    assert s[0] == 0.0 and np.isclose(s[-1], 1.0) and np.all(np.diff(s) >= -1e-12)


def test_executor_and_cost_log_with_fake_robot(tmp_path) -> None:
    from simulation.camera_views import VIEW_IDS
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.motion_planner import (CollisionChecker, MotionCostLog, MotionPlanner, TrajectoryExecutor,
                                                     motion_metrics)

    class FakeRobot:
        physics_dt = 1.0 / 120.0

        def __init__(self, q):
            self.q, self.target = np.array(q, dtype=float), np.array(q, dtype=float)

        def get_joint_positions(self):
            return self.q.copy()

        def set_joint_position_targets(self, q, qd=None):
            self.target = np.asarray(q, dtype=float)

        def step(self):
            self.q += 0.5 * (self.target - self.q)  # first-order lag

    kinematics = PandaKinematics()
    planner = MotionPlanner(CollisionChecker(kinematics, []))
    q_a, q_b = np.array([0, -0.5, 0, -2.0, 0, 1.6, 0.8]), np.array([0.5, -0.3, 0.2, -1.8, 0.1, 1.7, 0.6])
    trajectory = planner.time_parameterize([q_a, q_b])
    result = TrajectoryExecutor(FakeRobot(q_a)).execute(trajectory)
    assert result.final_error_rad <= 5e-4 and result.max_tracking_error_rad < 0.05
    metrics = motion_metrics(kinematics, trajectory.positions, trajectory.times)
    assert np.isclose(metrics["joint_path_length_rad"], np.linalg.norm(q_b - q_a), rtol=1e-6)
    assert metrics["camera_path_length_m"] >= metrics["camera_straight_line_m"] - 1e-9
    assert np.isclose(metrics["duration_s"], trajectory.duration_s)

    log = MotionCostLog()
    log.add({"source": "FRONT", "target": "LEFT", "success": True, "joint_path_length_rad": 1.5})
    log.add({"source": "LEFT", "target": "FRONT", "success": False, "joint_path_length_rad": 9.0})
    matrix = log.matrix("joint_path_length_rad")
    assert matrix.shape == (6, 6) and matrix[0, 1] == 1.5 and np.isnan(matrix[1, 0])
    success = log.success_matrix()
    assert success[0, 1] == 1 and success[1, 0] == 0 and success[2, 3] == -1
    log.write_matrix_csv(tmp_path / "m.csv", success)
    lines = (tmp_path / "m.csv").read_text().splitlines()
    assert lines[0].split(",")[1:] == list(VIEW_IDS) and lines[1].split(",")[2] == "1"
    with pytest.raises(ValueError):
        log.add({"source": "FRONT", "target": "NOWHERE"})


# --------------------------------------------------------------------------- R2 scene: six views, 30 transitions

def test_scene_config_geometry(scene) -> None:
    config, kinematics, checker, targets, _ = scene
    assert np.isclose(config.view_radius_m, 3.0 * max(config.mug_nominal_size_m))
    assert np.allclose(config.world_to_base[:3, 3], config.base_position_m)
    names = {o.name for o in checker.obstacles}
    assert {"floor", "table", "mug", "robot_mount"} <= names
    # The base mount, table and mug do not overlap the robot's own base column.
    assert checker.check(np.array(config.raw["views"]["start_configurations"]["FRONT"])).valid


def test_documented_start_configurations_reach_all_six_views(scene) -> None:
    from simulation.camera_views import VIEW_IDS
    from simulation.robot_arm.camera_pose import pose_error

    config, kinematics, checker, targets, q_views = scene
    assert set(q_views) == set(VIEW_IDS)
    for view in VIEW_IDS:
        q = q_views[view]
        assert kinematics.limit_margin(q) >= 0.09, view
        report = checker.check(q)
        assert report.valid and report.min_world_clearance_m >= 0.03, (view, report)
        position, orientation = pose_error(kinematics.camera_pose(q), targets[view].camera_pose_optical)
        assert position < 1e-3 and orientation < 0.1, (view, position, orientation)


def test_ik_from_scratch_finds_collision_free_solutions_for_all_views(scene) -> None:
    from simulation.camera_views import VIEW_IDS
    from simulation.robot_arm.kinematics import IKSettings

    config, kinematics, checker, targets, _ = scene
    for view in VIEW_IDS:
        result = kinematics.solve_ik(targets[view].camera_pose_optical, random_seeds=48, rng_seed=0,
                                     settings=IKSettings(max_iterations=200), is_valid=checker.is_valid)
        assert result.success, (view, result.message)


def test_all_thirty_directed_transitions_plan_collision_free(scene) -> None:
    from simulation.camera_views import VIEW_IDS
    from simulation.robot_arm.motion_planner import MotionPlanner, PlannerSettings, motion_metrics

    config, kinematics, checker, _, q_views = scene
    settings = PlannerSettings(**{k: v for k, v in config.planning.items() if k in PlannerSettings.__dataclass_fields__})
    planner = MotionPlanner(checker, settings)
    count = 0
    for source in VIEW_IDS:
        for target in VIEW_IDS:
            if source == target:
                continue
            plan = planner.plan(q_views[source], q_views[target])
            assert plan.success, (source, target, plan.message)
            assert checker.path_report(plan.path, settings.resolution_rad)["collision_free"], (source, target)
            trajectory = planner.time_parameterize(plan.path)
            metrics = motion_metrics(kinematics, trajectory.positions, trajectory.times)
            assert metrics["joint_path_length_rad"] >= np.linalg.norm(q_views[target] - q_views[source]) - 1e-6
            assert metrics["duration_s"] > 0
            count += 1
    assert count == 30


# --------------------------------------------------------------------------- camera integration (geometry)

def _project(camera_optical, points, focal_mm=20.0, aperture_mm=20.955, size=256):
    local = (np.asarray(points) - camera_optical[:3, 3]) @ camera_optical[:3, :3]
    focal_px = size * focal_mm / aperture_mm
    return local, focal_px * local[:, :2] / local[:, 2:3] + size / 2.0


def test_eye_in_hand_camera_sees_whole_mug_unoccluded_at_every_view(scene) -> None:
    from itertools import product

    from simulation.camera_views import VIEW_IDS

    config, kinematics, checker, _, q_views = scene
    size = np.asarray(config.mug_nominal_size_m)
    lower = config.mug_center - size / 2.0
    corners = np.array([lower + size * np.array(c) for c in product((0, 1), repeat=3)])
    for view in VIEW_IDS:
        q = q_views[view]
        camera = kinematics.camera_pose(q)
        local, pixels = _project(camera, corners)
        assert np.all(local[:, 2] > 0.05), view                       # mug in front of the camera
        assert np.all((pixels > 0) & (pixels < 256)), (view, pixels)  # whole bounding box inside the image
        # No robot collision sphere lies between the camera and the mug inside the image cone.
        spheres = checker.sphere_positions(q)
        radii = checker.world_spheres.radii
        own = np.array([f == "camera" for f in checker.world_spheres.frames])
        sphere_local, sphere_px = _project(camera, spheres)
        depth_to_mug = np.linalg.norm(config.mug_center - camera[:3, 3])
        margin_px = 256 * 20.0 / 20.955 * radii / np.maximum(sphere_local[:, 2], 1e-6)
        in_front = (sphere_local[:, 2] > 0) & (sphere_local[:, 2] < depth_to_mug) & ~own
        in_view = np.all((sphere_px > -margin_px[:, None]) & (sphere_px < 256 + margin_px[:, None]), axis=1)
        assert not np.any(in_front & in_view), (view, np.asarray(checker.world_spheres.frames)[in_front & in_view])


# --------------------------------------------------------------------------- Isaac Sim integration (opt-in)

@pytest.mark.skipif(not os.environ.get("R2_ISAAC_PYTHON"), reason="set R2_ISAAC_PYTHON to Isaac Sim 6.1 python.bat/python.sh")
def test_isaac_sim_demo_end_to_end(tmp_path) -> None:
    import json

    command = [os.environ["R2_ISAAC_PYTHON"], str(ROOT / "scripts" / "demo_panda_six_views.py"),
               "--transitions", "FRONT:CLOSER", "RIGHT:BACK", "--output-dir", str(tmp_path)]
    subprocess.run(command, cwd=ROOT, check=True, timeout=1800, shell=sys.platform == "win32")
    summary = json.loads((tmp_path / "transitions.json").read_text())
    assert summary["mode"] == "isaac_sim" and summary["ik_ok_views"] == 6
    assert summary["transitions_successful"] == summary["transitions_attempted"] == 2
    for view in summary["views"].values():
        assert (tmp_path / view["sim"]["image"]).exists()
        assert view["sim"]["sim_usd_camera_error"][0] < 5e-3
