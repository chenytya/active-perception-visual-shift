"""R2 Phase 3, stage 1: tabletop environment generalization and motion validation (CPU core).

This module adds the pieces the tabletop feasibility study needs on top of the Phase 1/2
robot stack, without changing it:

* tabletop configurations derived from the unmodified Phase 2 scene config;
* object support validation from the object's measured mesh points;
* per-view reachability records that keep failures instead of raising;
* per-transition planning records;
* execution with a per-physics-step recording of the measured robot state, and the
  planned-versus-executed collision check on every recorded sample;
* trajectory serialization with integrity checks;
* geometric (field of view, ray) and image-based visibility checks, kept separate;
* feasibility classification and per-environment aggregation.

IK, collision checking, planning, time parameterization and execution are the existing
``PandaKinematics``, ``CollisionChecker``, ``MotionPlanner`` and ``TrajectoryExecutor``.
Nothing here imports Isaac Sim; ``simulation.robot_arm.tabletop_env`` holds the simulator part.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from simulation.camera_views import VIEW_IDS
from simulation.robot_arm.camera_pose import pose_error, project_points_usd_camera, quat_wxyz_from_matrix
from simulation.robot_arm.kinematics import IKSettings
from simulation.robot_arm.motion_planner import TrajectoryExecutor
from simulation.robot_arm.panda_env import R2SceneConfig, load_scene_config


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHASE3_CONFIG = ROOT / "configs" / "r2_phase3_tabletop.yaml"

FAILURE_TYPES = ("object_support_failure", "ik_failure", "joint_limit_failure", "collision_failure", "planning_failure",
                 "execution_failure", "physx_contact", "pose_tolerance_failure", "visibility_failure")
CATEGORIES = ("fully_feasible", "partially_feasible", "execution_failure", "not_verified", "object_support_failure")
NOT_VERIFIED = "not_verified"
PAIRS = tuple((a, b) for a in VIEW_IDS for b in VIEW_IDS if a != b)   # the 30 directed transitions


def transition_name(source: str, target: str) -> str:
    return f"{source.lower()}_to_{target.lower()}"


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return to_jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return value.as_posix()
    return value


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(to_jsonable(value), indent=1), encoding="utf-8")
    temporary.replace(path)


# --------------------------------------------------------------------------- configuration

@dataclass(frozen=True)
class TabletopEnvironment:
    env_id: str
    name: str
    size_xy_m: tuple[float, float]

    @property
    def half_extents_xy_m(self) -> tuple[float, float]:
        return (self.size_xy_m[0] / 2.0, self.size_xy_m[1] / 2.0)


@dataclass
class Phase3Config:
    raw: dict
    path: Path
    base: R2SceneConfig
    base_path: Path
    environments: dict[str, TabletopEnvironment]

    def scene_config(self, env_id: str) -> R2SceneConfig:
        """Phase 2 scene with only the tabletop size (and the validation camera resolution) replaced."""
        environment = self.environments[env_id]
        return replace(self.base, table_half_extents_xy_m=environment.half_extents_xy_m,
                       camera_resolution_hw=tuple(self.raw["camera"]["resolution_hw"]))


def load_phase3_config(path: Path | str = DEFAULT_PHASE3_CONFIG) -> Phase3Config:
    import yaml

    path = Path(path)
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    base_path = ROOT / raw["base_scene_config"]
    base = load_scene_config(base_path)
    if abs(float(raw["table"]["top_height_m"]) - base.table_top_height_m) > 1e-12:
        raise ValueError("Phase 3 keeps the Phase 2 tabletop height; table.top_height_m differs from the base scene")
    environments = {}
    for env_id, entry in raw["environments"].items():
        if entry.get("object_placement", "center") != "center":
            raise ValueError(f"{env_id}: only object_placement 'center' is implemented in this stage")
        size = tuple(float(v) for v in entry["tabletop_size_xy_m"])
        if len(size) != 2 or min(size) <= 0.0:
            raise ValueError(f"{env_id}: tabletop_size_xy_m must be two positive numbers")
        environments[env_id] = TabletopEnvironment(env_id, str(entry["name"]), size)
    if "T0" not in environments or environments["T0"].half_extents_xy_m != tuple(base.table_half_extents_xy_m):
        raise ValueError("T0 must reproduce the Phase 2 tabletop geometry of the base scene config")
    return Phase3Config(raw, path, base, base_path, environments)


def table_box_bounds(config: R2SceneConfig) -> tuple[np.ndarray, np.ndarray]:
    """World (min, max) of the table box the scene builds and the planner models."""
    x, y = config.mug_position_xy
    hx, hy = config.table_half_extents_xy_m
    return np.array([x - hx, y - hy, 0.0]), np.array([x + hx, y + hy, config.table_top_height_m])


def geometry_consistency(config: R2SceneConfig, obstacles: Sequence, rendered_table_bounds=None,
                         tolerance_m: float = 1e-6) -> dict:
    """The tabletop of the config, of the planner obstacle and (when given) of the simulator prim must agree.

    The simulator table is one prim that carries both the rendered cube and the PhysX collider, so its
    world bounds describe the rendered and the PhysX geometry at once.
    """
    expected = table_box_bounds(config)
    table = next(o for o in obstacles if o.name == "table")
    planner = (np.asarray(table.center) - np.asarray(table.half_extents), np.asarray(table.center) + np.asarray(table.half_extents))
    report = {"config_table_bounds_m": [expected[0].tolist(), expected[1].tolist()],
              "planner_table_bounds_m": [planner[0].tolist(), planner[1].tolist()],
              "planner_matches_config": bool(np.allclose(planner[0], expected[0], atol=tolerance_m)
                                             and np.allclose(planner[1], expected[1], atol=tolerance_m)
                                             and abs(table.yaw_rad) < 1e-12)}
    if rendered_table_bounds is None:
        report.update(simulator_table_bounds_m=None, simulator_matches_config=NOT_VERIFIED)
    else:
        lower, upper = (np.asarray(v, dtype=float) for v in rendered_table_bounds)
        report.update(simulator_table_bounds_m=[lower.tolist(), upper.tolist()],
                      simulator_matches_config=bool(np.allclose(lower, expected[0], atol=tolerance_m)
                                                    and np.allclose(upper, expected[1], atol=tolerance_m)))
    report["consistent"] = report["planner_matches_config"] and report["simulator_matches_config"] is True
    return report


# --------------------------------------------------------------------------- object support

def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull (Andrew's monotone chain); collinear input gives its two end points."""
    unique = np.unique(np.round(np.asarray(points, dtype=float), 9), axis=0)
    if len(unique) <= 2:
        return unique

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in unique[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def point_in_convex_polygon(point, hull: np.ndarray, tolerance: float = 1e-9) -> bool:
    """True when ``point`` is inside or on a counter-clockwise convex polygon (False for degenerate hulls)."""
    if len(hull) < 3:
        return False
    a, b = hull, np.roll(hull, -1, axis=0)
    cross = (b[:, 0] - a[:, 0]) * (point[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (point[0] - a[:, 0])
    return bool(np.all(cross >= -tolerance))


def support_report(points, config: R2SceneConfig, *, contact_band_m: float = 0.002, height_tolerance_m: float = 1e-4,
                   min_edge_margin_m: float = 0.0, other_obstacles: Sequence = ()) -> dict:
    """Can the tabletop support the object as placed? ``points`` are the object's world mesh points.

    * support region: mesh points within ``contact_band_m`` of the lowest point; all of it must lie on
      the tabletop, at least ``min_edge_margin_m`` from the edge;
    * the bounding-box center (the only center available: the assets carry no mass data) must be above
      the convex hull of the support region;
    * the bottom must be at the tabletop height and no mesh point may be below the tabletop;
    * the object must not intersect any other scene obstacle.

    The whole footprint (all points) is also measured: a negative ``footprint_margin_m`` means the
    object overhangs the edge even though its support region is on the table.
    """
    points = np.asarray(points, dtype=float)
    lower, upper = points.min(axis=0), points.max(axis=0)
    table_lower, table_upper = table_box_bounds(config)
    center_xy = (table_lower[:2] + table_upper[:2]) / 2.0
    half = (table_upper[:2] - table_lower[:2]) / 2.0
    top = float(table_upper[2])

    def edge_margin(xy):
        return float(np.min(half - np.abs(xy - center_xy)))

    contact = points[points[:, 2] <= lower[2] + contact_band_m]
    hull = convex_hull_2d(contact[:, :2])
    box_center = (lower + upper) / 2.0
    axis_xy = np.asarray(config.mug_position_xy, dtype=float)   # the object yaws about this vertical axis
    support_radius = float(np.max(np.hypot(*(contact[:, :2] - axis_xy).T)))
    checks = {
        "support_region_on_table": edge_margin(contact[:, :2]) >= min_edge_margin_m,
        "center_above_support_region": point_in_convex_polygon(box_center[:2], hull, tolerance=1e-9),
        "bottom_at_table_height": abs(float(lower[2]) - top) <= height_tolerance_m,
        "no_table_penetration": float(lower[2]) >= top - height_tolerance_m,
    }
    clearances = {}
    for obstacle in other_obstacles:
        clearances[obstacle.name] = float(np.min(obstacle.signed_distance(points)))
    checks["no_other_scene_intersection"] = all(v > 0.0 for v in clearances.values())
    failed = [name for name, ok in checks.items() if not ok]
    return {
        "supported": not failed,
        "failed_checks": failed,
        "checks": checks,
        "support_points": int(len(contact)),
        "support_hull_vertices": int(len(hull)),
        "support_margin_m": edge_margin(contact[:, :2]),
        "support_margin_all_yaws_m": float(np.min(half) - support_radius),
        "footprint_margin_m": edge_margin(points[:, :2]),
        "bottom_height_error_m": float(lower[2]) - top,
        "bounds_m": [lower.tolist(), upper.tolist()],
        "bounding_box_center_m": box_center.tolist(),
        "size_m": (upper - lower).tolist(),
        "clearance_to_other_obstacles_m": clearances,
        "contact_band_m": contact_band_m,
    }


# --------------------------------------------------------------------------- six-view reachability

def evaluate_views(kinematics, checker, targets: dict, documented: dict, center, *, ik_settings: IKSettings | None = None,
                   global_random_seeds: int = 96, rng_seed: int = 0, max_optical_axis_error_deg: float = 1.0) -> dict:
    """IK, joint-limit, collision and clearance record for each of the six views. Failures are kept, not raised.

    The selection rule is Phase 2's (``RobotViewEnvironment.refresh_geometry``): refine the documented
    configuration by local IK on the target; if that is not a valid configuration, take the valid
    solution of a seeded global search that is closest to the documented configuration. A valid
    configuration is inside the joint limits and keeps the planner's world and self margins.
    """
    settings = ik_settings or IKSettings()
    center = np.asarray(center, dtype=float)
    records = {}
    for view in VIEW_IDS:
        target = targets[view].camera_pose_optical
        seed = np.asarray(documented[view], dtype=float)
        record = {"view_id": view, "target": targets[view].as_dict(), "kinematic_solutions": None,
                  "failure_type": "", "failure_reason": ""}
        result = kinematics.solve_ik(target, seeds=[seed], random_seeds=0, settings=settings, is_valid=checker.is_valid)
        record["ik_source"] = "local_refinement_of_documented_configuration"
        if not result.success:
            solutions = kinematics.solve_ik_all(target, seeds=[seed], random_seeds=global_random_seeds, rng_seed=rng_seed,
                                                settings=settings)
            record["kinematic_solutions"] = len(solutions)
            record["ik_source"] = "global_search_closest_to_documented_configuration"
            valid = [s for s in solutions if checker.is_valid(s.q)]
            if valid:
                result = min(valid, key=lambda s: float(np.linalg.norm(s.q - seed)))
            elif solutions:
                # Kinematically reachable, but every solution violates a margin: report the least-bad one.
                reports = [checker.check(s.q) for s in solutions]
                slack = [min(r.min_world_clearance_m - checker.world_margin_m, r.min_self_clearance_m - checker.self_margin_m)
                         for r in reports]
                best = int(np.argmax(slack))
                result = solutions[best]
                result.success = False
                if all(r.collision_free for r in reports):
                    record["failure_type"] = "joint_limit_failure"
                    record["failure_reason"] = f"{len(solutions)} kinematic solution(s), all outside the joint limits"
                else:
                    blocking = sorted({name for r in reports for name in r.world_collisions})
                    self_blocked = sum(r.min_self_clearance_m < checker.self_margin_m for r in reports)
                    record["failure_type"] = "collision_failure"
                    record["failure_reason"] = (
                        f"{len(solutions)} kinematic solution(s), none keeps the collision margins; obstacles within the "
                        f"world margin: {blocking or 'none'}; solutions below the self margin: {self_blocked}; least-bad "
                        f"solution: world clearance {reports[best].min_world_clearance_m:.4f} m to "
                        f"{reports[best].closest_obstacle} ({reports[best].closest_robot_frame}), self clearance "
                        f"{reports[best].min_self_clearance_m:.4f} m")
            else:
                on_limit = kinematics.limit_margin(result.q) <= 2.0 * settings.limit_margin_rad
                record["failure_type"] = "joint_limit_failure" if on_limit else "ik_failure"
                record["failure_reason"] = (
                    f"no kinematic solution from {global_random_seeds + 1} starts; the attempt from the documented "
                    f"configuration stopped {'on a joint limit ' if on_limit else ''}with residual "
                    f"{result.position_error_m:.4f} m / {result.orientation_error_deg:.3f} deg")
        q = np.asarray(result.q, dtype=float)
        report = checker.check(q)
        camera = kinematics.camera_pose(q)
        to_center = center - camera[:3, 3]
        cosine = float(np.dot(camera[:3, 2], to_center) / max(np.linalg.norm(to_center), 1e-12))
        axis_error = math.degrees(math.acos(min(1.0, max(-1.0, cosine))))
        record.update(
            ik_success=bool(result.success), q=q.tolist(),
            position_residual_m=float(result.position_error_m), orientation_residual_deg=float(result.orientation_error_deg),
            within_joint_limits=bool(report.within_limits), joint_limit_margin_rad=kinematics.limit_margin(q),
            collision_free=bool(report.collision_free), min_world_clearance_m=float(report.min_world_clearance_m),
            min_self_clearance_m=float(report.min_self_clearance_m), closest_obstacle=report.closest_obstacle,
            closest_robot_frame=report.closest_robot_frame, world_collisions=list(report.world_collisions),
            change_from_documented_rad=float(np.max(np.abs(q - seed))), optical_axis_error_deg=axis_error,
            hand_pose_world=kinematics.hand_pose(q).tolist())
        if result.success and axis_error > max_optical_axis_error_deg:
            record["failure_type"] = "visibility_failure"
            record["failure_reason"] = f"optical axis misses the object center by {axis_error:.3f} deg"
        record["feasible"] = bool(result.success and not record["failure_type"])
        records[view] = record
    return records


# --------------------------------------------------------------------------- transition planning

def plan_transition(planner, q_source, q_target) -> dict:
    """Plan one directed transition with the existing planner; returns the record, the path and the trajectory.

    Direct joint-space segment first, RRT-Connect plus shortcutting otherwise (``MotionPlanner.plan``),
    then the dense collision re-check and the time parameterization, as in Phase 2.
    """
    checker, kinematics, settings = planner.checker, planner.kinematics, planner.settings
    started = time.perf_counter()
    plan = planner.plan(q_source, q_target)
    record = {"plan_success": bool(plan.success), "plan_method": plan.method, "planner_time_s": float(plan.planning_time_s),
              "rrt_iterations": int(plan.iterations), "planner_collision_checks": int(plan.collision_checks),
              "plan_message": plan.message, "n_waypoints": len(plan.path)}
    if not plan.success:
        record.update(planning_wall_s=time.perf_counter() - started, failure_type="planning_failure",
                      failure_reason=plan.message)
        return {"record": record, "plan": plan, "trajectory": None, "dense": None}
    trajectory = planner.time_parameterize(plan.path)
    dense = checker.path_report(plan.path, settings.resolution_rad)
    limits_ok = bool(all(kinematics.within_limits(q) for q in trajectory.positions))
    metrics = path_metrics(kinematics, trajectory.positions)
    record.update(
        planning_wall_s=time.perf_counter() - started,
        dense_check_samples=int(dense["samples"]), collision_check_count=int(plan.collision_checks + dense["samples"]),
        planned_collision_free=bool(dense["collision_free"]), planned_within_joint_limits=limits_ok,
        planned_min_world_clearance_m=float(dense["min_world_clearance_m"]),
        planned_min_self_clearance_m=float(dense["min_self_clearance_m"]),
        planned_first_invalid=dense["first_invalid"], planned_duration_s=trajectory.duration_s,
        planned_samples=int(len(trajectory.times)),
        joint_path_length_rad=metrics["joint_path_length_rad"], camera_path_length_m=metrics["camera_path_length_m"],
        end_effector_path_length_m=metrics["end_effector_path_length_m"],
        failure_type="", failure_reason="")
    if not dense["collision_free"] or not limits_ok:
        bad = dense["first_invalid"] or {}
        record["failure_type"] = "collision_failure" if not dense["collision_free"] else "joint_limit_failure"
        record["failure_reason"] = (f"planned path failed the dense re-check at sample {bad.get('sample')}: "
                                    f"{bad.get('world_collisions')} world clearance {bad.get('min_world_clearance_m')}")
    return {"record": record, "plan": plan, "trajectory": trajectory, "dense": dense}


def path_metrics(kinematics, positions, frames: Sequence[dict] | None = None) -> dict:
    """Joint, camera and end-effector (``panda_hand``) path lengths of a sampled joint path."""
    positions = np.asarray(positions, dtype=float)
    frames = frames if frames is not None else [kinematics.link_frames(q) for q in positions]
    camera = np.array([f["camera"][:3, 3] for f in frames])
    hand = np.array([f["panda_hand"][:3, 3] for f in frames])
    return {"joint_path_length_rad": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
            "camera_path_length_m": float(np.linalg.norm(np.diff(camera, axis=0), axis=1).sum()),
            "end_effector_path_length_m": float(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum())}


# --------------------------------------------------------------------------- execution with full logging

class RecordingRobot:
    """Wraps a robot so that ``TrajectoryExecutor`` runs unchanged while every physics step is recorded.

    One sample is taken right after each physics step: simulation time, measured joint positions and
    velocities, the command that was active during the step and, when the robot provides it, the
    end-effector pose reported by the simulator. Values the robot cannot provide stay ``None``; nothing
    is interpolated.
    """

    def __init__(self, robot) -> None:
        self.robot = robot
        self.physics_dt = float(robot.physics_dt)
        self.samples: list[dict] = []
        self._velocity = getattr(robot, "get_joint_velocities", None)
        self._time = getattr(robot, "sim_time", None)
        self._hand = getattr(robot, "hand_world_pose", None)
        self.time_source = "simulator_clock" if self._time else "step_count_times_physics_dt"
        self.start_time_s = float(self._time()) if self._time else 0.0
        self.start_q = np.asarray(robot.get_joint_positions(), dtype=float)
        self._q = self.start_q
        self._command = (None, None)

    def get_joint_positions(self) -> np.ndarray:
        return self._q

    def set_joint_position_targets(self, q, qd=None) -> None:
        self._command = (np.array(q, dtype=float), None if qd is None else np.array(qd, dtype=float))
        self.robot.set_joint_position_targets(q, qd)

    def step(self) -> None:
        self.robot.step()
        self._q = np.asarray(self.robot.get_joint_positions(), dtype=float)
        index = len(self.samples) + 1
        self.samples.append({
            "sim_time_s": float(self._time()) if self._time else self.start_time_s + index * self.physics_dt,
            "q": self._q.copy(),
            "qd": np.asarray(self._velocity(), dtype=float) if self._velocity else None,
            "q_cmd": self._command[0], "qd_cmd": self._command[1],
            "hand_pose": np.asarray(self._hand(), dtype=float) if self._hand else None,
        })


def annotate_samples(recorder: RecordingRobot, kinematics, checker, trajectory) -> list[dict]:
    """Per-sample tracking error, end-effector and camera pose, and sphere-model clearance of the measured state."""
    track_steps = max(1, int(math.ceil(trajectory.duration_s / recorder.physics_dt)))
    rows = []
    for index, sample in enumerate(recorder.samples):
        q = sample["q"]
        frames = kinematics.link_frames(q)
        report = checker.check(q)
        measured_hand = sample["hand_pose"]
        hand = measured_hand if measured_hand is not None else frames["panda_hand"]
        camera = kinematics.mount.camera_pose_from_hand(hand)
        rows.append({
            "sample": index, "sim_time_s": sample["sim_time_s"], "time_from_start_s": sample["sim_time_s"] - recorder.start_time_s,
            "phase": "track" if index < track_steps else "settle",
            "q": q, "qd": sample["qd"], "q_cmd": sample["q_cmd"], "qd_cmd": sample["qd_cmd"],
            "tracking_error_rad": float(np.max(np.abs(sample["q_cmd"] - q))) if sample["q_cmd"] is not None else None,
            "hand_position_m": hand[:3, 3], "hand_quaternion_wxyz": quat_wxyz_from_matrix(hand[:3, :3]),
            "camera_position_m": camera[:3, 3], "camera_quaternion_wxyz": quat_wxyz_from_matrix(camera[:3, :3]),
            "fk_hand_deviation_m": (float(np.linalg.norm(measured_hand[:3, 3] - frames["panda_hand"][:3, 3]))
                                    if measured_hand is not None else None),
            "min_world_clearance_m": float(report.min_world_clearance_m), "closest_obstacle": report.closest_obstacle,
            "closest_robot_frame": report.closest_robot_frame, "min_self_clearance_m": float(report.min_self_clearance_m),
            "within_joint_limits": bool(kinematics.within_limits(q, tolerance=1e-3)), "physx_contacts": 0,
            "_fk": frames,
        })
    return rows


def execute_transition(robot, kinematics, checker, trajectory, target_camera_pose, *, settle_tolerance_rad: float = 2e-3,
                       position_tolerance_m: float = 0.005, orientation_tolerance_deg: float = 1.0,
                       contact_separation_m: float = 0.0) -> dict:
    """Execute a planned trajectory with the existing controller and judge it with the Phase 2 move criteria.

    The robot must already be at the trajectory's first configuration. Returns the per-step rows, the
    contacts, the metrics and the list of failures. A raised exception is recorded as an
    ``execution_failure``; the samples recorded up to that point are kept.
    """
    recorder = RecordingRobot(robot)
    monitor = hasattr(robot, "start_contact_monitor")
    if monitor:
        robot.start_contact_monitor()
    exception, execution = None, None
    try:
        execution = TrajectoryExecutor(recorder).execute(trajectory)
    except Exception as error:   # the arm stopped somewhere along the path
        exception = error
    all_contacts = list(robot.stop_contact_monitor()) if monitor else []
    contacts = [c for c in all_contacts if c["min_separation_m"] <= contact_separation_m]
    rows = annotate_samples(recorder, kinematics, checker, trajectory)
    if rows and contacts:
        times = np.array([r["sim_time_s"] for r in rows])
        for contact in contacts:
            rows[int(np.argmin(np.abs(times - contact["time_s"])))]["physx_contacts"] += 1

    failures: list[dict] = []
    metrics: dict = {"execution_started": True, "executed_samples": len(rows), "time_source": recorder.time_source,
                     "end_effector_pose_source": ("simulator_rigid_body_pose" if rows and recorder._hand else
                                                  "forward_kinematics_of_measured_joints"),
                     "camera_pose_source": "end_effector_pose_times_fixed_mount_transform",
                     "physx_contact_monitor": monitor, "physx_contact_reports": len(all_contacts),
                     "physx_contacts": len(contacts) if monitor else None}
    if exception is not None:
        failures.append({"type": "execution_failure", "message": f"{type(exception).__name__}: {exception}"})
    if rows:
        path = [recorder.start_q] + [r["q"] for r in rows]
        frames = [kinematics.link_frames(recorder.start_q)] + [r["_fk"] for r in rows]
        world = np.array([r["min_world_clearance_m"] for r in rows])
        selfs = np.array([r["min_self_clearance_m"] for r in rows])
        worst_world, worst_self = int(np.argmin(world)), int(np.argmin(selfs))
        q_final = rows[-1]["q"]
        position, orientation = pose_error(kinematics.camera_pose(q_final), target_camera_pose)
        tracking = [r["tracking_error_rad"] for r in rows if r["tracking_error_rad"] is not None]
        limits_ok = all(r["within_joint_limits"] for r in rows)
        deviations = [r["fk_hand_deviation_m"] for r in rows if r["fk_hand_deviation_m"] is not None]
        metrics.update(
            **{f"executed_{k}": v for k, v in path_metrics(kinematics, path, frames).items()},
            executed_duration_s=float(rows[-1]["time_from_start_s"]),
            executed_min_world_clearance_m=float(world[worst_world]),
            executed_min_world_clearance_sample=worst_world, executed_min_world_clearance_obstacle=rows[worst_world]["closest_obstacle"],
            executed_min_world_clearance_frame=rows[worst_world]["closest_robot_frame"],
            executed_min_self_clearance_m=float(selfs[worst_self]), executed_min_self_clearance_sample=worst_self,
            executed_samples_below_world_margin=int(np.sum(world < checker.world_margin_m)),
            executed_within_joint_limits=bool(limits_ok),
            max_tracking_error_rad=float(max(tracking)) if tracking else None,
            final_joint_error_rad=float(np.max(np.abs(q_final - trajectory.positions[-1]))),
            final_camera_position_error_m=position, final_camera_orientation_error_deg=orientation,
            max_fk_hand_deviation_m=float(max(deviations)) if deviations else None,
            last_robot_state_rad=q_final.tolist())
        if execution is not None:
            metrics.update(execution_wall_s=float(execution.wall_time_s), settle_steps=int(execution.settle_steps))
        if world[worst_world] < 0.0 or selfs[worst_self] < 0.0:
            which = "world" if world[worst_world] < 0.0 else "self"
            sample = worst_world if which == "world" else worst_self
            failures.append({"type": "collision_failure", "sample": sample, "obstacle": rows[sample]["closest_obstacle"],
                             "message": f"executed path intersects the sphere model ({which}) at sample {sample}: "
                                        f"world {world[sample]:.4f} m ({rows[sample]['closest_obstacle']}), self {selfs[sample]:.4f} m"})
        if contacts:
            first = min(contacts, key=lambda c: c["time_s"])
            failures.append({"type": "physx_contact", "obstacle": first["scene_collider"],
                             "message": f"{len(contacts)} PhysX robot-scene contact(s); first: {first['robot_actor']} with "
                                        f"{first['scene_collider']} at t={first['time_s']:.4f} s"})
        if not limits_ok:
            sample = next(r["sample"] for r in rows if not r["within_joint_limits"])
            failures.append({"type": "joint_limit_failure", "sample": sample,
                             "message": f"measured joint position outside the limits at sample {sample}"})
        if exception is None and metrics["final_joint_error_rad"] > settle_tolerance_rad:
            failures.append({"type": "execution_failure",
                             "message": f"did not settle: final joint error {metrics['final_joint_error_rad']:.5f} rad"})
        if exception is None and (position > position_tolerance_m or orientation > orientation_tolerance_deg):
            failures.append({"type": "pose_tolerance_failure",
                             "message": f"final camera pose error {position:.5f} m / {orientation:.4f} deg"})
    for row in rows:
        row.pop("_fk")
    return {"rows": rows, "contacts": contacts, "metrics": metrics, "failures": failures,
            "start_q": recorder.start_q, "start_time_s": recorder.start_time_s}


# --------------------------------------------------------------------------- trajectory serialization

JOINTS = tuple(f"{i}" for i in range(1, 8))
PLANNED_COLUMNS = ("sample", "time_s", *(f"q{j}_rad" for j in JOINTS), *(f"qd{j}_fd_rad_s" for j in JOINTS))
EXECUTED_COLUMNS = (
    "sample", "sim_time_s", "time_from_start_s", "phase",
    *(f"q{j}_rad" for j in JOINTS), *(f"qd{j}_rad_s" for j in JOINTS),
    *(f"q{j}_cmd_rad" for j in JOINTS), *(f"qd{j}_cmd_rad_s" for j in JOINTS), "tracking_error_rad",
    "ee_x_m", "ee_y_m", "ee_z_m", "ee_qw", "ee_qx", "ee_qy", "ee_qz",
    "cam_x_m", "cam_y_m", "cam_z_m", "cam_qw", "cam_qx", "cam_qy", "cam_qz", "fk_ee_deviation_m",
    "min_world_clearance_m", "closest_obstacle", "closest_robot_frame", "min_self_clearance_m",
    "within_joint_limits", "physx_contacts")


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def _vector(value, n: int) -> list[str]:
    return [""] * n if value is None else [_cell(float(v)) for v in value]


def write_planned_trajectory(path, trajectory) -> None:
    """Time-stamped planned joint positions; velocities are finite differences of those samples (labelled ``_fd``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PLANNED_COLUMNS)
        for index, (t, q) in enumerate(zip(trajectory.times, trajectory.positions)):
            writer.writerow([index, _cell(float(t)), *_vector(q, 7), *_vector(trajectory.velocity_at(float(t)), 7)])


def write_executed_trajectory(path, rows: Sequence[dict]) -> None:
    """One row per recorded physics step, with the simulator's own timestamps. Empty cells mean not measured."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(EXECUTED_COLUMNS)
        for r in rows:
            writer.writerow([r["sample"], _cell(r["sim_time_s"]), _cell(r["time_from_start_s"]), r["phase"],
                             *_vector(r["q"], 7), *_vector(r["qd"], 7), *_vector(r["q_cmd"], 7), *_vector(r["qd_cmd"], 7),
                             _cell(r["tracking_error_rad"]), *_vector(r["hand_position_m"], 3), *_vector(r["hand_quaternion_wxyz"], 4),
                             *_vector(r["camera_position_m"], 3), *_vector(r["camera_quaternion_wxyz"], 4),
                             _cell(r["fk_hand_deviation_m"]), _cell(r["min_world_clearance_m"]), r["closest_obstacle"],
                             r["closest_robot_frame"], _cell(r["min_self_clearance_m"]), _cell(r["within_joint_limits"]),
                             r["physx_contacts"]])


def read_trajectory(path) -> dict:
    """CSV -> column arrays (floats where possible; empty cells become NaN)."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    out = {}
    for index, name in enumerate(header):
        column = [row[index] for row in body]
        try:
            out[name] = np.array([float(v) if v != "" else np.nan for v in column])
        except ValueError:
            out[name] = np.array(column, dtype=object)
    return out


def transition_log_status(directory) -> dict:
    """Integrity of one transition's saved logs.

    ``complete`` requires the metrics file, and for every trajectory the metrics claim: the file, the
    recorded row count and the recorded checksum. An executed transition whose measured trajectory is
    missing or altered is ``not_verified``: its executed-path clearance cannot be re-derived, and the
    planned clearance is never used in its place.
    """
    directory = Path(directory)
    problems = []
    metrics_path = directory / "motion_metrics.json"
    if not metrics_path.exists():
        return {"complete": False, "problems": ["motion_metrics.json missing"], "executed_log_verified": False}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for kind in ("planned", "executed"):
        entry = (metrics.get("logs") or {}).get(kind)
        if not entry:
            continue
        path = directory / entry["file"]
        if not path.exists():
            problems.append(f"{entry['file']} missing")
            continue
        if file_sha256(path) != entry["sha256"]:
            problems.append(f"{entry['file']} checksum differs from the recorded one")
            continue
        rows = len(read_trajectory(path)["sample"])
        if rows != entry["rows"]:
            problems.append(f"{entry['file']} has {rows} rows, {entry['rows']} recorded")
    executed = bool(metrics.get("execution_started"))
    has_executed_log = bool((metrics.get("logs") or {}).get("executed"))
    if executed and not has_executed_log:
        problems.append("execution started but no executed trajectory was recorded")
    return {"complete": not problems, "problems": problems,
            "executed_log_verified": executed and has_executed_log and not problems}


# --------------------------------------------------------------------------- camera visibility

def fan_triangles(face_vertex_counts, face_vertex_indices) -> np.ndarray:
    """Triangulate polygon faces as fans -> (M, 3) vertex indices."""
    counts = np.asarray(face_vertex_counts, dtype=np.int64)
    indices = np.asarray(face_vertex_indices, dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    triangles = []
    for count in np.unique(counts):
        if count < 3:
            continue
        first = starts[counts == count]
        for k in range(1, count - 1):
            triangles.append(np.column_stack((indices[first], indices[first + k], indices[first + k + 1])))
    return np.concatenate(triangles) if triangles else np.zeros((0, 3), dtype=np.int64)


def _segment_hits_box(origin, points, lower, upper, shrink: float = 1e-4) -> np.ndarray:
    """Does the segment origin -> point pass through the axis-aligned box before reaching the point?"""
    lower, upper = np.asarray(lower) + shrink, np.asarray(upper) - shrink
    direction = points - origin
    safe = np.where(np.abs(direction) < 1e-12, 1e-12, direction)
    t1, t2 = (lower - origin) / safe, (upper - origin) / safe
    t_near, t_far = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
    return (t_far >= np.maximum(t_near, 0.0)) & (t_near < 1.0 - 1e-6)


def _segment_hits_spheres(origin, points, centers, radii) -> np.ndarray:
    direction = points - origin                                   # (N, 3)
    length2 = np.maximum(np.einsum("ij,ij->i", direction, direction), 1e-18)
    to_center = centers - origin                                  # (S, 3)
    t = np.clip((direction @ to_center.T) / length2[:, None], 0.0, 1.0)   # (N, S)
    closest = origin + t[:, :, None] * direction[:, None, :]
    distance = np.linalg.norm(closest - centers[None, :, :], axis=2)
    return (distance < radii[None, :]).any(axis=1)


def geometric_visibility(points, camera_position, camera_rotation_usd, *, focal_length_mm: float, horizontal_aperture_mm: float,
                         width: int, height: int, center, table_bounds, robot_sphere_centers=None, robot_sphere_radii=None,
                         max_points: int = 4000) -> dict:
    """Geometric checks only: field of view and straight-line obstruction by the tabletop and the robot.

    ``points`` are the object's world mesh points (subsampled evenly to ``max_points``). A point is in
    the field of view when it projects inside the image in front of the camera. Obstruction is tested
    with the segment from the camera to each in-view point against the table box and against the robot
    collision spheres (spheres that contain the camera position, i.e. the camera body, are skipped).
    The sphere model is conservative, so robot obstruction is an upper estimate. Self-occlusion of the
    object is not modelled, and nothing here looks at the rendered image.
    """
    points = np.asarray(points, dtype=float)
    if len(points) > max_points:
        points = points[np.linspace(0, len(points) - 1, max_points).astype(int)]
    origin = np.asarray(camera_position, dtype=float)
    kwargs = dict(focal_length_mm=focal_length_mm, horizontal_aperture_mm=horizontal_aperture_mm, width=width, height=height)
    pixels, depth = project_points_usd_camera(points, origin, camera_rotation_usd, **kwargs)
    inside = (depth > 0.01) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    center_pixel, center_depth = project_points_usd_camera([center], origin, camera_rotation_usd, **kwargs)
    center_in = bool(center_depth[0] > 0.01 and 0 <= center_pixel[0, 0] < width and 0 <= center_pixel[0, 1] < height)
    lower, upper = points.min(axis=0), points.max(axis=0)
    corners = np.array([[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])])
    corner_pixels, corner_depth = project_points_usd_camera(corners, origin, camera_rotation_usd, **kwargs)
    corners_in = bool(np.all((corner_depth > 0.01) & (corner_pixels[:, 0] >= 0) & (corner_pixels[:, 0] < width)
                             & (corner_pixels[:, 1] >= 0) & (corner_pixels[:, 1] < height)))
    visible = points[inside]
    by_table = _segment_hits_box(origin, visible, *table_bounds) if len(visible) else np.zeros(0, dtype=bool)
    by_robot = np.zeros(len(visible), dtype=bool)
    if robot_sphere_centers is not None and len(visible):
        centers, radii = np.asarray(robot_sphere_centers, dtype=float), np.asarray(robot_sphere_radii, dtype=float)
        keep = np.linalg.norm(centers - origin, axis=1) > radii + 0.005
        if keep.any():
            by_robot = _segment_hits_spheres(origin, visible, centers[keep], radii[keep])
    count = max(len(visible), 1)
    return {
        "method": "geometric (projection and ray tests; not image-based)",
        "points_tested": int(len(points)),
        "object_center_in_fov": center_in,
        "object_center_pixel": center_pixel[0].tolist(),
        "fraction_points_in_fov": float(inside.mean()),
        "bounding_box_fully_in_fov": corners_in,
        "all_points_in_fov": bool(inside.all()),
        "fraction_in_fov_points_behind_table": float(by_table.sum() / count),
        "fraction_in_fov_points_behind_robot_spheres": float(by_robot.sum() / count),
        "camera_distance_to_center_m": float(np.linalg.norm(np.asarray(center) - origin)),
    }


def silhouette_masks(points, triangles, camera_position, camera_rotation_usd, *, focal_length_mm: float,
                     horizontal_aperture_mm: float, width: int, height: int, pad: int | None = None) -> dict:
    """Unobstructed silhouette of the object mesh in the image, by rasterizing its projected triangles.

    Returns the in-image mask and the fraction of the whole silhouette (drawn on a padded canvas) that
    falls inside the image. Triangles with a vertex behind the camera are skipped.
    """
    from PIL import Image, ImageDraw

    pad = max(width, height) if pad is None else pad
    pixels, depth = project_points_usd_camera(points, camera_position, camera_rotation_usd, focal_length_mm=focal_length_mm,
                                              horizontal_aperture_mm=horizontal_aperture_mm, width=width, height=height)
    triangles = np.asarray(triangles, dtype=np.int64)
    front = np.all(depth[triangles] > 0.01, axis=1)
    canvas = Image.new("1", (width + 2 * pad, height + 2 * pad), 0)
    draw = ImageDraw.Draw(canvas)
    corners = np.clip(pixels[triangles[front]] + pad, -4.0 * pad, width + 6.0 * pad)
    for triangle in corners.reshape(-1, 6).tolist():
        draw.polygon(triangle, fill=1, outline=1)
    full = np.asarray(canvas, dtype=bool)
    mask = full[pad:pad + height, pad:pad + width]
    total = int(full.sum())
    return {"mask": mask, "silhouette_pixels_in_image": int(mask.sum()), "silhouette_pixels_total": total,
            "silhouette_fraction_in_image": float(mask.sum() / total) if total else 0.0,
            "triangles_drawn": int(front.sum()), "triangles_skipped_behind_camera": int((~front).sum())}


def erode_mask(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Binary erosion with a (2 * pixels + 1) square: keeps pixels whose whole neighbourhood is in the mask."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, pixels, constant_values=False)
    out = np.ones_like(mask)
    height, width = mask.shape
    for dy in range(2 * pixels + 1):
        for dx in range(2 * pixels + 1):
            out &= padded[dy:dy + height, dx:dx + width]
    return out


def image_visibility(image, image_without_object, mask, *, object_alone=None, empty_scene=None, threshold: int = 8,
                     erode_pixels: int = 1, min_interior_pixels: int = 50) -> dict:
    """Image-based check: which silhouette pixels actually show the object, and is the rest hidden by the scene?

    ``image`` and ``image_without_object`` are two renders from the same camera pose, with the object
    shown and hidden. A silhouette pixel that changes shows the object. A pixel that does not change is
    either hidden by something in front of it (table, robot) or belongs to a part of the asset that does
    not render from this side or looks like the background.

    To tell these apart, ``object_alone`` and ``empty_scene`` are the same two renders with the table,
    the robot mount and the robot hidden. The pixels that change between them are the pixels where the
    object is visible when nothing can obstruct it. ``unobstructed_fraction`` is the share of those
    pixels that also show the object in the full scene; it is the quantity the pass criterion uses.

    Fractions are measured on the silhouette interior (the mask eroded by ``erode_pixels``), because the
    rasterized outline is about one pixel wider than the rendered object. If the interior is smaller
    than ``min_interior_pixels`` the whole mask is used.
    """
    def changed_pixels(first, second):
        return np.abs(np.asarray(first, dtype=np.int16) - np.asarray(second, dtype=np.int16)).max(axis=2) > threshold

    changed = changed_pixels(image, image_without_object)
    mask = np.asarray(mask, dtype=bool)
    interior = erode_mask(mask, erode_pixels) if erode_pixels > 0 else mask
    region, used = (interior, "eroded") if int(interior.sum()) >= min_interior_pixels else (mask, "full")
    inside = int(region.sum())
    out = {
        "method": "image-based (renders with and without the object, compared inside the projected silhouette)",
        "difference_threshold": int(threshold),
        "silhouette_region": used, "erode_pixels": int(erode_pixels),
        "silhouette_pixels": int(mask.sum()), "region_pixels": inside,
        "visible_region_pixels": int((changed & region).sum()),
        "image_visible_fraction": float((changed & region).sum() / inside) if inside else 0.0,
        "changed_fraction_outside_silhouette": float((changed & ~mask).sum() / max(int((~mask).sum()), 1)),
        "object_pixel_fraction_of_image": float((changed & mask).sum() / mask.size),
        "object_alone_reference": object_alone is not None and empty_scene is not None,
        "object_alone_visible_fraction": None, "object_alone_visible_pixels": None, "unobstructed_fraction": None,
    }
    if out["object_alone_reference"]:
        alone = changed_pixels(object_alone, empty_scene) & region
        count = int(alone.sum())
        out.update(object_alone_visible_pixels=count,
                   object_alone_visible_fraction=float(count / inside) if inside else 0.0,
                   unobstructed_fraction=float((alone & changed).sum() / count) if count else 0.0)
    return out


def judge_visibility(geometric: dict | None, silhouette: dict | None, image: dict | None, *,
                     min_silhouette_fraction_in_image: float, min_image_visible_fraction: float) -> dict:
    """Combine the separate checks into one status: ``passed``, ``failed`` or ``not_verified``."""
    if geometric is None:
        return {"status": NOT_VERIFIED, "geometric_fov_passed": None, "image_based_passed": None, "reasons": ["no capture"]}
    reasons = []
    if not geometric["object_center_in_fov"]:
        reasons.append("object center outside the field of view")
    fov_ok = geometric["object_center_in_fov"]
    if silhouette is not None and silhouette["silhouette_fraction_in_image"] < min_silhouette_fraction_in_image:
        reasons.append(f"only {silhouette['silhouette_fraction_in_image']:.2f} of the silhouette is inside the image")
        fov_ok = False
    image_ok = None
    if image is not None:
        # With the object-alone reference the criterion is obstruction by the scene; without it, plain visibility.
        referenced = image.get("unobstructed_fraction") is not None
        value = image["unobstructed_fraction"] if referenced else image["image_visible_fraction"]
        image_ok = value >= min_image_visible_fraction
        if not image_ok:
            reasons.append(f"only {value:.2f} of the object pixels " + ("that are visible with the object alone show the object "
                           "in the full scene" if referenced else "of the in-image silhouette show the object"))
    if reasons:
        status = "failed"
    elif silhouette is None or image is None:
        status = NOT_VERIFIED
        reasons.append("image-based check not performed")
    else:
        status = "passed"
    return {"status": status, "geometric_fov_passed": bool(fov_ok), "image_based_passed": image_ok, "reasons": reasons}


# --------------------------------------------------------------------------- classification and aggregation

def classify_configuration(support: dict, views: dict | None, transitions: Sequence[dict], visibility: dict | None) -> dict:
    """Feasibility class of one environment-object configuration.

    * ``object_support_failure``: the tabletop cannot support the object as placed (no motion evaluation);
    * ``partially_feasible``: a view has no valid configuration, fails its visibility check, or a
      directed transition cannot be planned;
    * ``execution_failure``: every view and plan is valid, but an executed transition failed;
    * ``not_verified``: nothing failed, but a required simulator execution or visibility check was not
      performed or its log is incomplete;
    * ``fully_feasible``: everything was performed and passed.
    """
    if not support["supported"]:
        return {"category": "object_support_failure", "reasons": [f"support checks failed: {support['failed_checks']}"]}
    reasons = []
    bad_views = [v for v in VIEW_IDS if not views[v]["feasible"]]
    if bad_views:
        reasons.append(f"views without a valid configuration: {bad_views}")
    visibility = visibility or {}
    bad_visibility = [v for v in VIEW_IDS if visibility.get(v, {}).get("status") == "failed"]
    if bad_visibility:
        reasons.append(f"views failing the visibility check: {bad_visibility}")
    by_pair = {(t["source"], t["target"]): t for t in transitions}
    missing = [f"{a}->{b}" for a, b in PAIRS if (a, b) not in by_pair]
    unplanned = [f"{a}->{b}" for (a, b), t in by_pair.items() if t["stage_reached"] in ("view", "planning")]
    if unplanned:
        reasons.append(f"{len(unplanned)} directed transition(s) without a valid plan")
    if reasons:
        return {"category": "partially_feasible", "reasons": reasons}
    failed_execution = [f"{a}->{b}" for (a, b), t in by_pair.items() if t["execution_started"] and not t["success"]]
    if failed_execution:
        return {"category": "execution_failure", "reasons": [f"executed transitions that failed: {failed_execution}"]}
    unverified = []
    if missing:
        unverified.append(f"{len(missing)} directed transition(s) not evaluated")
    not_executed = [f"{a}->{b}" for (a, b), t in by_pair.items() if not t["execution_started"]]
    if not_executed:
        unverified.append(f"{len(not_executed)} planned transition(s) not executed in the simulator")
    unlogged = [f"{a}->{b}" for (a, b), t in by_pair.items() if t["execution_started"] and not t.get("executed_log_verified", False)]
    if unlogged:
        unverified.append(f"{len(unlogged)} executed transition(s) without a verified measured trajectory")
    unchecked = [v for v in VIEW_IDS if visibility.get(v, {}).get("status") != "passed"]
    if unchecked:
        unverified.append(f"visibility not verified for views: {unchecked}")
    if unverified:
        return {"category": NOT_VERIFIED, "reasons": unverified}
    return {"category": "fully_feasible", "reasons": []}


def _stats(values) -> dict:
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max())}


def summarize_environment(pairs: Sequence[dict]) -> dict:
    """Aggregate one environment over its object configurations. Every attempted configuration is counted.

    Rates state their denominator. Motion rates are conditional on a supported object; the excluded
    configurations stay in ``objects`` and in the category counts.
    """
    objects = len(pairs)
    supported = [p for p in pairs if p["support"]["supported"]]
    views = [v for p in supported for v in p["views"].values()]
    transitions = [t for p in supported for t in p["transitions"]]
    planned = [t for t in transitions if t["plan_valid"]]
    executed = [t for t in transitions if t["execution_started"]]
    succeeded = [t for t in executed if t["success"]]
    visibility = [v for p in supported for v in (p.get("visibility") or {}).values()]
    checked = [v for v in visibility if v["status"] != NOT_VERIFIED]
    captures = [c for p in supported for c in p.get("captures", [])]
    failures: dict[str, int] = {}
    for p in pairs:
        for failure in p["failures"]:
            failures[failure["failure_type"]] = failures.get(failure["failure_type"], 0) + 1
    categories = {c: sum(p["classification"]["category"] == c for p in pairs) for c in CATEGORIES}

    def rate(count, total):
        return {"count": int(count), "of": int(total), "rate": float(count / total) if total else None}

    return {
        "objects": objects,
        "categories": categories,
        "object_support": rate(len(supported), objects),
        "view_ik": rate(sum(v["ik_success"] for v in views), len(views)),
        "view_feasible": rate(sum(v["feasible"] for v in views), len(views)),
        "full_six_view": rate(sum(all(v["feasible"] for v in p["views"].values()) for p in supported), len(supported)),
        "transition_planning": rate(len(planned), len(transitions)),
        "transition_execution_of_attempted": rate(len(succeeded), len(executed)),
        "transition_execution_of_all": rate(len(succeeded), len(transitions)),
        "transitions_not_executed_but_planned": len(planned) - len(executed),
        "physx_contacts": int(sum(t.get("physx_contacts") or 0 for t in executed)),
        "executed_sphere_model_collisions": int(sum((t.get("executed_min_world_clearance_m") is not None
                                                     and (t["executed_min_world_clearance_m"] < 0.0
                                                          or t["executed_min_self_clearance_m"] < 0.0)) for t in executed)),
        "planned_min_world_clearance_m": _stats([t.get("planned_min_world_clearance_m") for t in planned]),
        "planned_min_self_clearance_m": _stats([t.get("planned_min_self_clearance_m") for t in planned]),
        "executed_min_world_clearance_m": _stats([t.get("executed_min_world_clearance_m") for t in executed]),
        "executed_min_self_clearance_m": _stats([t.get("executed_min_self_clearance_m") for t in executed]),
        "joint_path_length_rad": _stats([t.get("joint_path_length_rad") for t in planned]),
        "planned_duration_s": _stats([t.get("planned_duration_s") for t in planned]),
        "executed_duration_s": _stats([t.get("executed_duration_s") for t in succeeded]),
        "executed_joint_path_length_rad": _stats([t.get("executed_joint_path_length_rad") for t in succeeded]),
        "max_tracking_error_rad": _stats([t.get("max_tracking_error_rad") for t in executed]),
        "plan_methods": {m: sum(t.get("plan_method") == m for t in planned) for m in ("direct", "rrt_connect")},
        "visibility": rate(sum(v["status"] == "passed" for v in checked), len(checked)),
        "visibility_not_verified": len(visibility) - len(checked),
        "capture_position_error_m": _stats([c.get("camera_position_error_m") for c in captures]),
        "capture_orientation_error_deg": _stats([c.get("camera_orientation_error_deg") for c in captures]),
        "failures_by_type": failures,
    }


def transition_matrix(transitions: Sequence[dict], value) -> np.ndarray:
    """6x6 matrix (source row, target column) of ``value(list of that pair's transitions)``; NaN on the diagonal."""
    index = {v: i for i, v in enumerate(VIEW_IDS)}
    out = np.full((len(VIEW_IDS), len(VIEW_IDS)), np.nan)
    for a, b in PAIRS:
        group = [t for t in transitions if t["source"] == a and t["target"] == b]
        result = value(group) if group else None
        if result is not None:
            out[index[a], index[b]] = result
    return out


__all__ = [
    "CATEGORIES", "FAILURE_TYPES", "NOT_VERIFIED", "PAIRS", "Phase3Config", "RecordingRobot", "TabletopEnvironment",
    "classify_configuration", "convex_hull_2d", "erode_mask", "evaluate_views", "execute_transition", "fan_triangles", "file_sha256",
    "geometric_visibility", "geometry_consistency", "image_visibility", "judge_visibility", "load_phase3_config",
    "path_metrics", "plan_transition", "point_in_convex_polygon", "read_trajectory", "silhouette_masks",
    "summarize_environment", "support_report", "table_box_bounds", "transition_log_status", "transition_matrix",
    "transition_name", "write_executed_trajectory", "write_json", "write_planned_trajectory",
]
