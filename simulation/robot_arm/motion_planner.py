"""Collision-aware joint-space planning, execution and motion-cost logging (CPU core).

Collision model
---------------
The robot is a set of spheres attached to its links (the cuMotion Franka spheres,
``configs/r2_panda_collision_spheres.yaml``, plus the eye-in-hand camera body). The
scene is a set of boxes, vertical cylinders and the floor half-space. A
configuration is valid when it is inside the joint limits, every robot sphere keeps
``world_margin_m`` from every obstacle and every non-ignored sphere pair keeps
``self_margin_m``. A path is valid when every configuration sampled at
``resolution_rad`` (max-norm joint step) along it is valid.

Planner
-------
1. Straight joint-space segment if it is valid.
2. Otherwise bidirectional RRT-Connect (seeded, deterministic) followed by random
   shortcutting. Both stages use the same edge checker, so the returned path is
   always re-validated at the sampling resolution.
3. Time parameterization: rest-to-rest, joint-synchronized trapezoidal profile per
   segment within scaled velocity/acceleration limits.

Execution and logging are written against a small duck-typed robot interface so the
same code drives the Isaac Sim articulation (``panda_env``) and the CPU test double.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from simulation.camera_views import VIEW_IDS
from simulation.robot_arm.camera_pose import make_transform, rotation_distance_deg
from simulation.robot_arm.kinematics import PandaKinematics


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPHERE_CONFIG = ROOT / "configs" / "r2_panda_collision_spheres.yaml"


# --------------------------------------------------------------------------- scene obstacles

@dataclass(frozen=True)
class BoxObstacle:
    name: str
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    yaw_rad: float = 0.0

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        local = (np.asarray(points) - np.asarray(self.center)) @ rotation
        q = np.abs(local) - np.asarray(self.half_extents)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside


@dataclass(frozen=True)
class CylinderObstacle:
    """Vertical cylinder from ``base_center`` (bottom face center) up by ``height``."""

    name: str
    base_center: tuple[float, float, float]
    radius: float
    height: float

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points)
        x, y, z = self.base_center
        radial = np.hypot(points[..., 0] - x, points[..., 1] - y) - self.radius
        axial = np.abs(points[..., 2] - (z + self.height / 2.0)) - self.height / 2.0
        q = np.stack((radial, axial), axis=-1)
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)


@dataclass(frozen=True)
class FloorObstacle:
    name: str = "floor"
    height: float = 0.0

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points)[..., 2] - self.height


Obstacle = BoxObstacle | CylinderObstacle | FloorObstacle


def obstacle_to_dict(obstacle: Obstacle) -> dict:
    return {"type": type(obstacle).__name__, **asdict(obstacle)}


# --------------------------------------------------------------------------- sphere model

def load_sphere_config(path: Path | str = DEFAULT_SPHERE_CONFIG) -> dict:
    import yaml

    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass
class SphereSet:
    frames: list[str]
    centers: np.ndarray   # (N, 3) in link frames
    radii: np.ndarray     # (N,)


def _spheres(groups: Iterable[dict]) -> SphereSet:
    frames, centers, radii = [], [], []
    for group in groups:
        for frame, spheres in (group or {}).items():
            for sphere in spheres:
                frames.append(frame)
                centers.append(sphere["center"])
                radii.append(sphere["radius"])
    return SphereSet(frames, np.asarray(centers, dtype=float).reshape(-1, 3), np.asarray(radii, dtype=float))


@dataclass
class CollisionReport:
    collision_free: bool
    within_limits: bool
    min_world_clearance_m: float
    min_self_clearance_m: float
    closest_obstacle: str
    closest_robot_frame: str
    world_collisions: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.collision_free and self.within_limits

    def as_dict(self) -> dict:
        return asdict(self) | {"valid": self.valid}


class CollisionChecker:
    """Sphere-based world and self collision checks for the Panda."""

    def __init__(
        self,
        kinematics: PandaKinematics,
        obstacles: Sequence[Obstacle],
        *,
        sphere_config: dict | None = None,
        world_margin_m: float = 0.01,
        self_margin_m: float = 0.0,
    ) -> None:
        config = sphere_config or load_sphere_config()
        self.kinematics = kinematics
        self.obstacles = list(obstacles)
        self.world_margin_m = float(world_margin_m)
        self.self_margin_m = float(self_margin_m)
        self.world_spheres = _spheres((config["robot_spheres"], config.get("camera_spheres")))
        self.self_spheres = _spheres((config["robot_spheres"], config.get("camera_spheres"), config.get("self_only_spheres")))
        ignore = {frozenset((a, b)) for a, others in (config.get("self_collision_ignore") or {}).items() for b in others}
        frames = self.self_spheres.frames
        pairs = [(i, j) for i in range(len(frames)) for j in range(i + 1, len(frames))
                 if frames[i] != frames[j] and frozenset((frames[i], frames[j])) not in ignore]
        self._pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        self.checks = 0

    # -- sphere positions
    @staticmethod
    def _transform(frames: dict, spheres: SphereSet) -> np.ndarray:
        out = np.empty_like(spheres.centers)
        for frame in set(spheres.frames):
            index = [i for i, f in enumerate(spheres.frames) if f == frame]
            pose = frames[frame]
            out[index] = spheres.centers[index] @ pose[:3, :3].T + pose[:3, 3]
        return out

    def sphere_positions(self, q) -> np.ndarray:
        return self._transform(self.kinematics.link_frames(q), self.world_spheres)

    # -- checks
    def check(self, q) -> CollisionReport:
        self.checks += 1
        q = np.asarray(q, dtype=float)
        frames = self.kinematics.link_frames(q)
        world = self._transform(frames, self.world_spheres)
        best = (math.inf, "", "")
        collisions = []
        for obstacle in self.obstacles:
            clearance = obstacle.signed_distance(world) - self.world_spheres.radii
            index = int(np.argmin(clearance))
            if clearance[index] < best[0]:
                best = (float(clearance[index]), obstacle.name, self.world_spheres.frames[index])
            if clearance[index] < self.world_margin_m:
                collisions.append(obstacle.name)
        selfs = self._transform(frames, self.self_spheres)
        if len(self._pairs):
            a, b = self._pairs[:, 0], self._pairs[:, 1]
            gaps = np.linalg.norm(selfs[a] - selfs[b], axis=1) - self.self_spheres.radii[a] - self.self_spheres.radii[b]
            min_self = float(gaps.min())
        else:
            min_self = math.inf
        free = not collisions and min_self >= self.self_margin_m
        return CollisionReport(free, self.kinematics.within_limits(q), best[0], min_self, best[1], best[2], collisions)

    def is_valid(self, q) -> bool:
        return self.check(q).valid

    def interpolate(self, q_a, q_b, resolution_rad: float) -> np.ndarray:
        q_a, q_b = np.asarray(q_a, dtype=float), np.asarray(q_b, dtype=float)
        steps = max(1, int(math.ceil(np.max(np.abs(q_b - q_a)) / resolution_rad)))
        return q_a + np.linspace(0.0, 1.0, steps + 1)[:, None] * (q_b - q_a)

    def edge_valid(self, q_a, q_b, resolution_rad: float) -> bool:
        samples = self.interpolate(q_a, q_b, resolution_rad)
        # Check the midpoint-first ordering for an early exit on long edges.
        order = np.argsort(np.abs(np.arange(len(samples)) - len(samples) / 2.0))
        return all(self.is_valid(samples[i]) for i in order)

    def path_report(self, path: Sequence, resolution_rad: float) -> dict:
        """Dense check of a whole path; reports the first invalid sample if any."""
        samples = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            samples.extend(self.interpolate(a, b, resolution_rad)[1:])
        min_world, min_self, first_bad = math.inf, math.inf, None
        for index, q in enumerate(samples):
            report = self.check(q)
            min_world = min(min_world, report.min_world_clearance_m)
            min_self = min(min_self, report.min_self_clearance_m)
            if not report.valid and first_bad is None:
                first_bad = {"sample": index, **report.as_dict()}
        return {"samples": len(samples), "collision_free": first_bad is None, "min_world_clearance_m": min_world,
                "min_self_clearance_m": min_self, "first_invalid": first_bad}


# --------------------------------------------------------------------------- planning

@dataclass
class PlannerSettings:
    resolution_rad: float = 0.02
    rrt_step_rad: float = 0.35
    rrt_max_iterations: int = 6000
    rrt_goal_bias: float = 0.1
    shortcut_iterations: int = 150
    max_planning_time_s: float = 60.0
    rng_seed: int = 0
    velocity_scale: float = 0.5
    acceleration_scale: float = 0.3
    sample_dt_s: float = 1.0 / 60.0


@dataclass
class PlanResult:
    success: bool
    path: list[np.ndarray]
    method: str
    planning_time_s: float
    iterations: int
    message: str = ""
    collision_checks: int = 0


class MotionPlanner:
    def __init__(self, checker: CollisionChecker, settings: PlannerSettings | None = None) -> None:
        self.checker = checker
        self.settings = settings or PlannerSettings()
        self.kinematics = checker.kinematics

    def plan(self, q_start, q_goal) -> PlanResult:
        settings = self.settings
        start_time = time.perf_counter()
        checks_before = self.checker.checks
        q_start, q_goal = np.asarray(q_start, dtype=float), np.asarray(q_goal, dtype=float)
        for label, q in (("start", q_start), ("goal", q_goal)):
            report = self.checker.check(q)
            if not report.valid:
                return PlanResult(False, [], "none", time.perf_counter() - start_time, 0,
                                  f"{label} configuration invalid: {report.as_dict()}", self.checker.checks - checks_before)
        if self.checker.edge_valid(q_start, q_goal, settings.resolution_rad):
            return PlanResult(True, [q_start, q_goal], "direct", time.perf_counter() - start_time, 0, "straight joint-space segment",
                              self.checker.checks - checks_before)
        rng = np.random.default_rng(settings.rng_seed)
        path, iterations = self._rrt_connect(q_start, q_goal, rng, start_time)
        if path is None:
            return PlanResult(False, [], "rrt_connect", time.perf_counter() - start_time, iterations,
                              "RRT-Connect found no path within its budget", self.checker.checks - checks_before)
        path = self.shortcut(path, rng)
        return PlanResult(True, path, "rrt_connect", time.perf_counter() - start_time, iterations,
                          f"{len(path)} waypoints after shortcutting", self.checker.checks - checks_before)

    def _steer(self, q_from, q_to):
        delta = q_to - q_from
        distance = np.linalg.norm(delta)
        if distance <= self.settings.rrt_step_rad:
            return q_to.copy()
        return q_from + delta * (self.settings.rrt_step_rad / distance)

    def _extend(self, nodes, parents, q_target):
        index = int(np.argmin(np.linalg.norm(np.asarray(nodes) - q_target, axis=1)))
        q_new = self._steer(nodes[index], q_target)
        if not self.checker.edge_valid(nodes[index], q_new, self.settings.resolution_rad):
            return None
        nodes.append(q_new)
        parents.append(index)
        return len(nodes) - 1

    def _connect(self, nodes, parents, q_target):
        last = None
        while True:
            new = self._extend(nodes, parents, q_target)
            if new is None:
                return last, False
            last = new
            if np.allclose(nodes[new], q_target, atol=1e-9):
                return last, True

    @staticmethod
    def _trace(nodes, parents, index):
        path = []
        while index != -1:
            path.append(nodes[index])
            index = parents[index]
        return path

    def _rrt_connect(self, q_start, q_goal, rng, start_time):
        lower, upper = self.kinematics.lower, self.kinematics.upper
        trees = [([q_start], [-1]), ([q_goal], [-1])]
        for iteration in range(1, self.settings.rrt_max_iterations + 1):
            if time.perf_counter() - start_time > self.settings.max_planning_time_s:
                return None, iteration
            grow, other = trees[(iteration + 1) % 2], trees[iteration % 2]
            q_rand = other[0][0] if rng.random() < self.settings.rrt_goal_bias else rng.uniform(lower, upper)
            new = self._extend(grow[0], grow[1], q_rand)
            if new is None:
                continue
            last, reached = self._connect(other[0], other[1], grow[0][new])
            if reached:
                a = self._trace(grow[0], grow[1], new)[::-1]
                b = self._trace(other[0], other[1], last)
                path = a + b[1:]
                if not np.allclose(path[0], q_start):
                    path = path[::-1]
                return path, iteration
        return None, self.settings.rrt_max_iterations

    def shortcut(self, path: list[np.ndarray], rng) -> list[np.ndarray]:
        path = [np.asarray(q, dtype=float) for q in path]
        for _ in range(self.settings.shortcut_iterations):
            if len(path) <= 2:
                break
            i, j = sorted(rng.choice(len(path), size=2, replace=False))
            if j - i < 2:
                continue
            if self.checker.edge_valid(path[i], path[j], self.settings.resolution_rad):
                path = path[: i + 1] + path[j:]
        return path

    # ---------------------------------------------------------------- timing

    def time_parameterize(self, path: Sequence) -> "Trajectory":
        """Rest-to-rest synchronized trapezoidal profile per segment, sampled at ``sample_dt_s``."""
        velocity = self.kinematics.velocity_limits * self.settings.velocity_scale
        acceleration = self.kinematics.acceleration_limits * self.settings.acceleration_scale
        times, positions, t0 = [0.0], [np.asarray(path[0], dtype=float)], 0.0
        for q_a, q_b in zip(path[:-1], path[1:]):
            q_a, q_b = np.asarray(q_a, dtype=float), np.asarray(q_b, dtype=float)
            duration = segment_duration(q_b - q_a, velocity, acceleration)
            if duration <= 0.0:
                continue
            count = max(1, int(math.ceil(duration / self.settings.sample_dt_s)))
            for k in range(1, count + 1):
                t = duration * k / count
                times.append(t0 + t)
                positions.append(q_a + (q_b - q_a) * trapezoid_fraction(t, duration))
            t0 += duration
        return Trajectory(np.asarray(times), np.asarray(positions), [np.asarray(q) for q in path])


def segment_duration(delta: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray,
                     ramp_fraction: float = 0.25) -> float:
    """Shortest duration of the shared trapezoid ``trapezoid_fraction`` that keeps every joint within limits.

    With ramp share r the peak speed of joint j is |d_j| / ((1 - r) T) and its
    acceleration is that peak / (r T), which gives the two lower bounds below.
    """
    r = ramp_fraction
    distance = np.abs(np.asarray(delta, dtype=float))
    by_velocity = distance / ((1.0 - r) * np.asarray(velocity))
    by_acceleration = np.sqrt(distance / (r * (1.0 - r) * np.asarray(acceleration)))
    return float(max(by_velocity.max(initial=0.0), by_acceleration.max(initial=0.0)))


def trapezoid_fraction(t: float, duration: float, ramp_fraction: float = 0.25) -> float:
    """Normalized path parameter s(t) in [0, 1] of a symmetric trapezoid with fixed ramp share."""
    if duration <= 0.0:
        return 1.0
    tau = min(max(t / duration, 0.0), 1.0)
    r = ramp_fraction
    peak = 1.0 / (1.0 - r)
    if tau < r:
        return 0.5 * peak / r * tau * tau
    if tau <= 1.0 - r:
        return 0.5 * peak * r + peak * (tau - r)
    return 1.0 - 0.5 * peak / r * (1.0 - tau) ** 2


@dataclass
class Trajectory:
    times: np.ndarray       # (T,)
    positions: np.ndarray   # (T, 7)
    waypoints: list[np.ndarray]

    @property
    def duration_s(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    def velocity_at(self, t: float) -> np.ndarray:
        """Finite-difference joint velocity of the sampled trajectory (zero outside it)."""
        index = int(np.searchsorted(self.times, t))
        if index <= 0 or index >= len(self.times):
            return np.zeros(self.positions.shape[1])
        return (self.positions[index] - self.positions[index - 1]) / (self.times[index] - self.times[index - 1])

    def position_at(self, t: float) -> np.ndarray:
        index = int(np.searchsorted(self.times, t))
        if index <= 0:
            return self.positions[0]
        if index >= len(self.times):
            return self.positions[-1]
        t0, t1 = self.times[index - 1], self.times[index]
        w = (t - t0) / (t1 - t0)
        return (1 - w) * self.positions[index - 1] + w * self.positions[index]


# --------------------------------------------------------------------------- motion cost

def motion_metrics(kinematics: PandaKinematics, positions: np.ndarray, times: np.ndarray | None = None) -> dict:
    """Path-length style costs of a dense joint trajectory."""
    positions = np.asarray(positions, dtype=float)
    deltas = np.diff(positions, axis=0)
    hands, cameras = [], []
    for q in positions:
        frames = kinematics.link_frames(q)
        hands.append(frames["panda_hand"])
        cameras.append(frames["camera"])
    hand_xyz = np.array([h[:3, 3] for h in hands])
    camera_xyz = np.array([c[:3, 3] for c in cameras])
    rotation = sum(rotation_distance_deg(a[:3, :3], b[:3, :3]) for a, b in zip(cameras[:-1], cameras[1:]))
    return {
        "joint_path_length_rad": float(np.linalg.norm(deltas, axis=1).sum()),
        "joint_abs_travel_rad": float(np.abs(deltas).sum()),
        "max_joint_displacement_rad": float(np.max(np.abs(positions[-1] - positions[0]))) if len(positions) else 0.0,
        "hand_path_length_m": float(np.linalg.norm(np.diff(hand_xyz, axis=0), axis=1).sum()),
        "camera_path_length_m": float(np.linalg.norm(np.diff(camera_xyz, axis=0), axis=1).sum()),
        "camera_rotation_deg": float(rotation),
        "camera_straight_line_m": float(np.linalg.norm(camera_xyz[-1] - camera_xyz[0])),
        "duration_s": float(times[-1] - times[0]) if times is not None and len(times) else float("nan"),
    }


# --------------------------------------------------------------------------- execution

class RobotInterface(Protocol):
    physics_dt: float

    def get_joint_positions(self) -> np.ndarray: ...

    def set_joint_position_targets(self, q: np.ndarray, qd: np.ndarray | None = None) -> None: ...

    def step(self) -> None: ...


@dataclass
class ExecutionResult:
    times: np.ndarray
    commanded: np.ndarray
    measured: np.ndarray
    max_tracking_error_rad: float
    final_error_rad: float
    sim_time_s: float
    wall_time_s: float
    settle_steps: int


class TrajectoryExecutor:
    """Stream a trajectory as joint position targets, one per physics step, then settle."""

    def __init__(self, robot: RobotInterface, settle_tolerance_rad: float = 5e-4, max_settle_steps: int = 600,
                 velocity_feedforward: bool = True) -> None:
        self.robot = robot
        self.settle_tolerance_rad = settle_tolerance_rad
        self.max_settle_steps = max_settle_steps
        self.velocity_feedforward = velocity_feedforward

    def execute(self, trajectory: Trajectory) -> ExecutionResult:
        dt = float(self.robot.physics_dt)
        wall = time.perf_counter()
        steps = max(1, int(math.ceil(trajectory.duration_s / dt)))
        times, commanded, measured = [], [], []
        for k in range(1, steps + 1):
            t = min(k * dt, trajectory.duration_s)
            target = trajectory.position_at(t)
            velocity = trajectory.velocity_at(t) if self.velocity_feedforward else None
            self.robot.set_joint_position_targets(target, velocity)
            self.robot.step()
            times.append(k * dt)
            commanded.append(target)
            measured.append(np.asarray(self.robot.get_joint_positions(), dtype=float))
        goal = trajectory.positions[-1]
        settle = 0
        while settle < self.max_settle_steps and np.max(np.abs(measured[-1] - goal)) > self.settle_tolerance_rad:
            self.robot.set_joint_position_targets(goal, np.zeros_like(goal) if self.velocity_feedforward else None)
            self.robot.step()
            settle += 1
            times.append((steps + settle) * dt)
            commanded.append(goal)
            measured.append(np.asarray(self.robot.get_joint_positions(), dtype=float))
        commanded_arr, measured_arr = np.asarray(commanded), np.asarray(measured)
        return ExecutionResult(
            times=np.asarray(times),
            commanded=commanded_arr,
            measured=measured_arr,
            max_tracking_error_rad=float(np.max(np.abs(commanded_arr - measured_arr))),
            final_error_rad=float(np.max(np.abs(measured_arr[-1] - goal))),
            sim_time_s=float(times[-1]),
            wall_time_s=time.perf_counter() - wall,
            settle_steps=settle,
        )


# --------------------------------------------------------------------------- logging

class MotionCostLog:
    """Transition records -> CSV/JSON and 6x6 cost/success matrices."""

    def __init__(self, view_ids: Sequence[str] = VIEW_IDS) -> None:
        self.view_ids = tuple(view_ids)
        self.records: list[dict] = []

    def add(self, record: dict) -> None:
        if record["source"] not in self.view_ids or record["target"] not in self.view_ids:
            raise ValueError("Unknown view in record")
        self.records.append(record)

    def matrix(self, metric: str, *, only_success: bool = True) -> np.ndarray:
        index = {v: i for i, v in enumerate(self.view_ids)}
        out = np.full((len(self.view_ids), len(self.view_ids)), np.nan)
        for record in self.records:
            if only_success and not record.get("success"):
                continue
            value = record.get(metric)
            if value is not None:
                out[index[record["source"]], index[record["target"]]] = float(value)
        return out

    def success_matrix(self, key: str = "success") -> np.ndarray:
        index = {v: i for i, v in enumerate(self.view_ids)}
        out = np.full((len(self.view_ids), len(self.view_ids)), -1, dtype=int)
        for record in self.records:
            out[index[record["source"]], index[record["target"]]] = int(bool(record.get(key)))
        return out

    def write_matrix_csv(self, path: Path, matrix: np.ndarray, fmt: str = "{:.6g}") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source\\target", *self.view_ids])
            for view, row in zip(self.view_ids, matrix):
                cells = []
                for i, value in enumerate(row):
                    if isinstance(value, (int, np.integer)):
                        cells.append("" if value < 0 else str(int(value)))
                    else:
                        cells.append("" if not np.isfinite(value) else fmt.format(float(value)))
                writer.writerow([view, *cells])

    def write_records_csv(self, path: Path, columns: Sequence[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for record in self.records:
                writer.writerow({k: _csv_value(record.get(k)) for k in columns})

    def write_json(self, path: Path, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"view_ids": list(self.view_ids), "records": self.records, **(extra or {})}
        path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _csv_value(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple, np.ndarray)):
        return json.dumps(np.asarray(value).tolist())
    return value


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


__all__ = [
    "BoxObstacle", "CylinderObstacle", "FloorObstacle", "CollisionChecker", "CollisionReport",
    "MotionPlanner", "PlannerSettings", "PlanResult", "Trajectory", "TrajectoryExecutor", "ExecutionResult",
    "MotionCostLog", "motion_metrics", "segment_duration", "trapezoid_fraction", "make_transform",
]
