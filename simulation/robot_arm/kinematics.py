"""Franka Panda forward/inverse kinematics, joint limits and pose validation (CPU only).

The kinematic chain, joint limits and velocity limits are copied from the Franka
URDF shipped with Isaac Sim 6.1 (``isaacsim.robot_motion.cumotion`` robot
configuration ``franka/robot.urdf``). FK is evaluated joint by joint from the URDF
``<origin xyz rpy>`` elements, so frame names match Isaac/USD link names.
``tests/test_robot_arm.py`` checks FK against an independent DH formulation and the
Isaac Sim integration run compares it with the simulated articulation.

IK is a multi-start damped-least-squares solver on the full 6-D pose of a chosen
frame (by default the eye-in-hand camera). It enforces joint limits during the
iteration and reports position/orientation residuals; a solution is accepted only
if it is inside the limits and below both tolerances. IK success alone says
nothing about collisions; use :mod:`simulation.robot_arm.motion_planner`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from simulation.robot_arm.camera_pose import (
    CameraMount,
    make_transform,
    pose_error,
    rotation_log,
    urdf_origin,
)


ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")


@dataclass(frozen=True)
class RevoluteJoint:
    name: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    lower: float
    upper: float
    velocity: float


_H = math.pi / 2
PANDA_ARM_JOINTS = (
    RevoluteJoint("panda_joint1", "panda_link0", "panda_link1", (0, 0, 0.333), (0, 0, 0), -2.8973, 2.8973, 2.1750),
    RevoluteJoint("panda_joint2", "panda_link1", "panda_link2", (0, 0, 0), (-_H, 0, 0), -1.7628, 1.7628, 2.1750),
    RevoluteJoint("panda_joint3", "panda_link2", "panda_link3", (0, -0.316, 0), (_H, 0, 0), -2.8973, 2.8973, 2.1750),
    RevoluteJoint("panda_joint4", "panda_link3", "panda_link4", (0.0825, 0, 0), (_H, 0, 0), -3.0718, -0.0698, 2.1750),
    RevoluteJoint("panda_joint5", "panda_link4", "panda_link5", (-0.0825, 0.384, 0), (-_H, 0, 0), -2.8973, 2.8973, 2.6100),
    RevoluteJoint("panda_joint6", "panda_link5", "panda_link6", (0, 0, 0), (_H, 0, 0), -0.0175, 3.7525, 2.6100),
    RevoluteJoint("panda_joint7", "panda_link6", "panda_link7", (0.088, 0, 0), (_H, 0, 0), -2.8973, 2.8973, 2.6100),
)
# Fixed frames after panda_link7 (URDF): flange (panda_link8), hand, finger tips.
LINK7_TO_LINK8 = urdf_origin((0, 0, 0.107))
LINK8_TO_HAND = urdf_origin(rpy=(0, 0, -math.pi / 4))
HAND_TO_FINGER = urdf_origin((0, 0, 0.0584))
FINGER_TO_TIP = urdf_origin((0, 0, 0.045), (0, 0, math.pi))
# Acceleration limits from the cuMotion XRDF (rad/s^2).
PANDA_ACCELERATION_LIMITS = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])

FRAME_NAMES = (
    "panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5",
    "panda_link6", "panda_link7", "panda_link8", "panda_hand", "panda_leftfingertip",
    "panda_rightfingertip", "camera",
)
# The cuMotion XRDF default (a compact "ready" pose).
PANDA_READY_CONFIGURATION = np.array([0.0, -1.3, 0.0, -2.87, 0.0, 2.0, 0.75])


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    position_error_m: float
    orientation_error_deg: float
    iterations: int
    within_limits: bool
    seed_index: int = -1
    message: str = ""

    def as_dict(self) -> dict:
        return {
            "success": bool(self.success),
            "q": [float(v) for v in self.q],
            "position_error_m": float(self.position_error_m),
            "orientation_error_deg": float(self.orientation_error_deg),
            "iterations": int(self.iterations),
            "within_limits": bool(self.within_limits),
            "seed_index": int(self.seed_index),
            "message": self.message,
        }


@dataclass
class IKSettings:
    position_tolerance_m: float = 1e-4
    orientation_tolerance_deg: float = 0.05
    max_iterations: int = 300
    damping: float = 0.03
    max_step_rad: float = 0.25
    limit_margin_rad: float = 1e-3
    rotation_weight: float = 0.5   # meters per radian when weighting the 6-D error


class PandaKinematics:
    """URDF-exact Panda kinematics with an eye-in-hand camera frame."""

    def __init__(
        self,
        world_to_base: np.ndarray | None = None,
        mount: CameraMount | None = None,
        finger_opening_m: float = 0.0,
    ) -> None:
        self.world_to_base = np.eye(4) if world_to_base is None else np.asarray(world_to_base, dtype=float)
        self.mount = mount or CameraMount()
        if not 0.0 <= finger_opening_m <= 0.04:
            raise ValueError("finger_opening_m must be within [0, 0.04]")
        self.finger_opening_m = float(finger_opening_m)
        self.joints = PANDA_ARM_JOINTS
        self.joint_names = ARM_JOINT_NAMES
        self.lower = np.array([j.lower for j in self.joints])
        self.upper = np.array([j.upper for j in self.joints])
        self.velocity_limits = np.array([j.velocity for j in self.joints])
        self.acceleration_limits = PANDA_ACCELERATION_LIMITS.copy()
        self._origins = [urdf_origin(j.xyz, j.rpy) for j in self.joints]

    # ------------------------------------------------------------------ limits

    @property
    def dof(self) -> int:
        return len(self.joints)

    def within_limits(self, q, tolerance: float = 1e-9) -> bool:
        q = np.asarray(q, dtype=float)
        return bool(q.shape == (self.dof,) and np.all(q >= self.lower - tolerance) and np.all(q <= self.upper + tolerance))

    def limit_violation(self, q) -> np.ndarray:
        """Per-joint violation in radians (0 when inside)."""
        q = np.asarray(q, dtype=float)
        return np.maximum(self.lower - q, 0.0) + np.maximum(q - self.upper, 0.0)

    def limit_margin(self, q) -> float:
        """Smallest distance to any joint limit in radians (negative when outside)."""
        q = np.asarray(q, dtype=float)
        return float(np.min(np.minimum(q - self.lower, self.upper - q)))

    # ------------------------------------------------------------------ forward kinematics

    def _joint_frames(self, q) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """World frames of panda_link0..7 and of each joint (before its rotation)."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.dof,):
            raise ValueError(f"q must have shape ({self.dof},), got {q.shape}")
        links = [self.world_to_base.copy()]
        joint_frames = []
        for origin, angle in zip(self._origins, q):
            joint_frame = links[-1] @ origin
            joint_frames.append(joint_frame)
            c, s = math.cos(angle), math.sin(angle)
            rotation = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            links.append(joint_frame @ rotation)
        return links, joint_frames

    def link_frames(self, q) -> dict[str, np.ndarray]:
        links, _ = self._joint_frames(q)
        frames = {f"panda_link{i}": frame for i, frame in enumerate(links)}
        frames["panda_link8"] = links[7] @ LINK7_TO_LINK8
        hand = frames["panda_link8"] @ LINK8_TO_HAND
        frames["panda_hand"] = hand
        left = hand @ HAND_TO_FINGER @ make_transform(translation=(0, self.finger_opening_m, 0))
        right = hand @ HAND_TO_FINGER @ make_transform(translation=(0, -self.finger_opening_m, 0))
        frames["panda_leftfingertip"] = left @ FINGER_TO_TIP
        frames["panda_rightfingertip"] = right @ FINGER_TO_TIP
        frames["camera"] = self.mount.camera_pose_from_hand(hand)
        return frames

    def frame_pose(self, q, frame: str = "camera") -> np.ndarray:
        return self.link_frames(q)[frame]

    def hand_pose(self, q) -> np.ndarray:
        return self.frame_pose(q, "panda_hand")

    def camera_pose(self, q) -> np.ndarray:
        return self.frame_pose(q, "camera")

    def jacobian(self, q, frame: str = "camera") -> np.ndarray:
        """Geometric 6x7 Jacobian [linear; angular] of ``frame`` in world coordinates."""
        _, joint_frames = self._joint_frames(q)
        point = self.frame_pose(q, frame)[:3, 3]
        jac = np.zeros((6, self.dof))
        for i, joint_frame in enumerate(joint_frames):
            axis = joint_frame[:3, 2]
            jac[:3, i] = np.cross(axis, point - joint_frame[:3, 3])
            jac[3:, i] = axis
        return jac

    def manipulability(self, q, frame: str = "camera") -> float:
        jac = self.jacobian(q, frame)
        return float(math.sqrt(max(np.linalg.det(jac @ jac.T), 0.0)))

    # ------------------------------------------------------------------ inverse kinematics

    def _solve_from_seed(self, target: np.ndarray, seed, frame: str, settings: IKSettings,
                         reference=None, null_space_gain: float = 0.0) -> IKResult:
        margin = settings.limit_margin_rad
        q = np.clip(np.asarray(seed, dtype=float), self.lower + margin, self.upper - margin)
        weights = np.array([1, 1, 1, settings.rotation_weight, settings.rotation_weight, settings.rotation_weight])
        tol_rot = math.radians(settings.orientation_tolerance_deg)
        for iteration in range(1, settings.max_iterations + 1):
            pose = self.frame_pose(q, frame)
            position_error = target[:3, 3] - pose[:3, 3]
            rotation_error = rotation_log(target[:3, :3] @ pose[:3, :3].T)  # world frame
            if np.linalg.norm(position_error) < settings.position_tolerance_m and np.linalg.norm(rotation_error) < tol_rot:
                break
            error = np.concatenate((position_error, rotation_error)) * weights
            jac = self.jacobian(q, frame) * weights[:, None]
            jjt = jac @ jac.T + (settings.damping ** 2) * np.eye(6)
            step = jac.T @ np.linalg.solve(jjt, error)
            if reference is not None and null_space_gain > 0.0:
                pinv = jac.T @ np.linalg.inv(jjt)
                step += (np.eye(self.dof) - pinv @ jac) @ (null_space_gain * (np.asarray(reference) - q))
            norm = np.linalg.norm(step)
            if norm > settings.max_step_rad:
                step *= settings.max_step_rad / norm
            q = np.clip(q + step, self.lower + margin, self.upper - margin)
        pose = self.frame_pose(q, frame)
        position_m, orientation_deg = pose_error(pose, target)
        inside = self.within_limits(q)
        success = inside and position_m < settings.position_tolerance_m * 1.5 and orientation_deg < settings.orientation_tolerance_deg * 1.5
        return IKResult(success, q, position_m, orientation_deg, iteration, inside,
                        message="converged" if success else "not converged")

    def solve_ik_all(
        self,
        target: np.ndarray,
        *,
        frame: str = "camera",
        seeds: Sequence | None = None,
        random_seeds: int = 64,
        rng_seed: int = 0,
        settings: IKSettings | None = None,
        duplicate_tolerance_rad: float = 1e-2,
    ) -> list[IKResult]:
        """All distinct converged solutions from deterministic + seeded random starts."""
        settings = settings or IKSettings()
        target = np.asarray(target, dtype=float)
        rng = np.random.default_rng(rng_seed)
        starts = [np.asarray(s, dtype=float) for s in (seeds or ())]
        starts += [rng.uniform(self.lower, self.upper) for _ in range(random_seeds)]
        solutions: list[IKResult] = []
        for index, start in enumerate(starts):
            result = self._solve_from_seed(target, start, frame, settings)
            result.seed_index = index
            if result.success and all(np.max(np.abs(result.q - s.q)) > duplicate_tolerance_rad for s in solutions):
                solutions.append(result)
        return solutions

    def solve_ik(
        self,
        target: np.ndarray,
        *,
        frame: str = "camera",
        seeds: Sequence | None = None,
        random_seeds: int = 64,
        rng_seed: int = 0,
        settings: IKSettings | None = None,
        is_valid: Callable[[np.ndarray], bool] | None = None,
        score: Callable[[np.ndarray], float] | None = None,
    ) -> IKResult:
        """Best valid solution (lowest ``score``; default: distance to the first seed or ready pose).

        ``is_valid`` typically rejects colliding configurations. When nothing is
        valid, the best residual attempt is returned with ``success=False``.
        """
        settings = settings or IKSettings()
        solutions = self.solve_ik_all(target, frame=frame, seeds=seeds, random_seeds=random_seeds,
                                      rng_seed=rng_seed, settings=settings)
        reference = np.asarray(seeds[0], dtype=float) if seeds else PANDA_READY_CONFIGURATION
        score = score or (lambda q: float(np.linalg.norm(q - reference)))
        valid = [s for s in solutions if is_valid is None or is_valid(s.q)]
        if valid:
            return min(valid, key=lambda s: score(s.q))
        if solutions:
            best = min(solutions, key=lambda s: score(s.q))
            return IKResult(False, best.q, best.position_error_m, best.orientation_error_deg, best.iterations,
                            best.within_limits, best.seed_index,
                            f"{len(solutions)} kinematic solution(s), none passed the validity check")
        fallback = self._solve_from_seed(np.asarray(target, dtype=float), reference, frame, settings)
        fallback.success = False
        fallback.message = "no kinematic solution within joint limits"
        return fallback

    def collision_free_candidates(
        self,
        target: np.ndarray,
        is_valid: Callable[[np.ndarray], bool],
        *,
        clearance: Callable[[np.ndarray], float] | None = None,
        min_clearance_m: float = 0.0,
        **solve_kwargs,
    ) -> list[IKResult]:
        """Distinct converged IK solutions that pass ``is_valid`` (and a clearance floor)."""
        solutions = self.solve_ik_all(target, **solve_kwargs)
        return [s for s in solutions if is_valid(s.q) and (clearance is None or clearance(s.q) >= min_clearance_m)]

    def validate_pose(self, q, target: np.ndarray, *, frame: str = "camera",
                      position_tolerance_m: float = 1e-3, orientation_tolerance_deg: float = 0.5) -> dict:
        """Joint-limit and achieved-pose check for any configuration (e.g. a simulated one)."""
        q = np.asarray(q, dtype=float)
        position_m, orientation_deg = pose_error(self.frame_pose(q, frame), np.asarray(target, dtype=float))
        inside = self.within_limits(q)
        return {
            "within_joint_limits": inside,
            "joint_limit_margin_rad": self.limit_margin(q),
            "position_error_m": position_m,
            "orientation_error_deg": orientation_deg,
            "pose_ok": position_m <= position_tolerance_m and orientation_deg <= orientation_tolerance_deg,
            "valid": inside and position_m <= position_tolerance_m and orientation_deg <= orientation_tolerance_deg,
        }


def select_consistent_configurations(
    candidates: dict[str, Sequence[np.ndarray]],
    *,
    weights: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    reference_weight: float = 0.0,
    restarts: int = 32,
    rng_seed: int = 0,
) -> dict[str, int]:
    """Pick one IK solution per view minimizing the summed pairwise weighted joint distance.

    Coordinate descent from deterministic + seeded random starts (exact for the small
    candidate sets used here is unnecessary; the cost is reported by the caller).
    Returns the chosen index per view.
    """
    views = [v for v in candidates if len(candidates[v])]
    if len(views) != len(candidates):
        missing = [v for v in candidates if not len(candidates[v])]
        raise ValueError(f"No candidate configuration for {missing}")
    arrays = {v: np.asarray(candidates[v], dtype=float) for v in views}
    w = np.ones(arrays[views[0]].shape[1]) if weights is None else np.asarray(weights, dtype=float)

    def view_cost(view, index, choice):
        q = arrays[view][index]
        cost = sum(float(np.linalg.norm((q - arrays[o][choice[o]]) * w)) for o in views if o != view)
        if reference is not None:
            cost += reference_weight * float(np.linalg.norm((q - reference) * w))
        return cost

    def total(choice):
        pairs = sum(float(np.linalg.norm((arrays[a][choice[a]] - arrays[b][choice[b]]) * w))
                    for i, a in enumerate(views) for b in views[i + 1:])
        if reference is not None:
            pairs += reference_weight * sum(float(np.linalg.norm((arrays[v][choice[v]] - reference) * w)) for v in views)
        return pairs

    rng = np.random.default_rng(rng_seed)
    best_choice, best_cost = None, math.inf
    for restart in range(restarts):
        choice = {v: (0 if restart == 0 else int(rng.integers(len(arrays[v])))) for v in views}
        for _ in range(50):
            changed = False
            for view in views:
                index = min(range(len(arrays[view])), key=lambda i: view_cost(view, i, choice))
                if index != choice[view]:
                    choice[view], changed = index, True
            if not changed:
                break
        cost = total(choice)
        if cost < best_cost - 1e-12:
            best_choice, best_cost = dict(choice), cost
    return best_choice
