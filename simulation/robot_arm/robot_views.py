"""Robot-backed named-view environment for the live recognition/policy loop (R2 Phase 2).

``RobotViewEnvironment`` exposes the interface that ``integration.live_policy`` uses on
``IsaacYcbEnvironment``: ``capture_view(view_id)``, ``actual_camera_pose``, ``radius``
and ``scene_parameters``. Instead of teleporting a free camera, ``capture_view`` moves
the Franka with a collision-checked plan from its measured joint state to the view's
joint configuration, executes it under PhysX, and renders the eye-in-hand RGB image.
Every move is logged with its robot motion cost.

Import after ``isaacsim.SimulationApp`` has started (it wraps ``PandaSixViewEnv``).
"""

from __future__ import annotations

import time

import numpy as np

from simulation.camera_views import VIEW_IDS
from simulation.robot_arm.camera_pose import USD_TO_OPTICAL, make_transform, pose_error, quat_wxyz_from_matrix
from simulation.robot_arm.kinematics import IKSettings, PandaKinematics
from simulation.robot_arm.motion_planner import (
    CollisionChecker,
    MotionPlanner,
    PlannerSettings,
    TrajectoryExecutor,
    motion_metrics,
)


class MotionError(RuntimeError):
    """A move that could not be planned or executed; ``kind`` names the failure for logs."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


class RobotViewEnvironment:
    def __init__(self, env, config, *, start_configurations: dict | None = None,
                 contact_separation_m: float | None = None) -> None:
        self.env = env
        self.config = config
        self.kinematics = PandaKinematics(world_to_base=config.world_to_base, mount=config.mount,
                                          finger_opening_m=config.finger_opening_m)
        documented = start_configurations or config.raw["views"]["start_configurations"]
        self.documented = {v: np.asarray(documented[v], dtype=float) for v in VIEW_IDS}
        self.planner_settings = PlannerSettings(**{k: v for k, v in config.planning.items()
                                                   if k in PlannerSettings.__dataclass_fields__})
        self.contact_separation_m = float(config.validation.get("physx_contact_separation_m", 0.0)
                                          if contact_separation_m is None else contact_separation_m)
        validation = config.validation
        self.position_tolerance_m = float(validation.get("final_position_tolerance_m", 0.005))
        self.orientation_tolerance_deg = float(validation.get("final_orientation_tolerance_deg", 1.0))
        self.settle_tolerance_rad = float(validation.get("settle_tolerance_rad", 2e-3))
        self.moves: list[dict] = []
        self.phase = "episode"
        self.current_view_id: str | None = None
        self.refresh_geometry()

    # ------------------------------------------------------------------ geometry
    def refresh_geometry(self) -> dict:
        """Recompute targets, obstacles and per-view joint configurations from the measured mug.

        Each view's configuration is the documented one refined by local IK on the current
        target (same arm branch). If that fails, a seeded global IK search picks the valid
        solution closest to the documented configuration.
        """
        # View geometry and the planner's mug cylinder use the yaw-0 reference box: the mug
        # rotates about its axis, and the cylinder circumscribing that box covers every yaw.
        reference = getattr(self.env, "reference_bounds", self.env.mug_bounds)
        center, radius = self.config.view_geometry(reference)
        self.center, self.radius = np.asarray(center), float(radius)
        self.targets = self.config.view_targets(center, radius)
        planning = self.config.planning
        spec = getattr(self.env, "object_spec", None)
        self.obstacles = self.config.obstacles(reference, getattr(self.env, "object_radial_extent", None) if spec else None)
        self.checker = CollisionChecker(self.kinematics, self.obstacles,
                                        world_margin_m=float(planning.get("world_margin_m", 0.02)),
                                        self_margin_m=float(planning.get("self_margin_m", 0.005)))
        self.planner = MotionPlanner(self.checker, self.planner_settings)
        settings = IKSettings()
        self.q_views, self.ik_report = {}, {}
        for view in VIEW_IDS:
            target = self.targets[view].camera_pose_optical
            seed = self.documented[view]
            result = self.kinematics.solve_ik(target, seeds=[seed], random_seeds=0, settings=settings,
                                              is_valid=self.checker.is_valid)
            source = "local refinement of the documented configuration"
            if not result.success:
                result = self.kinematics.solve_ik(target, seeds=[seed], random_seeds=96, rng_seed=0, settings=settings,
                                                  is_valid=self.checker.is_valid,
                                                  score=lambda q, s=seed: float(np.linalg.norm(q - s)))
                source = "global IK fallback (closest valid solution to the documented configuration)"
            if not result.success:
                raise RuntimeError(f"No collision-free IK for {view} at mug yaw {getattr(self.env, 'mug_yaw_deg', 0.0)}")
            report = self.checker.check(result.q)
            self.q_views[view] = result.q
            self.ik_report[view] = {"source": source, "position_error_m": result.position_error_m,
                                    "orientation_error_deg": result.orientation_error_deg,
                                    "change_from_documented_rad": float(np.max(np.abs(result.q - seed))),
                                    "min_world_clearance_m": report.min_world_clearance_m}
        return self.ik_report

    def set_mug_yaw(self, yaw_deg: float) -> dict:
        """Rotate the mug (arm parked at FRONT, away from it) and recompute the view configurations."""
        if self.current_view_id not in (None, "FRONT"):
            phase, self.phase = self.phase, "reposition"
            self.move_to("FRONT")
            self.phase = phase
        self.env.set_mug_yaw(yaw_deg)
        return self.refresh_geometry()

    # ------------------------------------------------------------------ motion
    def move_to(self, view_id: str) -> dict:
        if view_id not in VIEW_IDS:
            raise ValueError(f"Unknown view: {view_id}")
        q_start = self.env.get_joint_positions()
        q_goal = self.q_views[view_id]
        record = {"phase": self.phase, "source": self.current_view_id, "target": view_id,
                  "mug_yaw_deg": float(getattr(self.env, "mug_yaw_deg", 0.0))}
        failures: list[str] = []
        if np.max(np.abs(q_start - q_goal)) < 1e-3:
            record.update(moved=False, plan_method="none", joint_path_length_rad=0.0, camera_path_length_m=0.0,
                          planned_duration_s=0.0, sim_execution_time_s=0.0, physx_robot_scene_contacts=0,
                          planning_wall_s=0.0, execution_wall_s=0.0)
        else:
            wall = time.perf_counter()
            plan = self.planner.plan(q_start, q_goal)
            if not plan.success:
                # Nothing was executed: the arm is still at its previous configuration.
                raise MotionError(f"Planning {self.current_view_id} -> {view_id} failed: {plan.message}", "planning_failed")
            trajectory = self.planner.time_parameterize(plan.path)
            dense = self.checker.path_report(plan.path, self.planner_settings.resolution_rad)
            record["planning_wall_s"] = time.perf_counter() - wall   # plan + timing + dense re-check
            if not dense["collision_free"]:
                raise MotionError(f"Planned path {self.current_view_id} -> {view_id} failed the dense collision re-check",
                                  "planned_path_in_collision")
            self.env.start_contact_monitor()
            try:
                execution = TrajectoryExecutor(self.env).execute(trajectory)
            except Exception as error:
                # The arm stopped somewhere along the path: its view is unknown until it is re-positioned.
                self.env.stop_contact_monitor()
                self.current_view_id = None
                raise MotionError(f"Execution {record['source']} -> {view_id} raised {type(error).__name__}: {error}",
                                  "execution_error") from error
            record["execution_wall_s"] = execution.wall_time_s
            contacts = [c for c in self.env.stop_contact_monitor() if c["min_separation_m"] <= self.contact_separation_m]
            metrics = motion_metrics(self.kinematics, trajectory.positions, trajectory.times)
            record.update(moved=True, plan_method=plan.method, n_waypoints=len(plan.path),
                          planned_collision_free=dense["collision_free"],
                          planned_min_world_clearance_m=dense["min_world_clearance_m"],
                          joint_path_length_rad=metrics["joint_path_length_rad"],
                          camera_path_length_m=metrics["camera_path_length_m"],
                          camera_straight_line_m=metrics["camera_straight_line_m"],
                          planned_duration_s=metrics["duration_s"], sim_execution_time_s=execution.sim_time_s,
                          sim_max_tracking_error_rad=execution.max_tracking_error_rad,
                          sim_final_joint_error_rad=execution.final_error_rad,
                          physx_robot_scene_contacts=len(contacts))
            # Sphere-model check of the path the arm actually followed (at most ~150 measured samples).
            # Clearance below zero means the model intersects an obstacle or itself; the planning margin
            # is not required here because tracking error legitimately uses part of it.
            started = time.perf_counter()
            measured = execution.measured[:: max(1, len(execution.measured) // 150)]
            reports = [self.checker.check(q) for q in measured]
            record["executed_min_world_clearance_m"] = float(min(r.min_world_clearance_m for r in reports))
            record["executed_min_self_clearance_m"] = float(min(r.min_self_clearance_m for r in reports))
            record["executed_check_wall_s"] = time.perf_counter() - started
            if record["executed_min_world_clearance_m"] < 0.0 or record["executed_min_self_clearance_m"] < 0.0:
                failures.append("executed_path_in_collision")
            if contacts:
                failures.append("physx_contact")
            if execution.final_error_rad > self.settle_tolerance_rad:
                failures.append("did_not_settle")
        q_final = self.env.get_joint_positions()
        position, orientation = pose_error(self.kinematics.camera_pose(q_final), self.targets[view_id].camera_pose_optical)
        within_limits = self.kinematics.within_limits(q_final, tolerance=1e-3)
        if not within_limits:
            failures.append("joint_limit")
        if position > self.position_tolerance_m or orientation > self.orientation_tolerance_deg:
            failures.append("camera_pose_error")
        record.update(final_camera_position_error_m=position, final_camera_orientation_error_deg=orientation,
                      within_joint_limits=within_limits, success=not failures, failure_reasons=failures)
        self.moves.append(record)
        # After a failed move the camera is not guaranteed to be at the view.
        self.current_view_id = view_id if not failures else None
        return record

    # ------------------------------------------------------------------ live-environment interface
    def capture_view(self, view_id: str) -> np.ndarray:
        """Move to the view and render. A failed move raises instead of returning an image from the wrong pose."""
        move = self.move_to(view_id)
        if not move["success"]:
            raise MotionError(f"Move to {view_id} failed: {'+'.join(move['failure_reasons'])}", "+".join(move["failure_reasons"]))
        return self.env.capture_rgb()

    @property
    def actual_camera_pose(self):
        """(position, USD-convention wxyz orientation) of the rendered camera prim."""
        pose = self.env.camera_world_pose_usd()
        return tuple(float(v) for v in pose[:3, 3]), tuple(float(v) for v in quat_wxyz_from_matrix(pose[:3, :3]))

    def camera_pose_error(self, view_id: str) -> tuple[float, float]:
        pose = self.env.camera_world_pose_usd()
        return pose_error(make_transform(pose[:3, :3] @ USD_TO_OPTICAL, pose[:3, 3]), self.targets[view_id].camera_pose_optical)

    @property
    def scene_parameters(self) -> dict:
        return {**self.env.scene_parameters(), "view_center_m": self.center.tolist(), "camera_radius_m": self.radius,
                "view_ik": self.ik_report, "observer": "franka_eye_in_hand"}

    def close(self) -> None:
        self.env.close()
