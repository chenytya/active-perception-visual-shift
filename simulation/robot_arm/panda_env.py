"""Isaac Sim 6.1 scene: Franka Panda + eye-in-hand RGB camera + stationary YCB mug on a pedestal table.

The module splits into two parts:

* CPU part (importable anywhere): :class:`R2SceneConfig`, loaded from
  ``configs/r2_robot_arm.yaml``, and helpers that derive the robot base pose, the
  mug center, the six view targets and the collision obstacles used by
  :mod:`simulation.robot_arm.motion_planner`.
* Isaac part: :class:`PandaSixViewEnv`. Import Isaac modules only inside it, after
  ``isaacsim.SimulationApp`` has started (same rule as ``isaac_ycb_environment``).

The environment exposes the duck-typed robot interface used by
``TrajectoryExecutor`` (``physics_dt``, ``get_joint_positions``,
``set_joint_position_targets``, ``step``) and records PhysX contacts between robot
links and the scene, so executed motions are checked by the simulator's own
collision geometry in addition to the planner's sphere model.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from simulation.robot_arm.camera_pose import (
    CameraMount,
    build_view_targets,
    make_transform,
    matrix_from_quat_wxyz,
    quat_wxyz_from_matrix,
    rot_z,
)
from simulation.robot_arm.motion_planner import BoxObstacle, CylinderObstacle, FloorObstacle


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_CONFIG = ROOT / "configs" / "r2_robot_arm.yaml"
ROBOT_PRIM = "/World/Panda"
CAMERA_PRIM = ROBOT_PRIM + "/panda_hand/EyeInHandCamera"
SCENE_PRIMS = {"floor": "/World/Floor", "table": "/World/Table", "robot_mount": "/World/RobotMount", "mug": "/World/Mug"}


# --------------------------------------------------------------------------- configuration (CPU)

@dataclass
class R2SceneConfig:
    robot_usd: str
    mug_usd: str
    mug_rotation_xyz_deg: tuple[float, float, float]
    mug_position_xy: tuple[float, float]
    mug_nominal_size_m: tuple[float, float, float]
    mug_collision_radius_m: float
    mug_collision_height_m: float
    table_top_height_m: float
    table_half_extents_xy_m: tuple[float, float]
    base_position_m: tuple[float, float, float]
    base_yaw_deg: float
    mount_half_extents_xy_m: tuple[float, float]
    camera_tilt_deg: float
    camera_position_in_hand_m: tuple[float, float, float]
    camera_resolution_hw: tuple[int, int]
    camera_focal_length_mm: float
    view_radius_scale: float
    start_yaw_deg: float = 0.0
    finger_opening_m: float = 0.0
    planning: dict = field(default_factory=dict)
    ik: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: dict) -> "R2SceneConfig":
        mug, table, robot, camera, views = data["mug"], data["table"], data["robot"], data["camera"], data["views"]
        return cls(
            robot_usd=data["assets"]["robot_usd"],
            mug_usd=data["assets"]["mug_usd"],
            mug_rotation_xyz_deg=tuple(mug["rotation_xyz_deg"]),
            mug_position_xy=tuple(mug["position_xy_m"]),
            mug_nominal_size_m=tuple(mug["nominal_size_m"]),
            mug_collision_radius_m=float(mug["collision_cylinder"]["radius_m"]),
            mug_collision_height_m=float(mug["collision_cylinder"]["height_m"]),
            table_top_height_m=float(table["top_height_m"]),
            table_half_extents_xy_m=tuple(table["half_extents_xy_m"]),
            base_position_m=tuple(robot["base_position_m"]),
            base_yaw_deg=float(robot["base_yaw_deg"]),
            mount_half_extents_xy_m=tuple(robot["mount_half_extents_xy_m"]),
            camera_tilt_deg=float(camera["mount"]["tilt_deg"]),
            camera_position_in_hand_m=tuple(camera["mount"]["position_in_hand_m"]),
            camera_resolution_hw=tuple(camera["resolution_hw"]),
            camera_focal_length_mm=float(camera["focal_length_mm"]),
            view_radius_scale=float(views["radius_scale"]),
            start_yaw_deg=float(views.get("start_yaw_deg", 0.0)),
            finger_opening_m=float(robot.get("finger_opening_m", 0.0)),
            planning=dict(data.get("planning", {})),
            ik=dict(data.get("ik", {})),
            validation=dict(data.get("validation", {})),
            raw=data,
        )

    # -- derived geometry
    @property
    def world_to_base(self) -> np.ndarray:
        return make_transform(rot_z(math.radians(self.base_yaw_deg)), self.base_position_m)

    @property
    def mount(self) -> CameraMount:
        return CameraMount.tilted(self.camera_tilt_deg, self.camera_position_in_hand_m, name="r2_eye_in_hand")

    @property
    def mug_center(self) -> np.ndarray:
        """Nominal mug bounding-box center: the mug's bottom rests on the table top."""
        x, y = self.mug_position_xy
        return np.array([x, y, self.table_top_height_m + self.mug_nominal_size_m[2] / 2.0])

    def view_radius(self, mug_size=None) -> float:
        """radius_scale * max(mug size), as in IsaacYcbEnvironment (pilot radius_scale 3.0)."""
        size = self.mug_nominal_size_m if mug_size is None else mug_size
        return float(self.view_radius_scale * max(size))

    @property
    def view_radius_m(self) -> float:
        return self.view_radius()

    def view_geometry(self, mug_bounds=None) -> tuple[np.ndarray, float]:
        """(center, radius) from measured world bounds when given, else the nominal mug."""
        if mug_bounds is None:
            return self.mug_center, self.view_radius()
        lower, upper = (np.asarray(v, dtype=float) for v in mug_bounds)
        return (lower + upper) / 2.0, self.view_radius(upper - lower)

    def view_targets(self, center=None, radius=None):
        return build_view_targets(self.mug_center if center is None else center,
                                  self.view_radius_m if radius is None else radius,
                                  start_yaw_degrees=self.start_yaw_deg, mount=self.mount, world_to_base=self.world_to_base)

    def obstacles(self, mug_bounds: tuple[np.ndarray, np.ndarray] | None = None, mug_radius: float | None = None) -> list:
        """Planner obstacles. ``mug_bounds`` (world min, max) replaces the nominal mug cylinder footprint."""
        x, y = self.mug_position_xy
        top = self.table_top_height_m
        hx, hy = self.table_half_extents_xy_m
        bx, by, bz = self.base_position_m
        mx, my = self.mount_half_extents_xy_m
        obstacles = [
            FloorObstacle("floor", 0.0),
            BoxObstacle("table", (x, y, top / 2.0), (hx, hy, top / 2.0)),
        ]
        # Mug: vertical cylinder circumscribing its axis-aligned footprint (handle included),
        # from the measured world bounds in Isaac runs and from the nominal size otherwise.
        if mug_bounds is not None:
            lower, upper = (np.asarray(v, dtype=float) for v in mug_bounds)
        else:
            size = np.asarray(self.mug_nominal_size_m, dtype=float)
            lower = np.array([x, y, top]) - np.array([size[0] / 2, size[1] / 2, 0.0])
            upper = lower + size
        # ``mug_radius`` (largest mesh-point distance from the yaw axis) is tighter than the box circumscription.
        radius = max(self.mug_collision_radius_m,
                     0.5 * float(np.hypot(*(upper - lower)[:2])) if mug_radius is None else float(mug_radius))
        obstacles.append(CylinderObstacle("mug", (float((lower[0] + upper[0]) / 2), float((lower[1] + upper[1]) / 2), float(lower[2])),
                                          radius, max(self.mug_collision_height_m, float(upper[2] - lower[2]))))
        if bz > 1e-3:
            obstacles.append(BoxObstacle("robot_mount", (bx, by, bz / 2.0), (mx, my, bz / 2.0), math.radians(self.base_yaw_deg)))
        return obstacles


def load_scene_config(path: Path | str = DEFAULT_SCENE_CONFIG) -> R2SceneConfig:
    import yaml

    with open(path, encoding="utf-8") as handle:
        return R2SceneConfig.from_dict(yaml.safe_load(handle))


# --------------------------------------------------------------------------- Isaac Sim environment

class PandaSixViewEnv:
    """Live Isaac Sim scene. Construct only after ``SimulationApp`` has started."""

    def __init__(self, simulation_app, config: R2SceneConfig, *, physics_dt: float = 1.0 / 120.0,
                 load_timeout_s: float = 300.0, object_spec: dict | None = None) -> None:
        """``object_spec`` replaces the configured YCB mug with another object:
        ``{"usd_path": absolute path/URI, "rotation_xyz_deg": (rx, ry, rz), "max_dimension_m": float}``.
        The object is scaled so its largest tight (visible-mesh) dimension equals ``max_dimension_m``,
        as the dataset protocol normalizes objects; bounds then come from mesh points."""
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.timeline
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from isaacsim.storage.native import get_assets_root_path, path_join
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics

        self._app = simulation_app
        self.config = config
        self._sim = SimulationManager
        root = get_assets_root_path()
        if not root:
            raise RuntimeError("Isaac Sim asset root is unavailable")
        self.robot_usd = path_join(root, config.robot_usd)
        self.object_spec = dict(object_spec) if object_spec else None
        self.mug_usd = self.object_spec["usd_path"] if self.object_spec else path_join(root, config.mug_usd)

        stage = stage_utils.create_new_stage()
        self._stage = stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(9.81)

        def box(path, center, half, yaw_deg=0.0, color=(0.5, 0.5, 0.5)):
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            api = UsdGeom.XformCommonAPI(cube)
            api.SetTranslate(Gf.Vec3d(*center))
            api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_deg))
            api.SetScale(Gf.Vec3f(*(2.0 * np.asarray(half))))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            return cube

        x, y = config.mug_position_xy
        top = config.table_top_height_m
        hx, hy = config.table_half_extents_xy_m
        box(SCENE_PRIMS["floor"], (0.0, 0.0, -0.01), (3.0, 3.0, 0.01), color=(0.35, 0.35, 0.37))
        box(SCENE_PRIMS["table"], (x, y, top / 2.0), (hx, hy, top / 2.0), color=(0.55, 0.42, 0.30))
        bx, by, bz = config.base_position_m
        if bz > 1e-3:
            mx, my = config.mount_half_extents_xy_m
            box(SCENE_PRIMS["robot_mount"], (bx, by, bz / 2.0), (mx, my, bz / 2.0), config.base_yaw_deg, color=(0.2, 0.2, 0.22))

        # Mug: same pose correction as IsaacYcbEnvironment, bottom on the table top, static convex-hull collider.
        mug_prim = stage.DefinePrim(SCENE_PRIMS["mug"], "Xform")
        stage_utils.add_reference_to_stage(usd_path=self.mug_usd, path=SCENE_PRIMS["mug"] + "/Asset")
        stage_utils.add_reference_to_stage(usd_path=self.robot_usd, path=ROBOT_PRIM)
        deadline = time.monotonic() + load_timeout_s
        while stage_utils.is_stage_loading():
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out loading the robot/mug assets")
            simulation_app.update()
        self._mug_prim = mug_prim
        self.mug_yaw_deg = 0.0
        self._place_mug(0.0)
        for prim in Usd.PrimRange(mug_prim):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("convexHull")

        # Robot base pose and contact reporting on every link.
        # The Franka asset authors translate/orient/scale ops, which XformCommonAPI cannot edit
        # (it fails silently), so the ops are re-authored explicitly.
        robot_prim = stage.GetPrimAtPath(ROBOT_PRIM)
        robot_xform = UsdGeom.Xformable(robot_prim)
        robot_xform.ClearXformOpOrder()
        half_yaw = math.radians(config.base_yaw_deg) / 2.0
        robot_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*config.base_position_m))
        robot_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)))
        robot_xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))
        self.link_paths = []
        for prim in Usd.PrimRange(robot_prim):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
                self.link_paths.append(str(prim.GetPath()))

        # Lights (same intensities as the pilot environment).
        UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)
        key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        key.CreateIntensityAttr(1500.0)
        key.CreateAngleAttr(5.0)

        # Eye-in-hand camera: child of panda_hand with the configured local pose (USD camera convention).
        mount = config.mount.hand_to_usd
        self._camera = RtxCamera(CAMERA_PRIM, tick_rate=30.0, translations=mount[:3, 3].astype(np.float32),
                                 orientations=quat_wxyz_from_matrix(mount[:3, :3]).astype(np.float32))
        self._camera.camera.set_focal_lengths(config.camera_focal_length_mm / 10.0)  # wrapper takes cm
        self._camera.camera.set_clipping_ranges(0.01, 100.0)
        self._sensor = CameraSensor(self._camera, resolution=tuple(config.camera_resolution_hw), annotators=["rgb"])

        SimulationManager.set_physics_dt(physics_dt)
        self.physics_dt = float(physics_dt)
        self._timeline = omni.timeline.get_timeline_interface()
        self._timeline.play()
        simulation_app.update()
        self.robot = Articulation(ROBOT_PRIM)
        self._arm_indices = list(range(7))
        self.dof_names = list(self.robot.dof_names)
        if self.dof_names[:7] != [f"panda_joint{i}" for i in range(1, 8)]:
            raise RuntimeError(f"Unexpected Franka DOF order: {self.dof_names}")
        self._fingers = np.full(len(self.dof_names) - 7, config.finger_opening_m)
        self.gravity_compensation = bool(config.raw.get("robot", {}).get("gravity_compensation", True))
        self._contacts: list[dict] = []
        self._contact_enabled = False
        for _ in range(10):
            simulation_app.update()

    # ------------------------------------------------------------------ mug placement
    def _place_mug(self, yaw_deg: float) -> None:
        """Pose correction, then a world-Z yaw about the yaw-0 bounding-box center axis.

        At yaw 0 the bounding-box center sits over the table point and the bottom on the
        table top. Other yaws rotate the mug about that fixed vertical axis, exactly like the
        dataset protocol rotates its camera ring about a fixed object, so the view center and
        radius stay those of yaw 0 (``reference_bounds``); ``mug_bounds`` is the current box.
        """
        from pxr import Gf, UsdGeom

        x, y = self.config.mug_position_xy
        spec = self.object_spec
        rx, ry, rz = spec["rotation_xyz_deg"] if spec else self.config.mug_rotation_xyz_deg
        pose = UsdGeom.XformCommonAPI(self._mug_prim)
        if not hasattr(self, "_mug_axis_local"):
            pose.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
            pose.SetRotate(Gf.Vec3f(rx, ry, rz), UsdGeom.XformCommonAPI.RotationOrderXYZ)
            self.object_scale = 1.0
            if spec and spec.get("max_dimension_m"):
                lower, upper = self._object_bounds()
                self.object_scale = float(spec["max_dimension_m"] / max(upper - lower))
                pose.SetScale(Gf.Vec3f(self.object_scale))
            lower, upper = self._object_bounds()
            self._mug_axis_local = (lower[:2] + upper[:2]) / 2.0   # yaw-0 box center, untranslated
            self._mug_bottom_local = float(lower[2])
            points = self._mesh_points()
            # Largest distance of any mesh point from the yaw axis: valid for every yaw.
            self.object_radial_extent = (float(np.max(np.hypot(*(points[:, :2] - self._mug_axis_local).T)))
                                         if points is not None else None)
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        axis = np.array([[c, -s], [s, c]]) @ self._mug_axis_local
        pose.SetRotate(Gf.Vec3f(rx, ry, rz + yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        pose.SetTranslate(Gf.Vec3d(x - axis[0], y - axis[1], self.config.table_top_height_m - self._mug_bottom_local))
        self.mug_bounds = self._object_bounds()
        if not hasattr(self, "reference_bounds"):
            self.reference_bounds = self.mug_bounds
        # A yaw about world Z must leave the object's vertical extent unchanged; anything else means the
        # rotation was not applied about the vertical axis (wrong rotation order for this asset).
        if (abs(self.mug_bounds[0][2] - self.reference_bounds[0][2]) > 1e-5
                or abs(self.mug_bounds[1][2] - self.reference_bounds[1][2]) > 1e-5):
            raise RuntimeError(f"Object yaw {yaw_deg} changed its vertical extent: {self.mug_bounds} vs {self.reference_bounds}")
        self.mug_yaw_deg = float(yaw_deg)

    def set_mug_yaw(self, yaw_deg: float, settle_updates: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Rotate the stationary mug about world Z (keep the arm clear of it first); returns new bounds."""
        self._place_mug(yaw_deg)
        for _ in range(settle_updates):
            self._apply_gravity_compensation()
            self._app.update()
        return self.mug_bounds

    # ------------------------------------------------------------------ helpers
    def _mesh_points(self):
        """World positions of every visible mesh point of the object (None if it has no mesh points)."""
        from pxr import Usd, UsdGeom

        cache = UsdGeom.XformCache()
        chunks = []
        for prim in Usd.PrimRange(self._mug_prim):
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                xyz = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                if xyz.size:
                    world = np.column_stack((xyz, np.ones(len(xyz)))) @ np.asarray(cache.GetLocalToWorldTransform(prim))
                    chunks.append(world[:, :3])
        return np.concatenate(chunks) if chunks else None

    def _object_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """USD bounding box for the configured mug (Phase 1 behaviour); tight mesh bounds for ``object_spec``."""
        if self.object_spec:
            points = self._mesh_points()
            if points is not None:
                return points.min(axis=0), points.max(axis=0)
        return self._world_bounds(self._mug_prim)

    @staticmethod
    def _world_bounds(prim) -> tuple[np.ndarray, np.ndarray]:
        from pxr import Usd, UsdGeom

        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(prim)
        rng = box.ComputeAlignedRange()
        return np.asarray(rng.GetMin(), dtype=float), np.asarray(rng.GetMax(), dtype=float)

    def _full(self, q) -> np.ndarray:
        return np.concatenate((np.asarray(q, dtype=float), self._fingers))[None, :]

    # ------------------------------------------------------------------ robot interface
    def get_joint_positions(self) -> np.ndarray:
        return self.robot.get_dof_positions().numpy()[0][:7].astype(float)

    def set_joint_position_targets(self, q, qd=None) -> None:
        """Arm PD targets; ``qd`` (optional) feeds the trajectory velocity to the drive's damping term."""
        self.robot.set_dof_position_targets(self._full(q))
        velocity = np.zeros(7) if qd is None else np.asarray(qd, dtype=float)
        self.robot.set_dof_velocity_targets(np.concatenate((velocity, np.zeros_like(self._fingers)))[None, :])

    def _apply_gravity_compensation(self) -> None:
        """Feed-forward joint efforts that cancel gravity at the current pose (added to the PD drive)."""
        if self.gravity_compensation:
            arm = self._arm_indices
            efforts = self.robot.get_dof_gravity_compensation_forces(dof_indices=arm).numpy()
            self.robot.set_dof_efforts(efforts, dof_indices=arm)

    def step(self) -> None:
        self._apply_gravity_compensation()
        self._sim.step(steps=1)
        if self._contact_enabled:
            self._collect_contacts()

    def teleport(self, q, settle_steps: int = 60) -> None:
        """Place the arm at ``q`` (start configuration of a transition) and let it settle."""
        full = self._full(q)
        self.robot.set_dof_positions(full)
        self.robot.set_dof_velocities(np.zeros_like(full))
        self.robot.set_dof_position_targets(full)
        self.robot.set_dof_velocity_targets(np.zeros_like(full))
        for _ in range(settle_steps):
            self._apply_gravity_compensation()
            self._sim.step(steps=1)
        self._app.update()

    # ------------------------------------------------------------------ contacts
    def start_contact_monitor(self) -> None:
        self._contacts = []
        self._contact_enabled = True

    def stop_contact_monitor(self) -> list[dict]:
        self._contact_enabled = False
        return self._contacts

    def _collect_contacts(self) -> None:
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        headers, data = get_physx_simulation_interface().get_contact_report()
        for header in headers:
            a = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
            b = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
            ca = str(PhysicsSchemaTools.intToSdfPath(header.collider0))
            cb = str(PhysicsSchemaTools.intToSdfPath(header.collider1))
            robot_a, robot_b = a.startswith(ROBOT_PRIM), b.startswith(ROBOT_PRIM)
            if robot_a == robot_b:
                continue  # scene-scene or robot-internal pairs
            separations = [data[i].separation for i in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data)]
            self._contacts.append({
                "time_s": self._sim.get_simulation_time(),
                "robot_actor": a if robot_a else b,
                "scene_collider": cb if robot_a else ca,
                "type": str(header.type),
                "min_separation_m": float(min(separations)) if separations else float("nan"),
            })

    # ------------------------------------------------------------------ poses and images
    def link_world_pose(self, link: str) -> np.ndarray:
        from pxr import UsdGeom

        matrix = UsdGeom.Xformable(self._stage.GetPrimAtPath(f"{ROBOT_PRIM}/{link}")).ComputeLocalToWorldTransform(0)
        return np.asarray(matrix, dtype=float).T

    def camera_world_pose_usd(self) -> np.ndarray:
        """Actual camera prim pose from USD (USD camera convention), after a render update."""
        from pxr import UsdGeom

        self._app.update()
        matrix = np.asarray(UsdGeom.Xformable(self._stage.GetPrimAtPath(CAMERA_PRIM)).ComputeLocalToWorldTransform(0), dtype=float).T
        rotation = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
        return make_transform(rotation, matrix[:3, 3])

    def capture_rgb(self, warmup_updates: int = 8, max_updates: int = 60) -> np.ndarray:
        for update_index in range(max_updates):
            self._apply_gravity_compensation()  # render updates also step physics; hold the pose
            self._app.update()
            if update_index < warmup_updates:
                continue
            frame, _ = self._sensor.get_data("rgb")
            if frame is None:
                continue
            image = np.asarray(frame.numpy())
            if image.ndim == 3 and image.shape[:2] == tuple(self.config.camera_resolution_hw):
                return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)
        raise RuntimeError("Eye-in-hand RGB camera produced no image")

    def base_world_pose(self) -> np.ndarray:
        return self.link_world_pose("panda_link0")

    def scene_parameters(self) -> dict:
        from pxr import UsdGeom

        camera = UsdGeom.Camera(self._stage.GetPrimAtPath(CAMERA_PRIM))
        return {
            "robot_usd": self.robot_usd,
            "mug_usd": self.mug_usd,
            "mug_world_bounds_m": [self.mug_bounds[0].tolist(), self.mug_bounds[1].tolist()],
            "mug_yaw_deg": self.mug_yaw_deg,
            "object_scale": self.object_scale,
            "object_radial_extent_m": self.object_radial_extent,
            "object_spec": self.object_spec,
            "mug_reference_bounds_m": [self.reference_bounds[0].tolist(), self.reference_bounds[1].tolist()],
            "robot_base_pose_world": self.base_world_pose().tolist(),
            "camera_prim": CAMERA_PRIM,
            "camera_intrinsics": {
                "focal_length_mm": camera.GetFocalLengthAttr().Get(),
                "horizontal_aperture_mm": camera.GetHorizontalApertureAttr().Get(),
                "vertical_aperture_mm": camera.GetVerticalApertureAttr().Get(),
                "clipping_range_m": list(camera.GetClippingRangeAttr().Get()),
                "resolution_hw": list(self.config.camera_resolution_hw),
            },
            "physics_dt_s": self.physics_dt,
            "gravity_compensation": self.gravity_compensation,
            "arm_drive_gains": [np.asarray(g.numpy()).tolist() for g in self.robot.get_dof_gains()],
            "dof_names": self.dof_names,
            "contact_report_links": self.link_paths,
        }

    def close(self) -> None:
        self._timeline.stop()
        if self._sensor is not None:
            self._sensor.detach_annotators(self._sensor.annotators)
            self._sensor = None
        self._camera = None


__all__ = ["R2SceneConfig", "load_scene_config", "PandaSixViewEnv", "matrix_from_quat_wxyz"]
