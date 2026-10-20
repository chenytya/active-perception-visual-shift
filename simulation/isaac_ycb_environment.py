"""One movable Isaac Sim RGB camera looking at a single YCB USD asset.

Import this module only after constructing ``isaacsim.SimulationApp``.
"""

import math
import time

import numpy as np

from policy.actions import Action
from simulation.camera_views import CameraViewPlanner
from simulation.dataset_protocol import CaptureSetup, OFFLINE_VIEWS


class IsaacYcbEnvironment:
    """Small live-rendered environment for the four-view YCB pilot."""

    def __init__(
        self,
        simulation_app,
        asset_uri: str,
        resolution: tuple[int, int] = (256, 256),
        radius_scale: float = 3.0,
        *,
        normalization_max_dimension_m: float | None = None,
        pose_euler_xyz_deg: tuple[float, float, float] | None = None,
        tight_mesh_bounds: bool = False,
    ) -> None:
        if len(resolution) != 2 or any(not isinstance(n, int) or n <= 0 for n in resolution):
            raise ValueError("resolution must be (height, width) with positive integers")
        if not math.isfinite(radius_scale) or radius_scale <= 0:
            raise ValueError("radius_scale must be positive and finite")
        if normalization_max_dimension_m is not None and (
            not math.isfinite(normalization_max_dimension_m) or normalization_max_dimension_m <= 0
        ):
            raise ValueError("normalization_max_dimension_m must be positive and finite")

        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.timeline
        from isaacsim.core.experimental.utils.transform import look_at_quaternion
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from isaacsim.storage.native import is_file
        from pxr import Gf, Usd, UsdGeom, UsdLux

        if not is_file(asset_uri):
            raise FileNotFoundError(f"YCB asset is not accessible: {asset_uri}")

        self._app = simulation_app
        self._planner = CameraViewPlanner()
        self._look_at_quaternion = look_at_quaternion
        self._resolution = resolution
        self._start_yaw_degrees = 0.0
        self._capture_setup = None
        self._offline_view_id = None
        self._tight_mesh_bounds = tight_mesh_bounds

        stage = stage_utils.create_new_stage()
        self._stage = stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        # Keep the asset's own transforms intact. The parent is an identity
        # transform for other YCB objects and corrects only the mug's pose.
        object_prim = stage.DefinePrim("/World/Object", "Xform")
        self._object_prim = object_prim
        stage_utils.add_reference_to_stage(usd_path=asset_uri, path="/World/Object/Asset")

        deadline = time.monotonic() + 180.0
        while stage_utils.is_stage_loading():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out loading YCB asset: {asset_uri}")
            simulation_app.update()

        mug = asset_uri.replace("\\", "/").rsplit("/", 1)[-1].casefold() == "025_mug.usd"
        object_pose = UsdGeom.XformCommonAPI(object_prim)
        self._object_rotation = tuple(pose_euler_xyz_deg or ((-90.0, 0.0, 0.0) if mug else (0.0, 0.0, 0.0)))
        object_pose.SetRotate(Gf.Vec3f(*self._object_rotation), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        def object_bounds():
            if tight_mesh_bounds:
                cache = UsdGeom.XformCache()
                points = []
                for prim in Usd.PrimRange(object_prim):
                    if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                        xyz = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                        if xyz.size:
                            world = np.column_stack((xyz, np.ones(len(xyz)))) @ np.asarray(cache.GetLocalToWorldTransform(prim))
                            points.append(world[:, :3])
                if points:
                    xyz = np.concatenate(points)
                    return Gf.Range3d(Gf.Vec3d(*xyz.min(axis=0)), Gf.Vec3d(*xyz.max(axis=0)))
            # A fresh cache is needed after changing the parent transform.
            return UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
            ).ComputeWorldBound(object_prim).ComputeAlignedRange()

        bounds = object_bounds()
        self.normalization_scale = 1.0
        if normalization_max_dimension_m is not None:
            raw_size = np.asarray(bounds.GetMax()) - np.asarray(bounds.GetMin())
            if not np.all(np.isfinite(raw_size)) or np.any(raw_size <= 0):
                raise RuntimeError(f"Invalid normalization bounds: {asset_uri}")
            self.normalization_scale = float(normalization_max_dimension_m / max(raw_size))
            object_pose.SetScale(Gf.Vec3f(self.normalization_scale))
            bounds = object_bounds()
            raw_center = (bounds.GetMin() + bounds.GetMax()) * 0.5
            object_pose.SetTranslate(Gf.Vec3d(-raw_center[0], -raw_center[1], -bounds.GetMin()[2]))
            bounds = object_bounds()
        elif mug:
            object_pose.SetTranslate((0.0, 0.0, -float(bounds.GetMin()[2])))
            bounds = object_bounds()
        lower = np.asarray(bounds.GetMin(), dtype=np.float64)
        upper = np.asarray(bounds.GetMax(), dtype=np.float64)
        size = upper - lower
        if not np.all(np.isfinite(size)) or np.any(size <= 0):
            raise RuntimeError(f"YCB object has an invalid world bounding box: {asset_uri}")
        self.center = tuple(float(v) for v in (lower + upper) / 2.0)
        self.object_size = tuple(float(v) for v in size)
        self.radius = float(max(size) * radius_scale)
        self.asset_uri = asset_uri

        self._dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        self._dome_light.CreateIntensityAttr(1000.0)
        self._key_light = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        self._key_light.CreateIntensityAttr(1500.0)
        self._key_light.CreateAngleAttr(5.0)
        self._occluder = UsdGeom.Cube.Define(stage, "/World/Occluder")
        self._occluder.CreateSizeAttr(1.0)
        self._occluder.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.14, 0.16)])
        self._occluder.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        self._occluder_parameters = None

        eye = np.asarray(self.camera_position, dtype=np.float32)
        orientation = np.asarray(self.camera_orientation, dtype=np.float32)
        self._camera = RtxCamera(
            "/World/InspectionCamera",
            tick_rate=30.0,
            translations=eye,
            orientations=orientation,
        )
        # The Isaac wrapper takes centimeters and writes millimeters to USD.
        self._camera.camera.set_focal_lengths(2.0)  # 20 mm USD focal length
        self._camera.camera.set_clipping_ranges(0.001, 100.0)
        self._sensor = CameraSensor(self._camera, resolution=resolution, annotators=["rgb"])
        self._timeline = omni.timeline.get_timeline_interface()
        self._timeline.play()
        for _ in range(20):
            simulation_app.update()

    @property
    def current_view_id(self) -> str:
        return self._offline_view_id or self._planner.current_view_id

    @property
    def camera_position(self) -> tuple[float, float, float]:
        position = np.asarray(self._planner.view_position(self.current_view_id, self.center, self.radius))
        offset = position - self.center
        angle = math.radians(self._start_yaw_degrees)
        x, y = offset[:2]
        offset[0] = math.cos(angle) * x - math.sin(angle) * y
        offset[1] = math.sin(angle) * x + math.cos(angle) * y
        return tuple(float(value) for value in np.asarray(self.center) + offset)

    def configure_capture(self, setup: CaptureSetup) -> None:
        """Apply a matched scene condition; the blocker stays fixed as views change."""
        from pxr import Gf, UsdGeom

        self._capture_setup = setup
        self._start_yaw_degrees = setup.start_yaw_degrees
        self.radius = max(self.object_size) * setup.radius_scale
        self._dome_light.GetIntensityAttr().Set(1000.0 * setup.light_scale)
        self._key_light.GetIntensityAttr().Set(1500.0 * setup.light_scale)
        visibility = UsdGeom.Tokens.inherited if setup.occlusion_enabled else UsdGeom.Tokens.invisible
        self._occluder.GetVisibilityAttr().Set(visibility)
        angle = math.radians(setup.start_yaw_degrees)
        right = np.array([math.cos(angle), math.sin(angle), 0.0])
        bearing = np.array([math.sin(angle), -math.cos(angle), 0.0])
        projected_width = abs(math.cos(angle)) * self.object_size[0] + abs(math.sin(angle)) * self.object_size[1]
        dimensions = (projected_width * 0.35, max(self.object_size) * 0.05, self.object_size[2] * 0.7)
        position = np.asarray(self.center) + bearing * max(self.object_size) * 0.75 + right * projected_width * 0.22
        pose = UsdGeom.XformCommonAPI(self._occluder)
        pose.SetScale(Gf.Vec3f(*dimensions))
        pose.SetRotate(Gf.Vec3f(0.0, 0.0, setup.start_yaw_degrees))
        pose.SetTranslate(Gf.Vec3d(*position))
        self._occluder_parameters = {
            "enabled": setup.occlusion_enabled,
            "world_position": position.tolist(),
            "dimensions": list(dimensions),
            "world_yaw_degrees": setup.start_yaw_degrees,
            "fixed_in_world_during_episode": True,
        }

    @property
    def scene_parameters(self) -> dict:
        """Persist the actual authored camera, lights, and object normalization."""
        import carb.settings
        from dataclasses import asdict
        from pxr import UsdGeom

        camera = UsdGeom.Camera(self._stage.GetPrimAtPath("/World/InspectionCamera"))
        settings = carb.settings.get_settings()
        return {
            "setup": asdict(self._capture_setup) if self._capture_setup else None,
            "resolution_hw": list(self._resolution),
            "world_up": "Z",
            "object_size_m": list(self.object_size),
            "object_center_m": list(self.center),
            "object_rotation_xyz_degrees": list(self._object_rotation),
            "normalization_scale": self.normalization_scale,
            "bounds_method": "visible_mesh_points" if self._tight_mesh_bounds else "usd_bbox_cache",
            "object_world_matrix": np.asarray(UsdGeom.Xformable(self._object_prim).ComputeLocalToWorldTransform(0)).tolist(),
            "camera_radius_m": self.radius,
            "camera_intrinsics": {
                "focal_length_mm": camera.GetFocalLengthAttr().Get(),
                "horizontal_aperture_mm": camera.GetHorizontalApertureAttr().Get(),
                "vertical_aperture_mm": camera.GetVerticalApertureAttr().Get(),
                "clipping_range_m": list(camera.GetClippingRangeAttr().Get()),
            },
            "lighting": {
                "dome_intensity": self._dome_light.GetIntensityAttr().Get(),
                "key_intensity": self._key_light.GetIntensityAttr().Get(),
                "key_angle_degrees": self._key_light.GetAngleAttr().Get(),
                "auto_exposure_enabled": settings.get("/rtx/post/histogram/enabled"),
            },
            "occluder": self._occluder_parameters,
        }

    @property
    def camera_orientation(self) -> tuple[float, float, float, float]:
        """Current camera's world orientation as a wxyz quaternion."""
        eye = np.asarray(self.camera_position, dtype=np.float32)
        target = np.asarray(self.center, dtype=np.float32)
        if self.current_view_id == "TOP" and self._offline_view_id is not None:
            half_angle = math.radians(self._start_yaw_degrees) / 2.0
            return (math.cos(half_angle), 0.0, 0.0, math.sin(half_angle))
        orientation = self._look_at_quaternion(eye=eye, target=target).numpy()
        return tuple(float(value) for value in orientation)

    @property
    def current_view(self) -> np.ndarray:
        return np.asarray(self._planner.current_view, dtype=np.float32)

    @property
    def history_mask(self) -> np.ndarray:
        return np.asarray(self._planner.history_mask, dtype=np.float32)

    @property
    def legal_action_mask(self) -> np.ndarray:
        return np.asarray(self._planner.legal_action_mask, dtype=bool)

    def _move_camera(self) -> None:
        eye = np.asarray(self.camera_position, dtype=np.float32)
        orientation = np.asarray(self.camera_orientation, dtype=np.float32)
        self._camera.set_world_poses(positions=eye, orientations=orientation)

    def _capture_rgb(self) -> np.ndarray:
        # Let the render product observe the moved camera before reading data.
        for update_index in range(60):
            self._app.update()
            if update_index < 7:
                continue
            frame, _ = self._sensor.get_data("rgb")
            if frame is None:
                continue
            image = np.asarray(frame.numpy())
            if image.ndim == 3 and image.shape[:2] == self._resolution:
                if image.shape[2] == 4:
                    image = image[:, :, :3]
                if image.shape[2] == 3:
                    return np.ascontiguousarray(image, dtype=np.uint8)
        raise RuntimeError("Isaac Sim RGB camera produced no image after 60 updates")

    def reset(self) -> np.ndarray:
        self._offline_view_id = None
        self._planner.reset()
        self._move_camera()
        return self._capture_rgb()

    def step(self, action: Action) -> np.ndarray:
        self._offline_view_id = None
        self._planner.step(action)
        self._move_camera()
        return self._capture_rgb()

    def capture_view(self, view_id: str) -> np.ndarray:
        """Offline candidate bank interface; recognition history/budget is untouched."""
        if view_id not in OFFLINE_VIEWS:
            raise ValueError(f"Not an offline view: {view_id}")
        self._offline_view_id = view_id
        self._move_camera()
        return self._capture_rgb()

    @property
    def actual_camera_pose(self):
        from pxr import UsdGeom
        matrix = UsdGeom.Xformable(self._stage.GetPrimAtPath("/World/InspectionCamera")).ComputeLocalToWorldTransform(0)
        translation = matrix.ExtractTranslation()
        orientation = matrix.ExtractRotationQuat()
        return tuple(float(v) for v in translation), (float(orientation.GetReal()), *[float(v) for v in orientation.GetImaginary()])

    def close(self) -> None:
        self._timeline.stop()
        if self._sensor is not None:
            self._sensor.detach_annotators(self._sensor.annotators)
            self._sensor = None  # destructor releases this camera's render product
        self._camera = None
