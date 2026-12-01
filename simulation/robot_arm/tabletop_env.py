"""Isaac Sim side of the R2 Phase 3 tabletop study: ``PandaSixViewEnv`` plus measurement accessors.

The scene itself is built by the unmodified Phase 1/2 ``PandaSixViewEnv`` from an ``R2SceneConfig``
whose tabletop size was replaced (``Phase3Config.scene_config``). This subclass only adds read
access the feasibility study needs: object mesh geometry, scene prim bounds, joint velocities,
the simulator clock, the end-effector rigid-body pose, object visibility toggling and a
third-person overview camera. Import after ``isaacsim.SimulationApp`` has started.
"""

from __future__ import annotations

import numpy as np

from simulation.robot_arm.camera_pose import look_at_rotation_usd, make_transform, matrix_from_quat_wxyz, quat_wxyz_from_matrix
from simulation.robot_arm.panda_env import ROBOT_PRIM, SCENE_PRIMS, PandaSixViewEnv
from simulation.robot_arm.tabletop import fan_triangles


class TabletopPandaEnv(PandaSixViewEnv):
    def __init__(self, simulation_app, config, **kwargs) -> None:
        super().__init__(simulation_app, config, **kwargs)
        from isaacsim.core.experimental.prims import RigidPrim

        self._hand_body = RigidPrim(f"{ROBOT_PRIM}/panda_hand")
        self._overview = None

    # ------------------------------------------------------------------ geometry read-back
    def object_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) and fan-triangulated faces (M, 3) of every visible object mesh."""
        from pxr import Usd, UsdGeom

        cache = UsdGeom.XformCache()
        points, triangles, offset = [], [], 0
        for prim in Usd.PrimRange(self._mug_prim):
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            mesh = UsdGeom.Mesh(prim)
            xyz = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            if not xyz.size:
                continue
            world = np.column_stack((xyz, np.ones(len(xyz)))) @ np.asarray(cache.GetLocalToWorldTransform(prim))
            points.append(world[:, :3])
            counts, indices = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
            if counts is not None and indices is not None:
                triangles.append(fan_triangles(counts, indices) + offset)
            offset += len(xyz)
        if not points:
            raise RuntimeError("The object has no visible mesh points")
        return np.concatenate(points), (np.concatenate(triangles) if triangles else np.zeros((0, 3), dtype=np.int64))

    def scene_prim_bounds(self) -> dict:
        """World (min, max) of the table, robot mount and floor prims. Each prim is both rendered and a PhysX collider."""
        out = {}
        for name in ("table", "robot_mount", "floor"):
            prim = self._stage.GetPrimAtPath(SCENE_PRIMS[name])
            if prim and prim.IsValid():
                lower, upper = self._world_bounds(prim)
                out[name] = [lower.tolist(), upper.tolist()]
        return out

    def scene_prim_has_collider(self, name: str) -> bool:
        from pxr import UsdPhysics

        prim = self._stage.GetPrimAtPath(SCENE_PRIMS[name])
        return bool(prim and prim.IsValid() and prim.HasAPI(UsdPhysics.CollisionAPI))

    # ------------------------------------------------------------------ measurements
    def get_joint_velocities(self) -> np.ndarray:
        return self.robot.get_dof_velocities().numpy()[0][:7].astype(float)

    def sim_time(self) -> float:
        return float(self._sim.get_simulation_time())

    def hand_world_pose(self) -> np.ndarray:
        """``panda_hand`` rigid-body pose from the physics simulation (no render update needed)."""
        positions, orientations = self._hand_body.get_world_poses()
        position = np.asarray(positions.numpy(), dtype=float)[0]
        return make_transform(matrix_from_quat_wxyz(np.asarray(orientations.numpy(), dtype=float)[0]), position)

    # ------------------------------------------------------------------ rendering helpers
    def set_object_visible(self, visible: bool) -> None:
        from pxr import UsdGeom

        imageable = UsdGeom.Imageable(self._mug_prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()

    def set_scene_visible(self, visible: bool) -> None:
        """Show or hide everything that can obstruct the object: table, robot mount and the robot's links.

        Only render visibility changes; PhysX colliders are unaffected. The eye-in-hand camera prim is a
        child of ``panda_hand``, so the hand's other children are hidden instead of the hand itself.
        """
        from pxr import UsdGeom

        prims = [self._stage.GetPrimAtPath(SCENE_PRIMS[name]) for name in ("table", "robot_mount")]
        for link in self._stage.GetPrimAtPath(ROBOT_PRIM).GetChildren():
            if link.GetName() == "panda_hand":
                prims.extend(child for child in link.GetChildren() if child.GetName() != "EyeInHandCamera")
            else:
                prims.append(link)
        for prim in prims:
            if prim and prim.IsValid() and prim.IsA(UsdGeom.Imageable):
                imageable = UsdGeom.Imageable(prim)
                if visible:
                    imageable.MakeVisible()
                else:
                    imageable.MakeInvisible()

    def capture_overview(self, eye, look_at, focal_length_mm: float, resolution_hw, max_updates: int = 90) -> tuple[np.ndarray, np.ndarray]:
        """Third-person RGB image and the overview camera's USD rotation (for overlays)."""
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

        eye, look_at = np.asarray(eye, dtype=float), np.asarray(look_at, dtype=float)
        rotation = look_at_rotation_usd(eye, look_at)
        if self._overview is None:
            camera = RtxCamera("/World/OverviewCamera", tick_rate=30.0, positions=eye.astype(np.float32),
                               orientations=quat_wxyz_from_matrix(rotation).astype(np.float32))
            camera.camera.set_focal_lengths(focal_length_mm / 10.0)
            camera.camera.set_clipping_ranges(0.01, 100.0)
            self._overview = (camera, CameraSensor(camera, resolution=tuple(resolution_hw), annotators=["rgb"]))
        sensor = self._overview[1]
        for update in range(max_updates):
            self._apply_gravity_compensation()
            self._app.update()
            if update < 12:
                continue
            frame, _ = sensor.get_data("rgb")
            if frame is None:
                continue
            image = np.asarray(frame.numpy())
            if image.ndim == 3 and image.shape[:2] == tuple(resolution_hw) and image[:, :, :3].any():
                return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8), rotation
        raise RuntimeError("Overview camera produced no image")

    def close(self) -> None:
        if self._overview is not None:
            self._overview[1].detach_annotators(self._overview[1].annotators)
            self._overview = None
        super().close()
