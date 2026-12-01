"""Isaac Sim side of R2 Phase 3 stage 2: the Phase 2 Panda scene with a light scale and the v3 blocker.

``ShiftPandaEnv`` is ``TabletopPandaEnv`` (itself the unmodified ``PandaSixViewEnv`` plus read access)
with two controls: ``set_light_scale`` multiplies the dome and key light intensities, exactly as
``IsaacYcbEnvironment.configure_capture`` does for the dataset, and ``set_occluder`` places one box
prim that is both the rendered blocker and its PhysX collider. Import after ``SimulationApp`` started.
"""

from __future__ import annotations

import numpy as np

from simulation.robot_arm.tabletop_env import TabletopPandaEnv

OCCLUDER_PRIM = "/World/Occluder"
OCCLUDER_PARTS = ("panel", "post")
TABLE_ROOT = "/World/TableT2"
DOME_PRIM, KEY_PRIM = "/World/DomeLight", "/World/KeyLight"


class ShiftPandaEnv(TabletopPandaEnv):
    def __init__(self, simulation_app, config, *, normal_dome_intensity: float = 1000.0, normal_key_intensity: float = 1500.0,
                 table_components: list[dict] | None = None, **kwargs) -> None:
        super().__init__(simulation_app, config, **kwargs)
        from pxr import UsdLux

        self.table_components = None
        if table_components is not None:
            self._build_legged_table(table_components)

        self._dome = UsdLux.DomeLight(self._stage.GetPrimAtPath(DOME_PRIM))
        self._key = UsdLux.DistantLight(self._stage.GetPrimAtPath(KEY_PRIM))
        authored = (float(self._dome.GetIntensityAttr().Get()), float(self._key.GetIntensityAttr().Get()))
        if authored != (float(normal_dome_intensity), float(normal_key_intensity)):
            raise RuntimeError(f"Scene lights {authored} differ from the configured Normal intensities")
        self._normal_lights = authored
        self.light_scale = 1.0
        self.occluder = None

    # ------------------------------------------------------------------ four-legged table
    def _build_legged_table(self, components: list[dict]) -> None:
        """Replace the solid stage-1 table block by a slab and four legs.

        The solid block prim is deactivated, which removes its rendered cube and its PhysX collider from
        the stage. Each component is one cube prim that is both rendered and a static collider.
        """
        from pxr import Gf, UsdGeom, UsdPhysics

        from simulation.robot_arm.panda_env import SCENE_PRIMS

        self._stage.GetPrimAtPath(SCENE_PRIMS["table"]).SetActive(False)
        UsdGeom.Xform.Define(self._stage, TABLE_ROOT)
        for component in components:
            cube = UsdGeom.Cube.Define(self._stage, f"{TABLE_ROOT}/{component['name']}")
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([Gf.Vec3f(*component["color_rgb"])])
            pose = UsdGeom.XformCommonAPI(cube)
            pose.SetTranslate(Gf.Vec3d(*component["center"]))
            pose.SetScale(Gf.Vec3f(*(2.0 * np.asarray(component["half_extents"]))))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        self.table_components = [dict(c) for c in components]
        for _ in range(10):
            self._apply_gravity_compensation()
            self._app.update()

    def table_state(self) -> dict | None:
        """World bounds and collider flags of every table component, and the state of the stage-1 solid block."""
        from pxr import UsdGeom, UsdPhysics

        from simulation.robot_arm.panda_env import SCENE_PRIMS

        if self.table_components is None:
            return None
        out = {}
        for component in self.table_components:
            prim = self._stage.GetPrimAtPath(f"{TABLE_ROOT}/{component['name']}")
            lower, upper = self._world_bounds(prim)
            out[component["name"]] = {"prim": str(prim.GetPath()), "bounds_m": [np.asarray(lower).tolist(), np.asarray(upper).tolist()],
                                      "has_collider": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
                                      "collision_enabled": bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),
                                      "visible": UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible}
        solid = self._stage.GetPrimAtPath(SCENE_PRIMS["table"])
        colliders = [str(p.GetPath()) for p in self._stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
                     and not str(p.GetPath()).startswith(("/World/Panda", "/World/Mug"))]
        return {"components": out, "solid_block": {"prim": SCENE_PRIMS["table"], "active": bool(solid.IsActive()) if solid else False},
                "active_scene_colliders": sorted(colliders)}

    def scene_prim_bounds(self) -> dict:
        bounds = super().scene_prim_bounds() if self.table_components is None else {}
        if self.table_components is not None:
            from simulation.robot_arm.panda_env import SCENE_PRIMS

            for name in ("robot_mount", "floor"):
                prim = self._stage.GetPrimAtPath(SCENE_PRIMS[name])
                if prim and prim.IsValid():
                    lower, upper = self._world_bounds(prim)
                    bounds[name] = [lower.tolist(), upper.tolist()]
            for name, state in self.table_state()["components"].items():
                bounds[name] = state["bounds_m"]
        return bounds

    def set_scene_visible(self, visible: bool) -> None:
        super().set_scene_visible(visible)
        if self.table_components is not None:
            from pxr import UsdGeom

            imageable = UsdGeom.Imageable(self._stage.GetPrimAtPath(TABLE_ROOT))
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()

    # ------------------------------------------------------------------ lighting
    def set_light_scale(self, scale: float, settle_updates: int = 4) -> dict:
        if not 0.0 < scale <= 1.0:
            raise ValueError("light scale must lie in (0, 1]")
        self._dome.GetIntensityAttr().Set(self._normal_lights[0] * scale)
        self._key.GetIntensityAttr().Set(self._normal_lights[1] * scale)
        self.light_scale = float(scale)
        for _ in range(settle_updates):
            self._apply_gravity_compensation()
            self._app.update()
        return self.lighting_parameters()

    def lighting_parameters(self) -> dict:
        """Effective light and exposure settings, read back from the stage and the renderer."""
        import carb.settings

        settings = carb.settings.get_settings()
        return {
            "light_scale": self.light_scale,
            "dome_intensity": float(self._dome.GetIntensityAttr().Get()), "key_intensity": float(self._key.GetIntensityAttr().Get()),
            "key_angle_degrees": float(self._key.GetAngleAttr().Get()),
            "normal_dome_intensity": self._normal_lights[0], "normal_key_intensity": self._normal_lights[1],
            "auto_exposure_enabled": settings.get("/rtx/post/histogram/enabled"),
            "render_mode": settings.get("/rtx/rendermode"), "anti_aliasing_op": settings.get("/rtx/post/aa/op"),
            "tonemap_op": settings.get("/rtx/post/tonemap/op"),
            "tonemap_exposure_time": settings.get("/rtx/post/tonemap/exposureTime"),
            "tonemap_f_number": settings.get("/rtx/post/tonemap/fNumber"),
            "tonemap_film_iso": settings.get("/rtx/post/tonemap/filmIso"),
            "camera_exposure_attribute": self._camera_exposure(),
        }

    def _camera_exposure(self):
        from pxr import UsdGeom

        from simulation.robot_arm.panda_env import CAMERA_PRIM

        attribute = UsdGeom.Camera(self._stage.GetPrimAtPath(CAMERA_PRIM)).GetExposureAttr()
        return float(attribute.Get()) if attribute and attribute.HasAuthoredValue() else "not authored (USD default 0)"

    # ------------------------------------------------------------------ occluder
    def set_occluder(self, geometry: dict | None, settle_updates: int = 4, collide: bool = True) -> None:
        """Place (or remove) the blocker. Each part is one cube prim: the rendered box and its static PhysX collider.

        ``collide=False`` renders the parts without a collider; it is used only for the unsupported v3
        reference placement, which the robot never moves around.
        """
        from pxr import Gf, UsdGeom, UsdPhysics

        root = self._stage.GetPrimAtPath(OCCLUDER_PRIM)
        if not (root and root.IsValid()):
            root = UsdGeom.Xform.Define(self._stage, OCCLUDER_PRIM).GetPrim()
        wanted = {} if geometry is None else {q["name"]: q for q in geometry["parts"]}
        for name in OCCLUDER_PARTS:
            prim = self._stage.GetPrimAtPath(f"{OCCLUDER_PRIM}/{name}")
            if name not in wanted:
                if prim and prim.IsValid():        # unused part: not rendered and not a collider
                    UsdGeom.Imageable(prim).MakeInvisible()
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
                continue
            if not (prim and prim.IsValid()):
                cube = UsdGeom.Cube.Define(self._stage, f"{OCCLUDER_PRIM}/{name}")
                cube.CreateSizeAttr(1.0)
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
                prim = cube.GetPrim()
            part = wanted[name]
            UsdGeom.Cube(prim).CreateDisplayColorAttr([Gf.Vec3f(*geometry["color_rgb"])])
            pose = UsdGeom.XformCommonAPI(prim)
            pose.SetScale(Gf.Vec3f(*part["dimensions"]))
            pose.SetRotate(Gf.Vec3f(0.0, 0.0, float(geometry["world_yaw_deg"])))
            pose.SetTranslate(Gf.Vec3d(*part["center"]))
            UsdGeom.Imageable(prim).MakeVisible()
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(bool(collide))
        UsdGeom.Imageable(root).MakeVisible()
        self.occluder = None if geometry is None else {**geometry, "collider_enabled": bool(collide)}
        for _ in range(settle_updates):
            self._apply_gravity_compensation()
            self._app.update()

    def set_occluder_visible(self, visible: bool) -> None:
        """Render visibility only (for the visibility measurement); colliders are unchanged."""
        from pxr import UsdGeom

        root = self._stage.GetPrimAtPath(OCCLUDER_PRIM)
        if root and root.IsValid():
            imageable = UsdGeom.Imageable(root)
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()

    def occluder_state(self) -> dict | None:
        """World bounds, collider and visibility of every blocker part prim, read back from the stage."""
        from pxr import UsdGeom, UsdPhysics

        root = self._stage.GetPrimAtPath(OCCLUDER_PRIM)
        if not (root and root.IsValid()):
            return None
        parts = {}
        for name in OCCLUDER_PARTS:
            prim = self._stage.GetPrimAtPath(f"{OCCLUDER_PRIM}/{name}")
            if not (prim and prim.IsValid()):
                continue
            lower, upper = self._world_bounds(prim)
            parts[name] = {"prim": str(prim.GetPath()), "bounds_m": [np.asarray(lower).tolist(), np.asarray(upper).tolist()],
                           "has_collider": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
                           "collision_enabled": bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),
                           "visible": UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible}
        return {"parts": parts, "active_parts": sorted(n for n, v in parts.items() if v["visible"]),
                "colliding_parts": sorted(n for n, v in parts.items() if v["collision_enabled"])}

    def scene_parameters(self) -> dict:
        return {**super().scene_parameters(), "lighting": self.lighting_parameters(), "occluder": self.occluder,
                "occluder_prim": self.occluder_state(), "table": self.table_state()}
