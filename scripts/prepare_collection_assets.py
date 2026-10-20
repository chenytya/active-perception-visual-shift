"""Convert a curated source catalog to headless-compatible USD assets."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "assets/selected_assets.json")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    bundle_root = manifest_path.parent.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "anti_aliasing": 0})
    exit_code = 0
    try:
        import numpy as np
        import omni.kit.app
        from pxr import Usd, UsdGeom
        from isaacsim.core.experimental.utils.app import enable_extension
        from simulation.asset_integrity import conversion_is_current, geometry_fingerprint, write_conversion_receipt

        enable_extension("omni.kit.asset_converter")
        import omni.kit.asset_converter as converter

        converter_settings = {
            "ignore_animations": True, "ignore_camera": True, "ignore_light": True,
            "export_preview_surface": True, "use_meter_as_world_unit": True,
            "convert_stage_up_z": True,
            "converter_extension": omni.kit.app.get_app().get_extension_manager().get_enabled_extension_id("omni.kit.asset_converter"),
        }

        async def convert(source: Path, output: Path) -> None:
            context = converter.AssetConverterContext()
            context.ignore_animations = True
            context.ignore_camera = True
            context.ignore_light = True
            context.export_preview_surface = True
            context.use_meter_as_world_unit = True
            context.convert_stage_up_z = True
            task = converter.get_instance().create_converter_task(
                source.as_posix(), output.as_posix(), None, context
            )
            if not await task.wait_until_finished():
                raise RuntimeError(f"Conversion failed: {source}; {task.get_error_message()}")

        for index, instance in enumerate(manifest["instances"], 1):
            source = bundle_root / instance["source_asset"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != instance["source_sha256"]:
                raise ValueError(f"Source checksum changed: {source}")
            output = bundle_root / instance["asset_path"]
            output.parent.mkdir(parents=True, exist_ok=True)
            if not conversion_is_current(output, instance["source_sha256"], converter_settings):
                asyncio.get_event_loop().run_until_complete(convert(source, output))
                write_conversion_receipt(output, instance["source_sha256"], converter_settings)
            stage = Usd.Stage.Open(output.as_posix())
            if not stage or not stage.GetDefaultPrim():
                raise RuntimeError(f"Converted asset has no default prim: {output}")
            meshes = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
            if not meshes:
                raise RuntimeError(f"Converted asset has no meshes: {output}")
            cache = UsdGeom.XformCache()
            points = []
            for prim in meshes:
                raw = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if raw is None or len(raw) == 0:
                    continue  # empty helper meshes carry no geometry; v2 assets had none
                xyz = np.asarray(raw, dtype=np.float64)
                if xyz.size:
                    homogeneous = np.column_stack((xyz, np.ones(len(xyz))))
                    world = homogeneous @ np.asarray(cache.GetLocalToWorldTransform(prim))
                    points.append(world[:, :3])
            vertices = np.concatenate(points)
            lower, upper = vertices.min(axis=0), vertices.max(axis=0)
            dimensions = upper - lower
            if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
                raise RuntimeError(f"Invalid converted bounds: {output}")
            normalized = np.round((vertices - (lower + upper) / 2.0) / max(dimensions), 6)
            unique_vertices = np.unique(normalized, axis=0).astype("<f8")
            instance.update({
                "geometry_sha256": geometry_fingerprint(vertices),
                "geometry_signature_method": "rotation_invariant_covariance_and_radial_distribution_v1",
                "usd_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "geometry_unique_points": len(unique_vertices),
                "mesh_count": len(meshes),
                "source_bounds_size": dimensions.tolist(),
                "usd_meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
                "usd_up_axis": str(UsdGeom.GetStageUpAxis(stage)),
                "converted": True,
            })
            print(f"[{index}/{len(manifest['instances'])}] {instance['class_name']} {instance['name']}: {len(meshes)} meshes", flush=True)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            stage = None
            app.update()
        print(f"Converted catalog ready: {manifest_path}", flush=True)
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        app.close(exit_code=exit_code)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
