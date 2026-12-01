"""Render real low-light and partial-occlusion groups for train/validation instances (Isaac Sim)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from simulation.asset_integrity import capture_software_fingerprint, verify_asset_bundle
from simulation.dataset_collection import canonical_sha256, capture_group, metadata_rows, verified_group
from simulation.dataset_protocol import CLASS_NAMES, MODELS_PER_CLASS, make_capture_setup, validate_instances
from simulation.shifted_collection import expected_shifted_counts, shifted_group_jobs, verify_shifted_pairs

DEFAULT_BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
DEFAULT_NORMAL = DEFAULT_BUNDLE / "outputs/six_class_v2_7200_20261007"
EXTRA_DEPENDENCIES = ("simulation/shifted_collection.py", "scripts/collect_shifted_trainval.py")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def render_identity(instance):
    return {key: instance[key] for key in ("instance_id", "uid", "class_name", "source_sha256", "usd_sha256",
            "geometry_sha256", "pose_euler_xyz_deg", "normalization_max_dimension_m")}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--normal-root", type=Path, default=DEFAULT_NORMAL, help="Completed v2 normal-light output")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/collection_v2.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-groups", type=int, help="Smoke test: stop after this many groups")
    args = parser.parse_args()
    bundle_root = args.bundle_root.resolve()
    manifest_path = bundle_root / "assets/frozen_assets_v2.json"
    catalog = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if tuple(catalog["class_names"]) != CLASS_NAMES or tuple(config["class_names"]) != CLASS_NAMES:
        raise ValueError("Class order must be mug,bottle,can,bowl,camera,laptop")
    if config["models_per_class"] != MODELS_PER_CLASS or config["resolution_hw"] != [512, 512]:
        raise ValueError("Shifted collection requires the frozen 60-model / 512-pixel specification")
    instances = catalog["instances"]
    validate_instances(instances, CLASS_NAMES, expected_per_class=MODELS_PER_CLASS)
    if any(not r.get("quality_accepted") for r in instances):
        raise ValueError("Every model must pass preview acceptance")
    selected = [r for r in instances if r["split"] in ("train", "val")]
    counts = expected_shifted_counts(instances)
    if counts["groups"] != 1680 or counts["images"] != 10080:
        raise ValueError("Unexpected shifted collection size")
    normal_index = args.normal_root / "dataset_index.jsonl"
    normal_rows = [json.loads(line) for line in normal_index.read_text(encoding="utf-8").splitlines() if line.strip()]
    bundle_dependencies = {}
    for instance in selected:
        usd, source = bundle_root / instance["asset_path"], bundle_root / instance["source_asset"]
        if not instance.get("converted") or not usd.exists():
            raise ValueError("Asset not converted: " + instance["instance_id"])
        if sha256_file(usd) != instance["usd_sha256"] or sha256_file(source) != instance["source_sha256"]:
            raise ValueError("Asset checksum changed: " + instance["instance_id"])
        bundle_dependencies[instance["instance_id"]] = verify_asset_bundle(instance, bundle_root)
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    software = capture_software_fingerprint(ROOT) | {name: sha256_file(ROOT / name) for name in EXTRA_DEPENDENCIES}
    recipe = {"config": config, "source_catalog": catalog, "asset_dependencies": bundle_dependencies,
              "software_sha256": software, "mode": "shifted_trainval",
              "normal_index_sha256": sha256_file(normal_index)}
    run_sha = canonical_sha256(recipe)
    recipe_path = destination / "run_recipe.json"
    if recipe_path.exists():
        if not args.resume:
            raise FileExistsError("Existing run: use --resume with the same configuration")
        if json.loads(recipe_path.read_text(encoding="utf-8"))["configuration_sha256"] != run_sha:
            raise ValueError("Configuration/source changed. Use a new output directory.")
    else:
        write_json(recipe_path, {"configuration_sha256": run_sha, **recipe})
    status = {"schema_version": 2, "state": "RUNNING", "configuration_sha256": run_sha,
              "expected_groups": counts["groups"], "completed_groups": 0, "resumed_groups": 0,
              "indexed_images": 0, "expected_images": counts["images"], "mode": "shifted_trainval"}
    write_json(destination / "status.json", status)
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    app = env = None
    exit_code = 0
    rows = []
    try:
        by_instance = {}
        for job in shifted_group_jobs(instances):
            by_instance.setdefault(job["instance_id"], []).append(job)
        stop = False
        for number, instance in enumerate(selected, 1):
            env = None
            for job in by_instance[instance["instance_id"]]:
                if args.limit_groups is not None and status["completed_groups"] >= args.limit_groups:
                    stop = True
                    break
                directory = (destination / instance["split"] / instance["class_name"] / instance["instance_id"]
                             / f"start_{job['start_index']:03d}" / job["condition"])
                fingerprint = canonical_sha256({"run": run_sha, "instance": render_identity(instance), "job": job})
                cached = verified_group(directory, fingerprint) if args.resume else None
                if cached is not None:
                    new_rows = metadata_rows(cached, directory, destination)
                    reused = True
                else:
                    if app is None:
                        from isaacsim import SimulationApp
                        app = SimulationApp({"headless": True, "anti_aliasing": 0})
                        import carb.settings
                        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
                    if env is None:
                        from simulation.isaac_ycb_environment import IsaacYcbEnvironment
                        print(f"[asset {number}/{len(selected)}] {instance['class_name']}: {instance['name']}", flush=True)
                        env = IsaacYcbEnvironment(app, (bundle_root / instance["asset_path"]).as_posix(),
                            resolution=(512, 512), normalization_max_dimension_m=instance["normalization_max_dimension_m"],
                            pose_euler_xyz_deg=tuple(instance["pose_euler_xyz_deg"]), tight_mesh_bounds=True)
                    env.configure_capture(make_capture_setup(instance["instance_id"], job["seed"], job["condition"],
                                          start_index=job["start_index"], start_count=job["start_count"]))
                    context = {**job, "class_index": list(CLASS_NAMES).index(instance["class_name"]),
                               "source_uid": instance["uid"], "source_sha256": instance["source_sha256"],
                               "geometry_sha256": instance["geometry_sha256"], "usd_sha256": instance["usd_sha256"],
                               "simulator": "Isaac Sim 6.1.0", "scene_parameters": env.scene_parameters,
                               "group_id": f"{instance['instance_id']}_start_{job['start_index']:03d}_{job['condition']}"}
                    capture_group(env, directory, context=context, configuration_sha256=fingerprint)
                    metadata = verified_group(directory, fingerprint)
                    if metadata is None:
                        raise RuntimeError("New group failed verification: " + str(directory))
                    if any(frame["rgb_shape"] != [512, 512, 3] for frame in metadata["frames"]):
                        raise RuntimeError("Wrong RGB shape")
                    new_rows = metadata_rows(metadata, directory, destination)
                    reused = False
                rows.extend(new_rows)
                status["completed_groups"] += 1
                status["indexed_images"] += 6
                status["resumed_groups"] += int(reused)
                write_json(destination / "status.json", status)
                print(f"[group {status['completed_groups']}/{counts['groups']}] {instance['class_name']} "
                      f"{instance['instance_id'][-8:]} {job['split']} start={job['start_index']} {job['condition']} "
                      f"{'REUSED' if reused else 'SAVED'}", flush=True)
            if env is not None:
                env.close()
                env = None
                app.update()
            if stop:
                break
        if args.limit_groups is not None:
            status["state"] = "SMOKE_TEST"
            write_json(destination / "status.json", status)
            print(f"SMOKE TEST complete: {len(rows)} images", flush=True)
        else:
            if len(rows) != counts["images"] or status["completed_groups"] != counts["groups"]:
                raise RuntimeError("Incomplete group/image counts")
            pairing = verify_shifted_pairs(rows, normal_rows)
            index_tmp = destination / "dataset_index.jsonl.tmp"
            with index_tmp.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            index_tmp.replace(destination / "dataset_index.jsonl")
            actual = dict(Counter(r["split"] for r in rows))
            if actual != counts["images_per_split"]:
                raise RuntimeError(f"Split counts {actual} differ from {counts['images_per_split']}")
            write_json(destination / "dataset_summary.json", {
                "schema_version": 2, "state": "CAPTURED", "class_names": list(CLASS_NAMES),
                "num_instances": len(selected), "num_groups": counts["groups"], "indexed_images": len(rows),
                "images_per_split": actual, "images_per_condition": dict(Counter(r["condition"] for r in rows)),
                "pairing": pairing, "resolution_hw": [512, 512], "configuration_sha256": run_sha,
                "normal_root": str(args.normal_root.resolve())})
            status["state"] = "CAPTURED"
            write_json(destination / "status.json", status)
            print(f"CAPTURED: {destination}; {len(rows)} images / {counts['groups']} groups; pairing {pairing}", flush=True)
    except BaseException as error:
        exit_code = 1
        status["state"] = "FAILED"
        status["error"] = f"{type(error).__name__}: {error}"
        write_json(destination / "status.json", status)
        traceback.print_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if app is not None:
            app.close()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
