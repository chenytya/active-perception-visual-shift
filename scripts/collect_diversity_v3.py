"""Render the new diversity-v3 objects (normal, low light, occlusion) and finalize/check the result.

Rendering runs inside Isaac Sim (D:/IsaacSim/6.1.0/python.bat) with the unchanged v2 renderer and
camera/light/blocker settings; use --classes to keep each Isaac session small. Final-test objects
are rendered into their own output folder (--group final_test). --finalize runs with the project
venv: it builds dataset_index.jsonl and the quality report (counts, labels, scale, six-view
visibility, condition pairing, split leakage). --pilot renders 1 training object per class at two
starts for the pre-collection checks.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from simulation.asset_integrity import capture_software_fingerprint, verify_asset_bundle  # noqa: E402
from simulation.dataset_collection import canonical_sha256, capture_group, metadata_rows, verified_group  # noqa: E402
from simulation.dataset_protocol import make_capture_setup  # noqa: E402
from simulation.diversity_v3 import (CLASS_NAMES, group_id, new_object_jobs, validate_manifest,  # noqa: E402
                                     verify_condition_pairs, view_visibility)

BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
GROUP_SPLITS = {"trainval": ("train", "val"), "final_test": ("final_test",)}
EXTRA_DEPENDENCIES = ("simulation/diversity_v3.py", "scripts/collect_diversity_v3.py")
PILOT_STARTS = 2


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_identity(instance):
    return {key: instance[key] for key in ("instance_id", "uid", "class_name", "source_sha256", "usd_sha256",
            "geometry_sha256", "pose_euler_xyz_deg", "normalization_max_dimension_m")}


def plan(manifest, group, pilot):
    instances = [i for i in manifest["instances"] if i["origin"] != "v2" and i["split"] in GROUP_SPLITS[group]]
    if pilot:
        if group != "trainval":
            raise SystemExit("The pilot uses training objects only; final-test objects stay untouched")
        instances = [next(i for i in instances if i["class_name"] == c and i["split"] == "train") for c in CLASS_NAMES]
    jobs = [j for j in new_object_jobs(instances, GROUP_SPLITS[group]) if not pilot or j["start_index"] < PILOT_STARTS]
    return instances, jobs


def directory_for(root, job):
    return root / job["split"] / job["class_name"] / job["instance_id"] / f"start_{job['start_index']:03d}" / job["condition"]


def recipe_for(args, manifest, instances):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    software = capture_software_fingerprint(ROOT) | {name: sha256_file(ROOT / name) for name in EXTRA_DEPENDENCIES}
    return {"config": config, "manifest_sha256": sha256_file(args.manifest), "group": args.group, "pilot": bool(args.pilot),
            "pilot_starts": PILOT_STARTS if args.pilot else None,
            "instances": [render_identity(i) for i in instances], "software_sha256": software, "mode": "diversity_v3"}


def render(args, manifest, instances, jobs, run_sha):
    bundle = args.bundle.resolve()
    selected = [i for i in instances if not args.classes or i["class_name"] in args.classes]
    by_instance = defaultdict(list)
    for job in jobs:
        by_instance[job["instance_id"]].append(job)
    app = None
    done = saved = 0
    try:
        for number, instance in enumerate(selected, 1):
            usd, source = bundle / instance["asset_path"], bundle / instance["source_asset"]
            if sha256_file(usd) != instance["usd_sha256"] or sha256_file(source) != instance["source_sha256"]:
                raise ValueError("Asset checksum changed: " + instance["instance_id"])
            verify_asset_bundle(instance, bundle)
            env = None
            for job in by_instance[instance["instance_id"]]:
                directory = directory_for(args.output_dir, job)
                fingerprint = canonical_sha256({"run": run_sha, "instance": render_identity(instance), "job": job})
                if verified_group(directory, fingerprint) is not None:
                    done += 1
                    continue
                if app is None:
                    from isaacsim import SimulationApp
                    app = SimulationApp({"headless": True, "anti_aliasing": 0})
                    import carb.settings
                    carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
                if env is None:
                    from simulation.isaac_ycb_environment import IsaacYcbEnvironment
                    print(f"[asset {number}/{len(selected)}] {instance['class_name']} {instance['split']}: {instance['name']}", flush=True)
                    env = IsaacYcbEnvironment(app, usd.as_posix(), resolution=(512, 512),
                        normalization_max_dimension_m=instance["normalization_max_dimension_m"],
                        pose_euler_xyz_deg=tuple(instance["pose_euler_xyz_deg"]), tight_mesh_bounds=True)
                env.configure_capture(make_capture_setup(instance["instance_id"], job["seed"], job["condition"],
                                      start_index=job["start_index"], start_count=job["start_count"]))
                context = {**job, "class_index": CLASS_NAMES.index(instance["class_name"]), "source_uid": instance["uid"],
                           "source_sha256": instance["source_sha256"], "geometry_sha256": instance["geometry_sha256"],
                           "usd_sha256": instance["usd_sha256"], "family_id": instance["family_id"],
                           "simulator": "Isaac Sim 6.1.0", "scene_parameters": env.scene_parameters, "group_id": group_id(job)}
                capture_group(env, directory, context=context, configuration_sha256=fingerprint)
                if verified_group(directory, fingerprint) is None:
                    raise RuntimeError("New group failed verification: " + str(directory))
                saved += 1
                done += 1
                print(f"[group] {instance['class_name']} {instance['instance_id'][-8:]} {job['split']} start={job['start_index']} {job['condition']} SAVED", flush=True)
            if env is not None:
                env.close()
                app.update()
        print(f"RENDERED batch: {saved} new groups, {done} verified groups for classes {args.classes or 'all'}", flush=True)
    finally:
        if app is not None:
            app.close()


def finalize(args, manifest, instances, jobs, run_sha):
    import numpy as np
    from PIL import Image
    rows, missing = [], []
    by_id = {i["instance_id"]: i for i in instances}
    for job in jobs:
        directory = directory_for(args.output_dir, job)
        fingerprint = canonical_sha256({"run": run_sha, "instance": render_identity(by_id[job["instance_id"]]), "job": job})
        metadata = verified_group(directory, fingerprint)
        if metadata is None:
            missing.append(group_id(job))
            continue
        rows.extend(metadata_rows(metadata, directory, args.output_dir))
    if missing:
        raise SystemExit(f"{len(missing)} groups missing or unverified, e.g. {missing[:3]}")
    allowed = {i["instance_id"]: i for i in manifest["instances"] if i["split"] in GROUP_SPLITS[args.group]}
    labels = Counter()
    scale_errors, leakage = [], []
    for row in rows:
        item = allowed.get(row["instance_id"])
        if item is None or item["split"] != row["split"]:
            leakage.append(row["group_id"])
            continue
        labels[(row["class_index"] == CLASS_NAMES.index(item["class_name"])) and row["class_name"] == item["class_name"]] += 1
        size = max(row["scene_parameters"]["object_size_m"])
        if abs(size - item["normalization_max_dimension_m"]) > 1e-3:
            scale_errors.append((row["group_id"], size))
    pairing = verify_condition_pairs(rows)
    visibility = defaultdict(lambda: Counter())
    worst = []
    for row in rows:
        rgb = np.asarray(Image.open(args.output_dir / row["image"]).convert("RGB"))
        check = view_visibility(rgb)
        key = (row["condition"], row["view_id"])
        visibility[key]["views"] += 1
        visibility[key]["visible"] += check["visible"]
        if row["condition"] == "iid_normal":
            visibility[key]["inside_frame"] += check["inside_frame"]
        if not check["visible"]:
            worst.append((row["group_id"], row["view_id"], round(check["foreground_fraction"], 5)))
    index = args.output_dir / "dataset_index.jsonl"
    with index.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "group": args.group, "pilot": bool(args.pilot), "configuration_sha256": run_sha,
        "groups": len(rows) // 6, "images": len(rows),
        "images_per_split_condition": {f"{s}/{c}": n for (s, c), n in sorted(Counter((r["split"], r["condition"]) for r in rows).items())},
        "objects": len({r["instance_id"] for r in rows}),
        "labels_correct": labels[True], "labels_wrong": labels[False],
        "scale_errors": scale_errors[:20], "scale_error_count": len(scale_errors),
        "split_leakage_groups": leakage[:20], "split_leakage_count": len(leakage),
        "pairing": pairing,
        "visibility": {f"{c}/{v}": dict(n) for (c, v), n in sorted(visibility.items())},
        "views_without_visible_object": worst[:50], "views_without_visible_object_count": len(worst),
    }
    write_json(args.output_dir / "quality_report.json", report)
    print(json.dumps({k: report[k] for k in ("groups", "images", "objects", "labels_wrong", "scale_error_count",
                                             "split_leakage_count", "pairing", "views_without_visible_object_count")}, indent=1))
    if report["labels_wrong"] or scale_errors or leakage:
        raise SystemExit("Quality checks failed; see quality_report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--manifest", type=Path, default=BUNDLE / "assets/frozen_assets_diversity_v3.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/collection_v2.yaml")
    parser.add_argument("--group", choices=sorted(GROUP_SPLITS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASS_NAMES)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    instances, jobs = plan(manifest, args.group, args.pilot)
    recipe = recipe_for(args, manifest, instances)
    run_sha = canonical_sha256(recipe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output_dir / "run_recipe.json"
    if recipe_path.exists():
        if json.loads(recipe_path.read_text(encoding="utf-8"))["configuration_sha256"] != run_sha:
            raise SystemExit("Configuration/source changed. Use a new output directory.")
    else:
        write_json(recipe_path, {"configuration_sha256": run_sha, **recipe})
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        if args.finalize:
            finalize(args, manifest, instances, jobs, run_sha)
        else:
            render(args, manifest, instances, jobs, run_sha)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
