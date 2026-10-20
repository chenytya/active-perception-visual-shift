"""Render the 24 methodology-v3 development objects (Normal only) and finalize/check the result.

Rendering runs inside Isaac Sim (D:/IsaacSim/6.1.0/python.bat) through the diversity-v3 render
loop, unchanged: the v2 renderer, the same six views, camera distances, normalization, resolution,
background and Normal lighting. Each object gets 10 starts (like validation) in the iid_normal
condition only; the objects differ from earlier data only by instance. Use --classes to keep each
Isaac session small. --finalize (project venv) builds dataset_index.jsonl and quality_report.json
(counts, labels, scale, six-view visibility, Normal-only conditions, role leakage).
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import collect_diversity_v3 as base  # noqa: E402
from simulation.asset_integrity import capture_software_fingerprint  # noqa: E402
from simulation.dataset_collection import canonical_sha256, metadata_rows, verified_group  # noqa: E402
from simulation.diversity_v3 import group_id, view_visibility  # noqa: E402
from simulation.methodology_v3 import (CLASS_NAMES, DEVELOPMENT_CONDITIONS, DEVELOPMENT_SPLITS, ORIGIN,  # noqa: E402
                                       development_jobs, validate_manifest)

BUNDLE = Path("D:/robot_rl/YCB_Camera_Demo")
EXTRA_DEPENDENCIES = base.EXTRA_DEPENDENCIES + ("simulation/methodology_v3.py", "scripts/collect_methodology_v3.py")


def plan(manifest):
    instances = [i for i in manifest["instances"] if i["origin"] == ORIGIN and i["split"] in DEVELOPMENT_SPLITS]
    return instances, list(development_jobs(instances))


def recipe_for(args, manifest, instances):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    software = capture_software_fingerprint(ROOT) | {name: base.sha256_file(ROOT / name) for name in EXTRA_DEPENDENCIES}
    return {"config": config, "manifest_sha256": base.sha256_file(args.manifest), "group": "development",
            "conditions": list(DEVELOPMENT_CONDITIONS), "instances": [base.render_identity(i) for i in instances],
            "software_sha256": software, "mode": "methodology_v3_development"}


def finalize(args, manifest, instances, jobs, run_sha):
    import numpy as np
    from PIL import Image
    rows, missing = [], []
    by_id = {i["instance_id"]: i for i in instances}
    for job in jobs:
        directory = base.directory_for(args.output_dir, job)
        fingerprint = canonical_sha256({"run": run_sha, "instance": base.render_identity(by_id[job["instance_id"]]), "job": job})
        metadata = verified_group(directory, fingerprint)
        if metadata is None:
            missing.append(group_id(job))
            continue
        rows.extend(metadata_rows(metadata, directory, args.output_dir))
    if missing:
        raise SystemExit(f"{len(missing)} groups missing or unverified, e.g. {missing[:3]}")
    labels, scale_errors, leakage, shifted = Counter(), [], [], []
    for row in rows:
        item = by_id.get(row["instance_id"])
        if item is None or item["split"] != row["split"]:
            leakage.append(row["group_id"])
            continue
        if row["condition"] not in DEVELOPMENT_CONDITIONS:
            shifted.append(row["group_id"])
        labels[(row["class_index"] == CLASS_NAMES.index(item["class_name"])) and row["class_name"] == item["class_name"]] += 1
        size = max(row["scene_parameters"]["object_size_m"])
        if abs(size - item["normalization_max_dimension_m"]) > 1e-3:
            scale_errors.append((row["group_id"], size))
    visibility, worst = defaultdict(Counter), []
    for row in rows:
        check = view_visibility(np.asarray(Image.open(args.output_dir / row["image"]).convert("RGB")))
        visibility[row["view_id"]]["views"] += 1
        visibility[row["view_id"]]["visible"] += check["visible"]
        visibility[row["view_id"]]["inside_frame"] += check["inside_frame"]
        if not check["visible"]:
            worst.append((row["group_id"], row["view_id"], round(check["foreground_fraction"], 5)))
    with (args.output_dir / "dataset_index.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "group": "development", "configuration_sha256": run_sha, "groups": len(rows) // 6, "images": len(rows),
        "images_per_split_condition": {f"{s}/{c}": n for (s, c), n in sorted(Counter((r["split"], r["condition"]) for r in rows).items())},
        "objects": len({r["instance_id"] for r in rows}),
        "objects_per_split_class": {f"{s}/{c}": n for (s, c), n in sorted(Counter((i["split"], i["class_name"]) for i in instances).items())},
        "labels_correct": labels[True], "labels_wrong": labels[False],
        "scale_errors": scale_errors[:20], "scale_error_count": len(scale_errors),
        "split_leakage_groups": leakage[:20], "split_leakage_count": len(leakage),
        "non_normal_groups": shifted[:20], "non_normal_group_count": len(shifted) // 6 if shifted else 0,
        "visibility": {v: dict(n) for v, n in sorted(visibility.items())},
        "views_without_visible_object": worst[:50], "views_without_visible_object_count": len(worst),
    }
    base.write_json(args.output_dir / "quality_report.json", report)
    print(json.dumps({k: report[k] for k in ("groups", "images", "objects", "labels_wrong", "scale_error_count",
                                             "split_leakage_count", "non_normal_group_count", "views_without_visible_object_count")}, indent=1))
    if report["labels_wrong"] or scale_errors or leakage or shifted:
        raise SystemExit("Quality checks failed; see quality_report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--manifest", type=Path, default=BUNDLE / "assets/frozen_assets_methodology_v3.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/collection_v2.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASS_NAMES)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    diversity = json.loads((args.bundle / "assets/frozen_assets_diversity_v3.json").read_text(encoding="utf-8"))
    validate_manifest(manifest, diversity)
    instances, jobs = plan(manifest)
    recipe = recipe_for(args, manifest, instances)
    run_sha = canonical_sha256(recipe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output_dir / "run_recipe.json"
    if recipe_path.exists():
        if json.loads(recipe_path.read_text(encoding="utf-8"))["configuration_sha256"] != run_sha:
            raise SystemExit("Configuration/source changed. Use a new output directory.")
    else:
        base.write_json(recipe_path, {"configuration_sha256": run_sha, **recipe})
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if args.finalize:
        finalize(args, manifest, instances, jobs, run_sha)
    else:
        base.render(args, manifest, instances, jobs, run_sha)


if __name__ == "__main__":
    main()
