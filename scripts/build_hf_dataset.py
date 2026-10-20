"""Stage the rendered six-view dataset as a Hugging Face image-folder dataset.

Combines the v2 collection (normal-light train/val, three conditions for test)
with the real shifted train/val renders into ``train/``, ``validation/`` and
``test/`` folders, each with a ``metadata.jsonl`` that ``datasets`` reads
directly. Images are hard-linked when possible (no extra disk use) and every
staged file is checked against its recorded SHA-256. Writes a dataset card with
per-model attribution. Nothing is uploaded by this script.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil

DEMO = Path("D:/robot_rl/YCB_Camera_Demo")
SOURCES = (DEMO / "outputs/six_class_v2_7200_20261007", DEMO / "outputs/shifted_trainval_20261013")
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows_from(root):
    text = (root / "dataset_index.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def metadata_row(row, file_name):
    scene = row["scene_parameters"]
    setup = scene["setup"]
    return {
        "file_name": file_name,
        "label": CLASS_NAMES.index(row["class_name"]),
        "class_name": row["class_name"],
        "instance_id": row["instance_id"],
        "source_uid": row["source_uid"],
        "condition": row["condition"],
        "view_id": row["view_id"],
        "scene_id": f"{row['instance_id']}_start_{row['start_index']:03d}",
        "start_index": row["start_index"],
        "seed": row["seed"],
        "camera_position_m": row["camera_position"],
        "camera_orientation_wxyz": row["camera_orientation_wxyz"],
        "camera_radius_m": scene["camera_radius_m"],
        "start_yaw_degrees": setup["start_yaw_degrees"],
        "light_scale": setup["light_scale"],
        "occlusion_enabled": setup["occlusion_enabled"],
        "image_sha256": row["image_sha256"],
    }


def place(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return "existing"
    try:
        os.link(source, destination)
        return "linked"
    except OSError:
        shutil.copy2(source, destination)
        return "copied"


def attribution_table(instances):
    lines = ["| Class | Split | Model | Author | License | Source |", "| --- | --- | --- | --- | --- | --- |"]
    for item in sorted(instances, key=lambda i: (CLASS_NAMES.index(i["class_name"]), i["split"], i["uid"])):
        name = item["name"].replace("|", "/").strip() or item["uid"]
        author = item.get("author") or "unknown"
        license_label = item["license"].get("label", "")
        license_url = item["license"].get("url", "")
        lines.append(f"| {item['class_name']} | {SPLIT_NAMES[item['split']]} | {name} | {author} | "
                     f"[{license_label}]({license_url}) | [{item['uid']}]({item['source_url']}) |")
    return "\n".join(lines)


def card(counts, instances, repo_name):
    by_split = counts["by_split"]
    by_condition = counts["by_split_condition"]
    licenses = Counter(i["license"].get("label") for i in instances)

    def row(split):
        return " | ".join(str(by_condition.get((split, c), 0)) for c in ("iid_normal", "low_light", "partial_occlusion"))

    return f"""---
license: cc-by-4.0
task_categories:
- image-classification
tags:
- active-perception
- next-best-view
- multi-view
- isaac-sim
- robotics
- distribution-shift
pretty_name: Six-View Active Perception
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: train/**
  - split: validation
    path: validation/**
  - split: test
    path: test/**
---

# {repo_name}

Rendered RGB images for closed-set **active object recognition**: one movable camera
chooses which named view of an object to look at next. Every scene is a group of six
512×512 views of one object, rendered in **NVIDIA Isaac Sim 6.1.0**, under normal light,
low light, or partial occlusion.

- **{counts['images']:,} images**, **{counts['scenes']:,} scenes**, **60 independent 3D models**.
- Six classes: `mug`, `bottle`, `can`, `bowl`, `camera`, `laptop` (label index in this order).
- Splits are by **object instance**: each class has 6 train, 2 validation and 2 test models,
  and no model appears in two splits. Test models are unseen during training.

| Split | Normal light | Low light | Partial occlusion | Images | Models |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | {row('train')} | {by_split['train']:,} | 36 |
| validation | {row('validation')} | {by_split['validation']:,} | 12 |
| test | {row('test')} | {by_split['test']:,} | 12 |

## Scenes and views

Each scene fixes one object pose and a start bearing and distance. The six views are named
absolute camera poses around the object: `FRONT` (the start), `LEFT`, `RIGHT`, `BACK` at the
same radius, `TOP` above it, and `CLOSER` on the `FRONT` bearing at half the radius. Use
`scene_id` to regroup the six views of a scene.

The shifted conditions are **paired**: a low-light or occluded scene uses exactly the same
object, start, camera poses and intrinsics as the normal-light scene with the same
`scene_id`; only the lighting (both lights scaled to 10%, auto-exposure off) or a fixed
blocker in front of the object changes. Each model has 20 starts in train and 10 in
validation and test.

## Fields (`metadata.jsonl`)

`file_name`, `label`, `class_name`, `instance_id`, `source_uid` (Objaverse UID),
`condition` (`iid_normal`, `low_light`, `partial_occlusion`), `view_id`, `scene_id`,
`start_index`, `seed`, `camera_position_m`, `camera_orientation_wxyz` (world frame, Z up),
`camera_radius_m`, `start_yaw_degrees`, `light_scale`, `occlusion_enabled`, `image_sha256`.

```python
from datasets import load_dataset
ds = load_dataset("{repo_name}")
sample = ds["test"][0]  # PIL image plus the fields above
```

## How it was made

Models come from Objaverse-LVIS, were screened for duplicate geometry, converted to USD,
normalized to a 0.25 m largest dimension, and visually accepted before the split was frozen.
Images were rendered headless with RTX rendering, no anti-aliasing and fixed exposure.
Collection, pairing checks and the experiments using this data are in the project repository
(`chenytya/active-perception-inspection`).

## Intended use and limitations

Intended for research on view selection, multi-view recognition and robustness to lighting
and occlusion. Limitations: only 60 objects and 2 test objects per class, so per-condition
estimates move by several points per object; scenes are synthetic renders with a plain
background; low light and occlusion each have one severity.

## License and attribution

The images are renders of third-party 3D models and are released under **CC BY 4.0**. Each
source model keeps its own license ({', '.join(f'{v} × {k}' for k, v in licenses.items())}).
When you use this dataset, credit the model authors below and Objaverse:

> Deitke et al., *Objaverse: A Universe of Annotated 3D Objects*, CVPR 2023.
> Objaverse is released under ODC-By v1.0.

{attribution_table(instances)}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEMO / "hf_upload/six_view_active_perception")
    parser.add_argument("--repo-name", default="six-view-active-perception")
    parser.add_argument("--verify", action="store_true", help="re-hash every staged image")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    metadata = {name: [] for name in SPLIT_NAMES.values()}
    actions, seen = Counter(), set()
    for root in SOURCES:
        for row in rows_from(root):
            split = SPLIT_NAMES[row["split"]]
            relative = Path(row["image"]).relative_to(row["split"]).as_posix()
            if (split, relative) in seen:
                raise ValueError(f"Duplicate image path: {split}/{relative}")
            seen.add((split, relative))
            destination = out / split / relative
            actions[place(root / row["image"], destination)] += 1
            if args.verify and sha256(destination) != row["image_sha256"]:
                raise ValueError(f"Hash mismatch: {destination}")
            metadata[split].append(metadata_row(row, relative))
    for split, rows in metadata.items():
        with open(out / split / "metadata.jsonl", "w", encoding="utf-8", newline="\n") as stream:
            for row in sorted(rows, key=lambda r: r["file_name"]):
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    instances = json.loads((DEMO / "assets/frozen_assets_v2.json").read_text(encoding="utf-8"))["instances"]
    counts = {"images": sum(len(r) for r in metadata.values()),
              "scenes": sum(len({r["scene_id"] + r["condition"] for r in rows}) for rows in metadata.values()),
              "by_split": {s: len(r) for s, r in metadata.items()},
              "by_split_condition": Counter((s, r["condition"]) for s, rows in metadata.items() for r in rows)}
    (out / "README.md").write_text(card(counts, instances, args.repo_name), encoding="utf-8")
    summary = {"images": counts["images"], "scenes": counts["scenes"], "by_split": counts["by_split"],
               "by_split_condition": {f"{s}/{c}": n for (s, c), n in sorted(counts["by_split_condition"].items())},
               "file_actions": dict(actions), "verified_hashes": bool(args.verify), "output": str(out)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
