"""Stage every rendered image as Parquet shards for the Hugging Face dataset (nothing is uploaded).

Replaces the per-PNG image-folder layout (scripts/build_hf_dataset.py), whose file count grows with
every collection, with a few hundred-MB Parquet shards per split. Sources: the v2 collection, the
v4 real shifted train/val renders, the diversity-v3 train/val and final-test renders, and the
methodology-v3 development objects. Splits are the methodology-v3 object roles (train, policy_val,
recognizer_val, calibration, dev_test, final_test), read from the frozen manifest; every image is
checked against its recorded SHA-256 before it is packed. Writes data/<split>-*.parquet and a
dataset card with per-model attribution.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_hf_dataset import CLASS_NAMES, VIEW_IDS, metadata_row, rows_from, sha256  # noqa: E402

DEMO = Path("D:/robot_rl/YCB_Camera_Demo")
SOURCES = (("v2", DEMO / "outputs/six_class_v2_7200_20261007"),
           ("v4_shifted_trainval", DEMO / "outputs/shifted_trainval_20261013"),
           ("diversity_v3_trainval", DEMO / "outputs/diversity_v3_trainval_20261019"),
           ("diversity_v3_final_test", DEMO / "outputs/diversity_v3_final_test_20261019"),
           ("methodology_v3_development", DEMO / "outputs/methodology_v3_development_balanced_20261020"))
ROLES = ("train", "policy_val", "recognizer_val", "calibration", "dev_test", "final_test")
CONDITIONS = ("iid_normal", "low_light", "partial_occlusion")
SHARD_BYTES = 250_000_000


def features():
    from datasets import ClassLabel, Features, Image, Sequence, Value
    return Features({
        "image": Image(), "label": ClassLabel(names=list(CLASS_NAMES)), "class_name": Value("string"),
        "role": Value("string"), "instance_id": Value("string"), "source_uid": Value("string"),
        "family_id": Value("string"), "release": Value("string"), "condition": Value("string"),
        "view_id": Value("string"), "scene_id": Value("string"), "start_index": Value("int32"), "seed": Value("int64"),
        "camera_position_m": Sequence(Value("float64")), "camera_orientation_wxyz": Sequence(Value("float64")),
        "camera_radius_m": Value("float64"), "start_yaw_degrees": Value("float64"), "light_scale": Value("float64"),
        "occlusion_enabled": Value("bool"), "image_sha256": Value("string")})


def collect(manifest):
    """Every image row with its role; raises on unknown objects, role mismatches or duplicates."""
    objects = {i["instance_id"]: i for i in manifest["instances"]}
    rows, seen = defaultdict(list), set()
    for release, root in SOURCES:
        for row in rows_from(root):
            item = objects.get(row["instance_id"])
            if item is None:
                raise SystemExit(f"{release}: {row['instance_id']} is not in the methodology-v3 manifest")
            if item["data_split"] != row["split"]:
                raise SystemExit(f"{release}: {row['instance_id']} has split {row['split']}, manifest says {item['data_split']}")
            key = (row["instance_id"], row["start_index"], row["condition"], row["view_id"])
            if key in seen:
                raise SystemExit(f"Duplicate image {key}")
            seen.add(key)
            record = metadata_row(row, None)
            record.pop("file_name")
            record.update(role=item["split"], family_id=item["family_id"], release=release, path=root / row["image"])
            rows[item["split"]].append(record)
    for role in rows:
        rows[role].sort(key=lambda r: (r["scene_id"], CONDITIONS.index(r["condition"]), VIEW_IDS.index(r["view_id"])))
    return rows


def write_split(role, records, out, verify=True):
    from datasets import Dataset

    def generate():
        for record in records:
            data = record["path"].read_bytes()
            if verify and hashlib.sha256(data).hexdigest() != record["image_sha256"]:
                raise ValueError(f"Hash mismatch: {record['path']}")
            yield {**{k: v for k, v in record.items() if k != "path"}, "image": {"bytes": data, "path": record["path"].name}}

    dataset = Dataset.from_generator(generate, features=features())
    size = sum(r["path"].stat().st_size for r in records)
    shards = max(1, math.ceil(size / SHARD_BYTES))
    names = []
    for index in range(shards):
        name = f"data/{role}-{index:05d}-of-{shards:05d}.parquet"
        dataset.shard(shards, index, contiguous=True).to_parquet(str(out / name))
        names.append(name)
    return names


def attribution(manifest):
    lines = ["| Class | Role | Model | Author | License | Source |", "| --- | --- | --- | --- | --- | --- |"]
    for item in sorted(manifest["instances"], key=lambda i: (CLASS_NAMES.index(i["class_name"]), ROLES.index(i["split"]), i["uid"])):
        name = (item.get("name") or item["uid"]).replace("|", "/").strip()
        license_record = item["license"]
        lines.append(f"| {item['class_name']} | {item['split']} | {name} | {item.get('author') or 'unknown'} | "
                     f"[{license_record.get('label', license_record.get('slug'))}]({license_record.get('url', '')}) | "
                     f"[{item['uid']}]({item.get('source_url', '')}) |")
    return "\n".join(lines)


def card(rows, manifest, repo_name, shard_names):
    counts = {role: Counter(r["condition"] for r in rows[role]) for role in ROLES}
    objects = Counter(i["split"] for i in manifest["instances"])
    total = sum(len(rows[r]) for r in ROLES)
    scenes = sum(len({(r["scene_id"], r["condition"]) for r in rows[role]}) for role in ROLES)
    use = {"train": "recognizer training; policy-training pool", "policy_val": "BC checkpoint selection; update selection within each PPO variant",
           "recognizer_val": "recognizer early stopping / checkpoint selection", "calibration": "temperature scaling only",
           "dev_test": "evaluation (repeated development benchmark)", "final_test": "evaluation only (see note)"}
    table = "\n".join(f"| `{role}` | {objects[role]} | " + " | ".join(f"{counts[role][c]:,}" for c in CONDITIONS)
                      + f" | {len(rows[role]):,} | {use[role]} |" for role in ROLES)
    yaml_files = "\n".join(f"  - split: {role}\n    path: data/{role}-*.parquet" for role in ROLES)
    licenses = Counter(i["license"].get("label", i["license"].get("slug")) for i in manifest["instances"])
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
{yaml_files}
---

# {repo_name}

Rendered RGB images for closed-set **active object recognition**: one movable camera chooses which
named view of an object to look at next. Every scene is a group of six 512×512 views of one object,
rendered in **NVIDIA Isaac Sim 6.1.0**, under normal light, low light or partial occlusion.

- **{total:,} images**, **{scenes:,} scenes**, **{len(manifest['instances'])} independent 3D models** (Objaverse-LVIS).
- Six classes: `mug`, `bottle`, `can`, `bowl`, `camera`, `laptop` (label index in this order).
- Splits are **object roles** (methodology v3 of the project): no model appears in two splits.

| Split | Models | Normal light | Low light | Partial occlusion | Images | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
{table}

In the project's methodology-v3 protocol, training and every selection use **Normal light only**;
the low-light and occlusion renders of `train` and `policy_val` are kept for other studies, and the
shifted conditions are evaluation conditions for `dev_test` and `final_test`. `recognizer_val` and
`calibration` (24 models added in 2026-10) exist in Normal light only. **Note on `final_test`:** these
30 models were held out until 2026-10-19 and have since been evaluated several times by the project;
they are not an untouched test set any more.

## Scenes and views

Each scene fixes one object pose and a start bearing and distance. The six views are named absolute
camera poses: `FRONT` (the start), `LEFT`, `RIGHT`, `BACK` at the same radius, `TOP` above, and
`CLOSER` on the `FRONT` bearing at half the radius. Group the six views of a scene by `scene_id`
(and `condition`). Shifted scenes are **paired**: a low-light or occluded scene has exactly the same
object, start, camera poses and intrinsics as the normal scene with the same `scene_id`; only the
lights (scaled to 10%, auto-exposure off) or a fixed blocker change. Models have 20 starts in
`train` and 10 in every other split.

## Fields

`image`, `label`, `class_name`, `role`, `instance_id`, `source_uid` (Objaverse UID), `family_id`
(near-duplicate family; never shared across roles), `release` (which collection rendered it),
`condition` (`iid_normal`, `low_light`, `partial_occlusion`), `view_id`, `scene_id`, `start_index`,
`seed`, `camera_position_m`, `camera_orientation_wxyz` (world frame, Z up), `camera_radius_m`,
`start_yaw_degrees`, `light_scale`, `occlusion_enabled`, `image_sha256`.

```python
from datasets import load_dataset
ds = load_dataset("{repo_name}")                        # all roles
train = load_dataset("{repo_name}", split="train").filter(lambda r: r["condition"] == "iid_normal")
```

Storage: {len(shard_names)} Parquet shards under `data/` (images embedded), so new collections add a
few files rather than thousands. The earlier per-PNG layout (train/validation/test folders,
v2 + v4 renders only) is in this repository's history.

## How it was made

Models come from Objaverse-LVIS (CC BY / CC0 only), were screened for duplicate geometry and
author families, converted to USD, normalized to a 0.25 m largest dimension and visually accepted
before any split was frozen. Images were rendered headless with RTX rendering, no anti-aliasing and
fixed exposure; every image's SHA-256 is recorded. Collection, quality reports and the experiments
are in the project repository (`chenytya/active-perception-inspection`).

## Intended use and limitations

Research on view selection, multi-view recognition and robustness to lighting and occlusion.
Synthetic renders on a plain background; one severity per shift; 2–5 test models per class, so
per-condition estimates move by several points per model.

## License and attribution

The images are renders of third-party 3D models and are released under **CC BY 4.0**. Each source
model keeps its own license ({', '.join(f'{v} × {k}' for k, v in licenses.items())}). When you use this
dataset, credit the model authors below and Objaverse:

> Deitke et al., *Objaverse: A Universe of Annotated 3D Objects*, CVPR 2023. Objaverse is released under ODC-By v1.0.

{attribution(manifest)}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEMO / "hf_upload/six_view_active_perception_parquet")
    parser.add_argument("--repo-name", default="hahaws777/six-view-active-perception")
    parser.add_argument("--manifest", type=Path, default=DEMO / "assets/frozen_assets_methodology_v3.json")
    args = parser.parse_args()
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; use a new staging directory")
    (out / "data").mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = collect(manifest)
    shard_names = []
    for role in ROLES:
        shard_names += write_split(role, rows[role], out)
        print(f"{role}: {len(rows[role]):,} images", flush=True)
    (out / "README.md").write_text(card(rows, manifest, args.repo_name, shard_names), encoding="utf-8")
    summary = dict(images=sum(len(rows[r]) for r in ROLES), by_role={r: len(rows[r]) for r in ROLES},
                   by_role_condition={f"{r}/{c}": n for r in ROLES for c, n in sorted(Counter(x["condition"] for x in rows[r]).items())},
                   by_release=dict(Counter(x["release"] for r in ROLES for x in rows[r])), shards=shard_names,
                   staged_bytes=sum((out / n).stat().st_size for n in shard_names), verified_hashes=True)
    (out / "staging_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("images", "by_role", "staged_bytes")}, indent=1))


if __name__ == "__main__":
    main()
