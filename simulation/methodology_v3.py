"""Methodology v3: object roles, the 24 development objects, manifest rules and render jobs.

Pure Python (no Isaac Sim). Roles and per-class counts:

- train: the 72 diversity-v3 training objects (12/class), unchanged; the policy-training pool.
- recognizer_val: 12 new objects (2/class); recognizer early stopping and checkpoint selection only.
- calibration: 12 new objects (2/class); temperature scaling only.
- policy_val: the 18 diversity-v3 validation objects (3/class); BC checkpoint selection and
  checkpoint/update selection within each PPO variant only (all four PPO variants are kept as
  separate experimental conditions).
- dev_test: the 12 v2 test objects (repeated development benchmark); evaluation only.
- final_test: the 30 diversity-v3 final-test objects (already used three times); evaluation only.

Training and every selection role use Normal renders only; low light and partial occlusion are
evaluation conditions. The 24 development objects are rendered with the unchanged v2 renderer,
Normal condition only, 10 starts each (like validation). Rendered and prepared data keep the
historical split labels of their objects (DATA_SPLIT: policy_val objects are labelled ``val``,
dev_test objects ``test``).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from simulation.dataset_protocol import BASE_SEED

CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
SPLITS = ("train", "recognizer_val", "calibration", "policy_val", "dev_test", "final_test")
DEVELOPMENT_SPLITS = ("recognizer_val", "calibration")
SELECTION_ROLES = {"recognizer_val": "recognizer early stopping and checkpoint selection",
                   "calibration": "recognizer temperature scaling",
                   "policy_val": "BC checkpoint selection and checkpoint/update selection within each PPO variant"}
TARGET_PER_CLASS = {"train": 12, "recognizer_val": 2, "calibration": 2, "policy_val": 3, "dev_test": 2, "final_test": 5}
ROLE_FROM_DIVERSITY = {"train": "train", "val": "policy_val", "dev_test": "dev_test", "final_test": "final_test"}
DATA_SPLIT = {"train": "train", "recognizer_val": "recognizer_val", "calibration": "calibration",
              "policy_val": "val", "dev_test": "test", "final_test": "final_test"}
NORMAL_ONLY_ROLES = ("train", "recognizer_val", "calibration", "policy_val")
DEVELOPMENT_STARTS = 10
DEVELOPMENT_CONDITIONS = ("iid_normal",)
ORIGIN = "methodology_v3"
IDENTITY_FIELDS = ("instance_id", "uid", "source_sha256", "geometry_sha256", "family_id")
REQUIRED_FIELDS = ("instance_id", "uid", "class_name", "split", "family_id", "origin", "asset_path",
                   "source_asset", "source_sha256", "geometry_sha256", "usd_sha256", "license",
                   "pose_euler_xyz_deg", "normalization_max_dimension_m")


def _author(item: dict) -> str:
    return (item.get("author_username") or item.get("author") or "").strip().lower()


def validate_manifest(manifest: dict, diversity_manifest: dict | None = None) -> dict:
    """Check fields, roles, class balance and object disjointness across all six roles.

    With ``diversity_manifest``, every diversity-v3 object must be present with its mapped role
    (val -> policy_val) and unchanged identity; the 72 training objects stay exactly the same.
    Returns per-class/role counts.
    """
    instances = manifest["instances"]
    for item in instances:
        missing = [key for key in REQUIRED_FIELDS if item.get(key) in (None, "", [])]
        if missing:
            raise ValueError(f"{item.get('instance_id')}: missing {missing}")
        if item["class_name"] not in CLASS_NAMES or item["split"] not in SPLITS:
            raise ValueError(f"{item['instance_id']}: unknown class or split")
        if item["license"].get("slug") not in ("by", "cc0"):
            raise ValueError(f"{item['instance_id']}: license not CC BY or CC0")
        if (item["origin"] == ORIGIN) != (item["split"] in DEVELOPMENT_SPLITS):
            raise ValueError(f"{item['instance_id']}: only the new methodology-v3 objects form recognizer_val and calibration")
    for field in IDENTITY_FIELDS:
        owners = {}
        for item in instances:
            previous = owners.setdefault(item[field], (item["split"], item["instance_id"]))
            if field != "family_id" and previous[1] != item["instance_id"]:
                raise ValueError(f"Duplicate {field}: {item[field]}")
            if previous[0] != item["split"]:
                raise ValueError(f"Object leakage via {field}: {item[field]} in {previous[0]} and {item['split']}")
    new_authors = {_author(i) for i in instances if i["origin"] == ORIGIN and _author(i)}
    crossing = defaultdict(set)
    for item in instances:
        if _author(item) in new_authors:
            crossing[_author(item)].add(item["split"])
    crossing = {a: sorted(s) for a, s in crossing.items() if len(s) > 1}
    if crossing:
        raise ValueError(f"A development object shares an author with another role: {crossing}")
    if diversity_manifest is not None:
        old = {i["instance_id"]: i for i in diversity_manifest["instances"]}
        here = {i["instance_id"]: i for i in instances if i["origin"] != ORIGIN}
        if set(old) != set(here):
            raise ValueError("The diversity-v3 objects must all be kept, and no other non-development object added")
        for iid, item in here.items():
            if item["split"] != ROLE_FROM_DIVERSITY[old[iid]["split"]]:
                raise ValueError(f"{iid}: role changed from diversity-v3 {old[iid]['split']}")
            for field in ("uid", "class_name", "source_sha256", "geometry_sha256", "usd_sha256", "family_id",
                          "pose_euler_xyz_deg", "normalization_max_dimension_m"):
                if item[field] != old[iid][field]:
                    raise ValueError(f"{iid}: {field} changed from diversity v3")
    counts = Counter((item["class_name"], item["split"]) for item in instances)
    shortfall = {f"{c}/{s}": TARGET_PER_CLASS[s] - counts[c, s]
                 for c in CLASS_NAMES for s in SPLITS if counts[c, s] != TARGET_PER_CLASS[s]}
    if shortfall:
        raise ValueError(f"Class balance differs from the target: {shortfall}")
    return {"counts": {f"{c}/{s}": counts[c, s] for c in CLASS_NAMES for s in SPLITS}, "total": len(instances)}


def instance_ids(manifest: dict, role: str) -> frozenset[str]:
    if role not in SPLITS:
        raise ValueError(f"Unknown role: {role}")
    return frozenset(i["instance_id"] for i in manifest["instances"] if i["split"] == role)


def development_jobs(instances: Sequence[dict]):
    """Render jobs for the development objects: 10 starts, Normal only, the v2/diversity seeding."""
    for item in instances:
        if item["origin"] != ORIGIN or item["split"] not in DEVELOPMENT_SPLITS:
            continue
        for index in range(DEVELOPMENT_STARTS):
            for condition in DEVELOPMENT_CONDITIONS:
                yield {"instance_id": item["instance_id"], "class_name": item["class_name"], "split": item["split"],
                       "start_index": index, "start_count": DEVELOPMENT_STARTS, "seed": BASE_SEED + index,
                       "condition": condition}
