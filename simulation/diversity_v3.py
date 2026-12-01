"""Diversity v3: 132-object manifest rules, family-aware splits, render jobs and pilot checks.

Pure Python (no Isaac Sim), so the rules are testable on CPU. The v2 capture modules are not
modified; the same make_capture_setup controls cameras, lights and the blocker.

Splits: train (12/class), val (3/class), dev_test (the 2 v2 test objects/class, a repeated
development benchmark) and final_test (5 new objects/class, untouched until all selections are
frozen). v2 train/val/test objects keep their roles as train/val/dev_test.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import random

import numpy as np

from simulation.dataset_protocol import BASE_SEED, CONDITIONS

CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
SPLITS_V3 = ("train", "val", "dev_test", "final_test")
TARGET_PER_CLASS = {"train": 12, "val": 3, "dev_test": 2, "final_test": 5}
NEW_PER_CLASS = {"train": 6, "val": 1, "final_test": 5}
STARTS_PER_SPLIT = {"train": 20, "val": 10, "dev_test": 10, "final_test": 10}
V2_SPLIT_ROLE = {"train": "train", "val": "val", "test": "dev_test"}
IDENTITY_FIELDS = ("instance_id", "uid", "source_sha256", "geometry_sha256", "family_id")
REQUIRED_FIELDS = ("instance_id", "uid", "class_name", "split", "family_id", "origin", "asset_path",
                   "source_asset", "source_sha256", "geometry_sha256", "usd_sha256", "license",
                   "pose_euler_xyz_deg", "normalization_max_dimension_m")
FINAL_TEST = "final_test"


def _author(item: dict) -> str:
    return (item.get("author_username") or item.get("author") or "").strip().lower()


def assign_families(instances: Sequence[dict], links: Iterable[Sequence[str]] = ()) -> dict[str, str]:
    """Union objects that share a geometry signature, an author, or an explicit link; return uid -> family_id.

    The family_id is the lexicographically smallest member uid, prefixed, so it is stable.
    """
    parent = {item["uid"]: item["uid"] for item in instances}

    def find(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    owners = {}
    for item in instances:
        value = item.get("geometry_sha256")
        if value:
            if value in owners:
                union(owners[value], item["uid"])
            else:
                owners[value] = item["uid"]
    # Same author links any pair that involves a new object. Pairs of two v2 objects are not
    # linked: the v2 split was frozen before families existed and must not change; such pairs
    # are reported by v2_author_overlaps() as documented exceptions.
    by_author = defaultdict(list)
    for item in instances:
        if _author(item):
            by_author[_author(item)].append(item)
    for items in by_author.values():
        for i, first in enumerate(items):
            for second in items[i + 1:]:
                if first.get("origin") == "v2" and second.get("origin") == "v2":
                    continue
                union(first["uid"], second["uid"])
    for group in links:
        members = [uid for uid in group if uid in parent]
        for other in members[1:]:
            union(members[0], other)
    return {uid: "family_" + find(uid)[:12] for uid in parent}


def v2_author_overlaps(instances: Sequence[dict]) -> list[dict]:
    """Pre-existing v2 objects by one author that sit in different v2 splits (not re-split)."""
    by_author = defaultdict(list)
    for item in instances:
        if item.get("origin") == "v2" and _author(item):
            by_author[_author(item)].append(item)
    return [{"author": author, "objects": [(i["instance_id"], i["split"]) for i in items]}
            for author, items in sorted(by_author.items()) if len({i["split"] for i in items}) > 1]


def assign_new_splits(new_items: Sequence[dict], families: dict[str, str], *, seed: int,
                      fixed: dict[str, str] | None = None) -> dict[str, str]:
    """Place whole families of new objects into final_test (5), val (1) and train (6) per class.

    ``fixed`` maps family_id -> split for families tied to an existing v2 object. Families with
    more than one member go to train, so every validation and final-test object is an
    independent singleton (a near-duplicate pair would count twice in a small test set).
    Remaining families are shuffled with ``seed`` and placed into a seeded random order of the
    splits that still have room. Raises if a class cannot be filled without breaking a family.
    """
    fixed = dict(fixed or {})
    rng = random.Random(seed)
    result = {}
    for cls in CLASS_NAMES:
        members = defaultdict(list)
        for item in new_items:
            if item["class_name"] == cls:
                members[families[item["uid"]]].append(item["uid"])
        capacity = dict(NEW_PER_CLASS)
        for family, uids in members.items():
            if len(uids) > 1 and family not in fixed:
                fixed[family] = "train"
        order = sorted(members)
        rng.shuffle(order)
        for family in sorted(order, key=lambda f: (f not in fixed, -len(members[f]))):
            size = len(members[family])
            if family in fixed:
                choices = [fixed[family]]
            else:
                choices = list(NEW_PER_CLASS)
                rng.shuffle(choices)
            target = next((s for s in choices if capacity.get(s, 0) >= size), None)
            if target is None:
                raise ValueError(f"Cannot place family {family} ({size} objects) for class {cls}")
            capacity[target] -= size
            for uid in members[family]:
                result[uid] = target
        if any(capacity.values()):
            raise ValueError(f"Class {cls} is short of new objects: remaining {capacity}")
    return result


def validate_manifest(manifest: dict, *, require_complete: bool = True) -> dict:
    """Check fields, class balance, split disjointness by every identity field and v2 roles.

    Returns per-class/split counts. ``require_complete=False`` reports shortfalls instead of
    raising, for documenting a partially filled manifest.
    """
    instances = manifest["instances"]
    for item in instances:
        missing = [key for key in REQUIRED_FIELDS if item.get(key) in (None, "", [])]
        if missing:
            raise ValueError(f"{item.get('instance_id')}: missing {missing}")
        if item["class_name"] not in CLASS_NAMES or item["split"] not in SPLITS_V3:
            raise ValueError(f"{item['instance_id']}: unknown class or split")
        if item["license"].get("slug") not in ("by", "cc0"):
            raise ValueError(f"{item['instance_id']}: license not CC BY or CC0")
        if item["origin"] == "v2" and V2_SPLIT_ROLE.get(item.get("v2_split")) != item["split"]:
            raise ValueError(f"{item['instance_id']}: a v2 object changed its split role")
        if item["origin"] != "v2" and item["split"] == "dev_test":
            raise ValueError(f"{item['instance_id']}: only v2 test objects form the development benchmark")
    for field in IDENTITY_FIELDS:
        owners = {}
        for item in instances:
            value = item[field]
            previous = owners.setdefault(value, (item["split"], item["instance_id"]))
            if field != "family_id" and previous[1] != item["instance_id"]:
                raise ValueError(f"Duplicate {field}: {value}")
            if previous[0] != item["split"]:
                raise ValueError(f"Split leakage via {field}: {value} in {previous[0]} and {item['split']}")
    # Same-author links to new objects: a new object may never share an author with an object in
    # another split (v2-only pairs are pre-existing exceptions, see v2_author_overlaps).
    authors = defaultdict(set)
    for item in instances:
        if item["origin"] != "v2" and _author(item):
            authors[_author(item)].add(item["split"])
    for item in instances:
        if item["origin"] == "v2" and _author(item) in authors:
            authors[_author(item)].add(item["split"])
    crossing = {a: sorted(s) for a, s in authors.items() if len(s) > 1}
    if crossing:
        raise ValueError(f"Author shared across splits by a new object: {crossing}")
    counts = Counter((item["class_name"], item["split"]) for item in instances)
    shortfall = {f"{c}/{s}": TARGET_PER_CLASS[s] - counts[c, s]
                 for c in CLASS_NAMES for s in SPLITS_V3 if counts[c, s] != TARGET_PER_CLASS[s]}
    if shortfall and require_complete:
        raise ValueError(f"Class balance differs from the target: {shortfall}")
    return {"counts": {f"{c}/{s}": counts[c, s] for c in CLASS_NAMES for s in SPLITS_V3},
            "total": len(instances), "shortfall": shortfall}


def final_test_instance_ids(manifest: dict) -> frozenset[str]:
    return frozenset(item["instance_id"] for item in manifest["instances"] if item["split"] == FINAL_TEST)


def new_object_jobs(instances: Sequence[dict], splits: Sequence[str]):
    """Render jobs for new objects: every start in its split, all three conditions, v2 seeding."""
    for item in instances:
        if item["origin"] == "v2" or item["split"] not in splits:
            continue
        count = STARTS_PER_SPLIT[item["split"]]
        for index in range(count):
            for condition in CONDITIONS:
                yield {"instance_id": item["instance_id"], "class_name": item["class_name"], "split": item["split"],
                       "start_index": index, "start_count": count, "seed": BASE_SEED + index, "condition": condition}


def group_id(job: dict) -> str:
    return f"{job['instance_id']}_start_{job['start_index']:03d}_{job['condition']}"


def verify_condition_pairs(rows: Iterable[dict]) -> dict:
    """Every shifted group must match its same-start normal group in poses, intrinsics and object pose."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    checked = Counter()
    for gid, members in groups.items():
        context = members[0]
        if context["condition"] == "iid_normal":
            continue
        key = f"{context['instance_id']}_start_{context['start_index']:03d}_iid_normal"
        if key not in groups:
            raise ValueError(f"No normal group for {gid}")
        a = sorted(members, key=lambda r: r["index"])
        b = sorted(groups[key], key=lambda r: r["index"])
        if len(a) != 6 or len(b) != 6:
            raise ValueError(f"Incomplete six-view group near {gid}")
        for left, right in zip(a, b):
            for field in ("view_id", "camera_position", "camera_orientation_wxyz", "camera_intrinsics"):
                if left[field] != right[field]:
                    raise ValueError(f"Pair mismatch in {field}: {gid}")
        scene, normal = context["scene_parameters"], b[0]["scene_parameters"]
        for field in ("object_world_matrix", "camera_radius_m", "normalization_scale", "resolution_hw"):
            if scene[field] != normal[field]:
                raise ValueError(f"Pair mismatch in scene {field}: {gid}")
        if context["condition"] == "low_light":
            if not scene["lighting"]["dome_intensity"] < normal["lighting"]["dome_intensity"] or scene["occluder"]["enabled"]:
                raise ValueError(f"Low-light group is not darker or has a blocker: {gid}")
        elif not scene["occluder"]["enabled"] or scene["lighting"] != normal["lighting"]:
            raise ValueError(f"Occlusion group lacks a blocker or changed the light: {gid}")
        checked[context["condition"]] += 1
    return dict(checked)


EDGE = 8


def foreground_mask(rgb: np.ndarray, tolerance: int = 6) -> np.ndarray:
    """Pixels that differ from the background of their own row.

    The renders have a horizon (uniform sky above, a darker floor gradient below), so the
    background is estimated per row as the median of the leftmost and rightmost EDGE pixels.
    """
    rgb = np.asarray(rgb, dtype=np.int16)
    edges = np.concatenate([rgb[:, :EDGE], rgb[:, -EDGE:]], axis=1)
    background = np.median(edges, axis=1)[:, None, :]
    return np.abs(rgb - background).max(axis=2) > tolerance


def view_visibility(rgb: np.ndarray, *, min_fraction: float = 0.0005, max_border_fraction: float = 0.02) -> dict:
    """Does the view contain the object, and does the object stay inside the frame?

    The border band sits just inside the columns used for the background estimate, plus the
    top rows; an object cut off by the frame shows up there.
    """
    mask = foreground_mask(rgb)
    band = slice(EDGE, 3 * EDGE)
    border = np.concatenate([mask[:, band].ravel(), mask[:, -3 * EDGE:-EDGE].ravel(), mask[:2 * EDGE].ravel()])
    fraction = float(mask.mean())
    border_fraction = float(border.mean())
    return {"foreground_fraction": fraction, "border_fraction": border_fraction,
            "visible": fraction >= min_fraction, "inside_frame": border_fraction <= max_border_fraction}
