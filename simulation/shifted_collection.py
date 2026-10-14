"""Real low-light and partial-occlusion renders of train/validation instances.

The v2 collection rendered the two shifts only for the unseen test instances.
This plan renders them for the 36 training and 12 validation instances at the
very same starts (instance identity, seed and start index select the camera),
so every shifted group has a matched normal-light group, and a pairing check
compares poses, intrinsics and object matrices against the v2 index.
Kept separate from ``dataset_protocol`` so the frozen v2 capture fingerprint is
unchanged.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from simulation.dataset_protocol import BASE_SEED, STARTS_PER_SPLIT

SHIFT_SPLITS = ("train", "val")
SHIFT_CONDITIONS = ("low_light", "partial_occlusion")
PAIR_SCENE_KEYS = ("object_world_matrix", "object_center_m", "object_rotation_xyz_degrees",
                   "normalization_scale", "resolution_hw", "camera_radius_m")


def shifted_group_jobs(instances: Sequence[dict]):
    """One job per train/validation instance, start and shifted condition."""
    for instance in instances:
        if instance["split"] not in SHIFT_SPLITS:
            continue
        count = STARTS_PER_SPLIT[instance["split"]]
        for index in range(count):
            for condition in SHIFT_CONDITIONS:
                yield {"instance_id": instance["instance_id"], "class_name": instance["class_name"],
                       "split": instance["split"], "start_index": index, "start_count": count,
                       "seed": BASE_SEED + index, "condition": condition}


def normal_group_id(job: dict) -> str:
    return f"{job['instance_id']}_start_{job['start_index']:03d}_iid_normal"


def expected_shifted_counts(instances: Sequence[dict]) -> dict:
    jobs = list(shifted_group_jobs(instances))
    return {"groups": len(jobs), "images": 6 * len(jobs),
            "groups_per_split": dict(Counter(job["split"] for job in jobs)),
            "images_per_split": {split: 6 * sum(job["split"] == split for job in jobs) for split in SHIFT_SPLITS}}


def _by_group(rows: Iterable[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    return groups


def verify_shifted_pairs(shifted_rows: Iterable[dict], normal_rows: Iterable[dict]) -> dict:
    """Require every shifted group to match its normal group in everything but light and blocker."""
    normal = _by_group(normal_rows)
    shifted = _by_group(shifted_rows)
    checked = 0
    for group_id, rows in shifted.items():
        context = rows[0]
        if context["condition"] not in SHIFT_CONDITIONS or context["split"] not in SHIFT_SPLITS:
            raise ValueError(f"Not a shifted train/val group: {group_id}")
        key = normal_group_id(context)
        if key not in normal:
            raise ValueError(f"No matched normal group for {group_id}")
        reference = normal[key]
        if len(rows) != 6 or len(reference) != 6:
            raise ValueError(f"Incomplete six-view group: {group_id}")
        ordered, ordered_ref = (sorted(g, key=lambda r: r["index"]) for g in (rows, reference))
        for left, right in zip(ordered, ordered_ref):
            for field in ("view_id", "camera_position", "camera_orientation_wxyz", "camera_intrinsics"):
                if left[field] != right[field]:
                    raise ValueError(f"Pair mismatch in {field}: {group_id}")
        for field in ("instance_id", "class_index", "source_sha256", "geometry_sha256", "usd_sha256", "seed", "start_index"):
            if context[field] != reference[0][field]:
                raise ValueError(f"Pair mismatch in {field}: {group_id}")
        shifted_scene, normal_scene = context["scene_parameters"], reference[0]["scene_parameters"]
        for field in PAIR_SCENE_KEYS:
            if shifted_scene[field] != normal_scene[field]:
                raise ValueError(f"Pair mismatch in scene {field}: {group_id}")
        lighting, occluder = shifted_scene["lighting"], shifted_scene["occluder"]
        if context["condition"] == "low_light":
            if not lighting["dome_intensity"] < normal_scene["lighting"]["dome_intensity"] or occluder["enabled"]:
                raise ValueError(f"Low-light group is not darker or has a blocker: {group_id}")
        elif not occluder["enabled"] or lighting != normal_scene["lighting"]:
            raise ValueError(f"Occlusion group lacks a blocker or changed the light: {group_id}")
        checked += 1
    return {"shifted_groups": checked, "conditions": dict(Counter(g[0]["condition"] for g in shifted.values()))}
