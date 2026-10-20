"""Shifted train/validation job plan and normal-pair verification."""
import copy

import pytest

from simulation.dataset_protocol import BASE_SEED, group_jobs
from simulation.shifted_collection import (expected_shifted_counts, normal_group_id, shifted_group_jobs,
                                           verify_shifted_pairs)


def _instances():
    names = ("mug", "bottle", "can", "bowl", "camera", "laptop")
    return [{"instance_id": f"{split}_{name}", "class_name": name, "split": split}
            for name in names for split in ("train", "val", "test")]


def test_jobs_cover_train_val_shifts_and_match_normal_starts():
    instances = _instances()
    jobs = list(shifted_group_jobs(instances))
    assert len(jobs) == 6 * (20 + 10) * 2 == 360
    assert {j["split"] for j in jobs} == {"train", "val"} and {j["condition"] for j in jobs} == {"low_light", "partial_occlusion"}
    normal = {(j["instance_id"], j["start_index"]): j for j in group_jobs(instances) if j["condition"] == "iid_normal"}
    for job in jobs:
        match = normal[job["instance_id"], job["start_index"]]
        assert (job["seed"], job["start_count"], job["class_name"]) == (match["seed"], match["start_count"], match["class_name"])
        assert job["seed"] == BASE_SEED + job["start_index"]
    assert expected_shifted_counts(instances) == {"groups": 360, "images": 2160,
        "groups_per_split": {"train": 240, "val": 120}, "images_per_split": {"train": 1440, "val": 720}}
    assert normal_group_id(jobs[0]) == "train_mug_start_000_iid_normal"


LIGHTING = {"dome_intensity": 1000.0, "key_intensity": 1500.0}


def _rows(group_id, condition, split="train", dome=1000.0, blocker=False, **override):
    scene = {"object_world_matrix": [[1.0]], "object_center_m": [0, 0, 0.1], "object_rotation_xyz_degrees": [90, 0, 0],
             "normalization_scale": 0.02, "resolution_hw": [512, 512], "camera_radius_m": 1.2,
             "lighting": {**LIGHTING, "dome_intensity": dome}, "occluder": {"enabled": blocker}}
    base = {"group_id": group_id, "condition": condition, "split": split, "instance_id": "inst", "class_index": 0,
            "source_sha256": "s", "geometry_sha256": "g", "usd_sha256": "u", "seed": BASE_SEED, "start_index": 0,
            "scene_parameters": scene}
    rows = [dict(base, index=i, view_id=f"V{i}", camera_position=[i, 0, 0], camera_orientation_wxyz=[1, 0, 0, 0],
                 camera_intrinsics={"f": 20}) for i in range(6)]
    for row in rows:
        row.update(override)
    return rows


def test_pairs_accept_matched_shifts_and_reject_any_mismatch():
    normal = _rows("inst_start_000_iid_normal", "iid_normal")
    dark = _rows("inst_start_000_low_light", "low_light", dome=100.0)
    blocked = _rows("inst_start_000_partial_occlusion", "partial_occlusion", blocker=True)
    assert verify_shifted_pairs(dark + blocked, normal) == {"shifted_groups": 2, "conditions": {"low_light": 1, "partial_occlusion": 1}}
    broken = copy.deepcopy(dark)
    broken[3]["camera_position"] = [9, 9, 9]
    with pytest.raises(ValueError, match="camera_position"):
        verify_shifted_pairs(broken, normal)
    with pytest.raises(ValueError, match="not darker"):
        verify_shifted_pairs(_rows("inst_start_000_low_light", "low_light", dome=1000.0), normal)
    with pytest.raises(ValueError, match="lacks a blocker"):
        verify_shifted_pairs(_rows("inst_start_000_partial_occlusion", "partial_occlusion", blocker=False), normal)
    with pytest.raises(ValueError, match="No matched normal"):
        verify_shifted_pairs(dark, _rows("other_start_000_iid_normal", "iid_normal"))
    with pytest.raises(ValueError, match="Not a shifted"):
        verify_shifted_pairs(_rows("inst_start_000_iid_normal", "iid_normal"), normal)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_shifted_pairs(dark[:5], normal)
    changed = copy.deepcopy(blocked)
    changed[0]["scene_parameters"]["camera_radius_m"] = 2.0
    with pytest.raises(ValueError, match="camera_radius_m"):
        verify_shifted_pairs(changed, normal)
