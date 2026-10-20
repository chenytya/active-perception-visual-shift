"""Fixed counts, physical start variety, and independently resumable six-view groups."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np


class OfflineCamera:
    asset_uri = "model.usd"
    camera_orientation = (1.0, 0.0, 0.0, 0.0)

    def configure_capture(self, setup):
        self.setup = setup

    @property
    def scene_parameters(self):
        return {"setup": asdict(self.setup), "camera_intrinsics": {"focal_length_mm": 20.0}}

    def capture_view(self, view_id):
        self.current_view_id = view_id
        index = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER").index(view_id)
        self.camera_position = (float(index), 0.0, 1.0)
        return np.full((8, 8, 3), [index * 30, 40, 50], dtype=np.uint8)

    def step(self, action):
        raise AssertionError("Offline collection must not consume recognition actions")

    def reset(self):
        raise AssertionError("Offline collection must not reset the recognition planner")


def test_fixed_plan_has_1200_groups_and_only_test_has_shifts():
    from simulation.dataset_protocol import group_jobs, expected_counts

    instances = [{"instance_id": f"{name}_{split}_{i}", "class_name": name, "split": split}
                 for name in ("mug", "bottle", "can", "bowl", "camera", "laptop")
                 for split, count in (("train", 6), ("val", 2), ("test", 2)) for i in range(count)]
    jobs = list(group_jobs(instances))
    counts = expected_counts(instances)
    assert len(jobs) == 1200
    assert counts["images_per_split"] == {"train": 4320, "val": 720, "test": 2160}
    assert all(job["condition"] == "iid_normal" for job in jobs if job["split"] != "test")


def test_twenty_starts_have_distinct_bearings_and_distances_and_match_conditions():
    from simulation.dataset_protocol import make_capture_setup

    setups = [make_capture_setup("model_a", 20261007 + i, "iid_normal", start_index=i, start_count=20)
              for i in range(20)]
    assert len({s.start_yaw_degrees for s in setups}) == 20
    assert len({s.radius_scale for s in setups}) == 20
    for i, normal in enumerate(setups):
        dark = make_capture_setup("model_a", 20261007+i, "low_light", start_index=i, start_count=20)
        assert dark.start_yaw_degrees == normal.start_yaw_degrees
        assert dark.radius_scale == normal.radius_scale


def test_group_writes_exactly_six_views_and_one_metadata_file(tmp_path):
    from simulation.dataset_collection import capture_group

    path = capture_group(OfflineCamera(), tmp_path / "group", context={"instance_id": "mug_a"},
                         configuration_sha256="config_a")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert [frame["view_id"] for frame in metadata["frames"]] == ["FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER"]
    assert len(list(path.parent.glob("*.png"))) == 6
    assert len(list(path.parent.glob("*.json"))) == 1
    assert not list(path.parent.glob("episode_*"))
    assert all(len(frame["camera_position"]) == 3 for frame in metadata["frames"])


def test_resume_requires_matching_config_and_intact_image_bytes(tmp_path):
    from simulation.dataset_collection import capture_group, verified_group

    path = capture_group(OfflineCamera(), tmp_path / "group", context={"instance_id": "mug_a"},
                         configuration_sha256="config_a")
    assert verified_group(path.parent, "config_a") is not None
    assert verified_group(path.parent, "config_b") is None
    (path.parent / "RIGHT.png").write_bytes(b"corrupted")
    assert verified_group(path.parent, "config_a") is None


def test_a_failed_capture_preserves_an_existing_completed_group(tmp_path):
    from simulation.dataset_collection import capture_group

    directory = tmp_path / "group"
    path = capture_group(OfflineCamera(), directory, context={"instance_id": "mug_a"}, configuration_sha256="old")
    before = {p.name:p.read_bytes() for p in directory.iterdir()}
    class FailedCamera(OfflineCamera):
        def capture_view(self, view_id):
            if view_id == "TOP": raise RuntimeError("render failure")
            return super().capture_view(view_id)
    import pytest
    with pytest.raises(RuntimeError, match="render failure"):
        capture_group(FailedCamera(), directory, context={"instance_id":"mug_a"}, configuration_sha256="new")
    assert {p.name:p.read_bytes() for p in directory.iterdir()} == before


def test_offline_capture_does_not_change_the_recognition_planners_budget():
    from simulation.isaac_ycb_environment import IsaacYcbEnvironment
    from simulation.camera_views import CameraViewPlanner
    import pytest

    env = IsaacYcbEnvironment.__new__(IsaacYcbEnvironment)
    env._planner = CameraViewPlanner()
    env._offline_view_id = None
    env._move_camera = lambda: None
    env._capture_rgb = lambda: np.zeros((1, 1, 3), dtype=np.uint8)
    for view in ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER"):
        assert env.capture_view(view).shape == (1, 1, 3)
    assert env._planner.history_mask == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError): env.capture_view("STOP")


def test_fixed_manifest_rejects_insufficient_models_despite_class_coverage():
    from simulation.dataset_protocol import validate_instances, MODELS_PER_CLASS, CLASS_NAMES
    import pytest

    instances = [{"instance_id":f"{name}_{split}","uid":f"{name}_{split}","class_name":name,"split":split,
                  "source_sha256":f"source_{name}_{split}","geometry_sha256":f"geo_{name}_{split}","asset_path":"x.usd"}
                 for name in CLASS_NAMES for split in ("train","val","test")]
    with pytest.raises(ValueError,match="Wrong instance counts"):
        validate_instances(instances,CLASS_NAMES,expected_per_class=MODELS_PER_CLASS)
