"""Real episode files and their unique-view index with a tiny CPU camera."""

from dataclasses import asdict
import json

import cv2
import numpy as np

from policy.actions import Action


class TinyCollectionCamera:
    asset_uri = "test_object.usd"
    camera_position = (0.0, -1.0, 0.5)
    camera_orientation = (1.0, 0.0, 0.0, 0.0)

    def configure_capture(self, setup):
        self.setup = setup

    @property
    def scene_parameters(self):
        return {"setup": asdict(self.setup)}

    def reset(self):
        self.current_view_id = "FRONT"
        return np.full((3, 3, 3), [255, 0, 0], dtype=np.uint8)

    def step(self, action):
        self.current_view_id = action.value
        return np.full((3, 3, 3), [0, 255, 0], dtype=np.uint8)

    def capture_view(self, view_id):
        self.current_view_id = view_id
        return np.full((3, 3, 3), [0, 255, 0], dtype=np.uint8)


def test_offline_group_indexes_six_views_without_recognition_episodes(tmp_path):
    from simulation.dataset_collection import collect_instance

    instance = {"instance_id": "mug_a", "class_name": "mug", "split": "test", "uid": "a"}
    rows = collect_instance(TinyCollectionCamera(), instance, tmp_path, class_index=0,
                            seeds=(11,), conditions=("iid_normal",))
    assert [row["view_id"] for row in rows] == ["FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER"]
    assert len({row["image"] for row in rows}) == 6
    assert len(list(tmp_path.rglob("*.png"))) == 6
    for row in rows:
        image = cv2.imread(str(tmp_path / row["image"]))
        assert image.shape == (3, 3, 3)
        assert row["instance_id"] == "mug_a"
        assert row["split"] == "test"
        assert row["class_index"] == 0
    for path in tmp_path.rglob("metadata.json"):
        episode = json.loads(path.read_text(encoding="utf-8"))
        assert len(episode["frames"]) == 6
        assert episode["recognition_max_views"] == 4
        assert episode["capture_context"]["instance_id"] == "mug_a"


def test_image_rows_keep_paired_starts_and_separate_shift_labels(tmp_path):
    from simulation.dataset_collection import collect_instance

    instance = {"instance_id": "mug_a", "class_name": "mug", "split": "train", "uid": "a"}
    rows = collect_instance(TinyCollectionCamera(), instance, tmp_path, class_index=0,
                            seeds=(11,), conditions=("iid_normal", "low_light", "partial_occlusion"))
    assert len(rows) == 18
    fronts = [row for row in rows if row["view_id"] == "FRONT"]
    assert [row["condition"] for row in fronts] == ["iid_normal", "low_light", "partial_occlusion"]
    setups = [row["scene_parameters"]["setup"] for row in fronts]
    assert len({setup["start_yaw_degrees"] for setup in setups}) == 1
    assert [setup["light_scale"] for setup in setups] == [1.0, 0.1, 1.0]
