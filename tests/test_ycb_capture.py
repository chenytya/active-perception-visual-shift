"""Small image-capture contract that does not require Isaac Sim to import."""

import json

import cv2
import numpy as np
import pytest

from policy.actions import Action


class TinyCameraEnvironment:
    def __init__(self) -> None:
        self.current_view_id = "FRONT"
        self.camera_position = (0.0, -2.0, 1.0)
        self.camera_orientation = (1.0, 0.0, 0.0, 0.0)
        self.reset_count = 0

    def reset(self) -> np.ndarray:
        self.reset_count += 1
        self.current_view_id = "FRONT"
        self.camera_position = (0.0, -2.0, 1.0)
        self.camera_orientation = (1.0, 0.0, 0.0, 0.0)
        return np.array([[[255, 0, 0]]], dtype=np.uint8)

    def step(self, action: Action) -> np.ndarray:
        views = {
            Action.LEFT: ("LEFT", (-2.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), [0, 255, 0]),
            Action.TOP: ("TOP", (0.0, 0.0, 2.0), (0.0, 1.0, 0.0, 0.0), [0, 0, 255]),
            Action.CLOSER: (
                "CLOSER", (0.0, -1.0, 1.0), (1.0, 0.0, 0.0, 0.0), [255, 255, 255]
            ),
        }
        self.current_view_id, self.camera_position, self.camera_orientation, color = views[action]
        return np.array([[color]], dtype=np.uint8)


def test_capture_saves_rgb_frames_and_view_metadata(tmp_path):
    from simulation.capture_episode import capture_episode

    env = TinyCameraEnvironment()
    metadata_path = capture_episode(
        env,
        (Action.LEFT, Action.TOP, Action.CLOSER),
        tmp_path,
        asset_uri="/Isaac/Props/YCB/Axis_Aligned/003_cracker_box.usd",
    )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert env.reset_count == 1
    assert metadata["asset_uri"].endswith("003_cracker_box.usd")
    assert [frame["view_id"] for frame in metadata["frames"]] == [
        "FRONT", "LEFT", "TOP", "CLOSER",
    ]
    assert [frame["action"] for frame in metadata["frames"]] == [
        None, "LEFT", "TOP", "CLOSER",
    ]
    assert metadata["frames"][1]["camera_position"] == [-2.0, 0.0, 1.0]
    assert [frame["camera_orientation_wxyz"] for frame in metadata["frames"]] == [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    assert metadata["coordinate_convention"] == {
        "world_up": "Z",
        "camera_forward": "-Z",
        "camera_up": "+Y",
        "quaternion_order": "wxyz",
    }
    assert len(list(tmp_path.glob("*.png"))) == 4
    first_image = cv2.imread(str(tmp_path / metadata["frames"][0]["image"]))
    assert first_image[0, 0].tolist() == [0, 0, 255]


def test_capture_rejects_an_episode_over_the_four_view_budget(tmp_path):
    from simulation.capture_episode import capture_episode

    env = TinyCameraEnvironment()
    with pytest.raises(ValueError, match="max_views"):
        capture_episode(env, (Action.LEFT,) * 4, tmp_path, asset_uri="x.usd")
    assert env.reset_count == 0
    assert list(tmp_path.iterdir()) == []


def test_failed_rerun_preserves_previous_complete_capture(tmp_path):
    from simulation.capture_episode import capture_episode

    capture_episode(
        TinyCameraEnvironment(), (Action.LEFT, Action.TOP), tmp_path, asset_uri="old.usd"
    )
    unrelated = tmp_path / "research_notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}

    class FailsAfterFirstFrame(TinyCameraEnvironment):
        def reset(self) -> np.ndarray:
            super().reset()
            return np.array([[[0, 0, 0]]], dtype=np.uint8)

        def step(self, action: Action) -> np.ndarray:
            if action == Action.TOP:
                raise RuntimeError("render failed")
            return super().step(action)

    with pytest.raises(RuntimeError, match="render failed"):
        capture_episode(
            FailsAfterFirstFrame(), (Action.LEFT, Action.TOP), tmp_path, asset_uri="new.usd"
        )
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()} == before
    assert not any(path.is_dir() for path in tmp_path.iterdir())


def test_capture_keeps_class_and_condition_with_the_camera_poses(tmp_path):
    from simulation.capture_episode import capture_episode

    context = {"instance_id": "mug_17", "class_name": "mug", "condition": "low_light", "seed": 11}
    path = capture_episode(TinyCameraEnvironment(), (), tmp_path, asset_uri="mug.usd", context=context)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["capture_context"] == context
    assert metadata["frames"][0]["camera_position"] == [0.0, -2.0, 1.0]
