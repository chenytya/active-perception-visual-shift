"""Write one short, reproducible RGB camera episode to disk."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, Sequence

import cv2
import numpy as np

from policy.actions import Action


class CaptureEnvironment(Protocol):
    current_view_id: str
    camera_position: tuple[float, float, float]
    camera_orientation: tuple[float, float, float, float]

    def reset(self) -> np.ndarray: ...

    def step(self, action: Action) -> np.ndarray: ...


def capture_episode(
    env: CaptureEnvironment,
    actions: Sequence[Action],
    output_dir: str | Path,
    *,
    asset_uri: str,
    max_views: int = 4,
    context: dict | None = None,
) -> Path:
    """Save the initial image and one image after each movement action."""
    if max_views < 1 or len(actions) + 1 > max_views:
        raise ValueError("actions exceed max_views")
    if any(not isinstance(action, Action) or action == Action.STOP for action in actions):
        raise ValueError("capture actions must be named camera movements")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metadata_path = destination / "capture.json"
    with TemporaryDirectory(prefix=".capture-", dir=destination) as temporary_dir:
        staging = Path(temporary_dir)
        frames: list[dict] = []

        def save_frame(image: np.ndarray, action: Action | None) -> None:
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError("camera image must be HxWx3 uint8 RGB")
            index = len(frames)
            image_name = f"frame_{index:02d}_{env.current_view_id.lower()}.png"
            image_path = staging / image_name
            if not cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not write {image_path}")
            frames.append({
                "index": index,
                "view_id": env.current_view_id,
                "action": action.value if action is not None else None,
                "camera_position": [float(value) for value in env.camera_position],
                "camera_orientation_wxyz": [float(value) for value in env.camera_orientation],
                "image": image_name,
                "rgb_shape": list(image.shape),
            })

        save_frame(env.reset(), None)
        for action in actions:
            save_frame(env.step(action), action)

        (staging / "capture.json").write_text(
            json.dumps({
                "asset_uri": asset_uri,
                "max_views": max_views,
                "capture_context": context or {},
                "coordinate_convention": {
                    "world_up": "Z",
                    "camera_forward": "-Z",
                    "camera_up": "+Y",
                    "quaternion_order": "wxyz",
                },
                "frames": frames,
            }, indent=2) + "\n",
            encoding="utf-8",
        )

        # The metadata is the complete-capture marker. Remove the old marker
        # before publishing any replacement image, then publish it last.
        metadata_path.unlink(missing_ok=True)
        for frame in frames:
            (staging / frame["image"]).replace(destination / frame["image"])
        (staging / "capture.json").replace(metadata_path)
    return metadata_path
