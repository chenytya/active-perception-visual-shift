"""Independent offline six-view groups, atomic metadata, and verified resumption."""
from collections.abc import Callable, Sequence
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from simulation.dataset_protocol import CONDITIONS, OFFLINE_VIEWS, SEEDS, SCHEMA_VERSION, make_capture_setup


def canonical_sha256(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def verified_group(directory: Path, configuration_sha256: str) -> dict | None:
    path = directory / "metadata.json"
    if not path.is_file():
        return None
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("state") != "COMPLETE" or metadata.get("schema_version") != SCHEMA_VERSION:
            return None
        if metadata.get("configuration_sha256") != configuration_sha256:
            return None
        payload = dict(metadata)
        recorded_payload_hash = payload.pop("payload_sha256", None)
        if recorded_payload_hash != canonical_sha256(payload):
            return None
        frames = metadata["frames"]
        if [frame["view_id"] for frame in frames] != list(OFFLINE_VIEWS):
            return None
        if {path.name for path in directory.glob("*.png")} != {view+".png" for view in OFFLINE_VIEWS}:
            return None
        for frame in frames:
            if frame["image"] != frame["view_id"] + ".png":
                return None
            image_path = directory / frame["image"]
            data = image_path.read_bytes()
            if hashlib.sha256(data).hexdigest() != frame["image_sha256"]:
                return None
            bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or list(bgr.shape) != frame["rgb_shape"]:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != frame["pixel_sha256"]:
                return None
            pose = frame["camera_position"] + frame["camera_orientation_wxyz"]
            if len(pose) != 7 or not np.all(np.isfinite(pose)):
                return None
        return metadata
    except (OSError, ValueError, KeyError, TypeError):
        return None


def capture_group(env, directory: Path, *, context: dict, configuration_sha256: str) -> Path:
    """Capture directly, without recognition reset/step or observation budget."""
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".six-view-", dir=directory.parent) as temporary:
        staging = Path(temporary)
        frames = []
        for index, view in enumerate(OFFLINE_VIEWS):
            image = env.capture_view(view)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected HxWx3 uint8 RGB image")
            filename = view + ".png"
            path = staging / filename
            if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Failed writing {path}")
            actual = getattr(env, "actual_camera_pose", None)
            position, orientation = actual if actual is not None else (env.camera_position, env.camera_orientation)
            frames.append({"index": index, "view_id": view, "image": filename,
                           "camera_position": [float(v) for v in position],
                           "camera_orientation_wxyz": [float(v) for v in orientation],
                           "camera_intrinsics": context.get("scene_parameters", {}).get("camera_intrinsics", {}),
                           "rgb_shape": list(image.shape),
                           "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
        metadata = {"schema_version": SCHEMA_VERSION, "state": "COMPLETE",
                    "configuration_sha256": configuration_sha256,
                    "capture_context": context, "frames": frames,
                    "collection_kind": "offline_candidate_view_bank", "recognition_max_views": 4}
        metadata["payload_sha256"] = canonical_sha256(metadata)
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        directory.mkdir(parents=True, exist_ok=True)
        unexpected = {p.name for p in directory.glob("*.png")} - {view+".png" for view in OFFLINE_VIEWS}
        if unexpected:
            raise ValueError(f"Unexpected images in owned group directory: {unexpected}")
        (directory / "metadata.json").unlink(missing_ok=True)
        for frame in frames:
            (staging / frame["image"]).replace(directory / frame["image"])
        (staging / "metadata.json").replace(directory / "metadata.json")
    return directory / "metadata.json"


def metadata_rows(metadata: dict, directory: Path, output_root: Path) -> list[dict]:
    context = metadata["capture_context"]
    return [{**context, **frame,
             "image": (directory / frame["image"]).relative_to(output_root).as_posix(),
             "capture_metadata": (directory / "metadata.json").relative_to(output_root).as_posix()}
            for frame in metadata["frames"]]


def collect_instance(env, instance: dict, output_root: Path, *, class_index: int,
                     seeds: Sequence[int] = SEEDS, conditions: Sequence[str] = CONDITIONS,
                     on_scene_complete: Callable[[list[dict]], None] | None = None) -> list[dict]:
    """Small helper; the production CLI uses the fixed v2 job plan."""
    rows = []
    for start_index, seed in enumerate(seeds):
        for condition in conditions:
            env.configure_capture(make_capture_setup(instance["instance_id"], seed, condition))
            context = {"instance_id":instance["instance_id"], "source_uid":instance["uid"],
                       "class_name":instance["class_name"], "class_index":class_index,
                       "split":instance["split"], "condition":condition, "seed":seed,
                       "start_index":start_index, "scene_parameters":env.scene_parameters}
            directory = output_root / instance["split"] / instance["class_name"] / instance["instance_id"] / f"start_{start_index:03d}" / condition
            path = capture_group(env, directory, context=context, configuration_sha256=canonical_sha256(context))
            new_rows = metadata_rows(json.loads(path.read_text(encoding="utf-8")), directory, output_root)
            rows.extend(new_rows)
            if on_scene_complete is not None:
                on_scene_complete(new_rows)
    return rows
