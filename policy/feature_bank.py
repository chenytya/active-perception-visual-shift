"""Checked frozen-recognizer outputs for the six-view offline policy experiment."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import numbers
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from vision.dataset import (ALL_SPLITS, CLASS_NAMES, CONDITIONS, FINAL_TEST_SPLIT, SPLITS, SYNTHETIC_CONDITIONS,
                            VIEW_IDS, FinalTestAccessError, PreparedImageDataset, file_sha256)
from vision.inference import ResNet18Recognizer

MANIFEST_NAME = "feature_bank_manifest.json"
SCHEMA_VERSION = 1
ARRAY_SHAPES = {"probabilities": (6, 6), "embeddings": (6, 512), "positions": (6, 3), "radii": ()}
CODE_DEPENDENCIES = (
    "policy/feature_bank.py", "vision/model.py", "vision/inference.py",
    "vision/preprocessing.py", "vision/dataset.py",
)


def _canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _relative_path(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    windows, posix = PureWindowsPath(value), PurePosixPath(value)
    return not windows.drive and not windows.root and not posix.is_absolute() and ".." not in windows.parts


def _check_groups(groups: list):
    ids, scenes, paths = set(), set(), set()
    identities = {key: {} for key in ("instance_id", "source_uid", "source_sha256", "geometry_sha256")}
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Group metadata must be dictionaries")
        required = ("group_id", "class_index", "class_name", "instance_id", "split", "condition",
                    "start_index", "seed", "images", "source_root")
        if any(key not in group for key in required):
            raise ValueError("Group metadata is incomplete")
        if (not isinstance(group["class_index"], numbers.Integral)
                or isinstance(group["class_index"], bool)
                or not 0 <= group["class_index"] < len(CLASS_NAMES)
                or CLASS_NAMES[group["class_index"]] != group["class_name"]):
            raise ValueError("Group class index must use the fixed six-class order")
        if group["split"] not in ALL_SPLITS or group["condition"] not in CONDITIONS + SYNTHETIC_CONDITIONS:
            raise ValueError("Unknown group split or condition")
        if group["split"] in ("test", FINAL_TEST_SPLIT) and group["condition"] in SYNTHETIC_CONDITIONS:
            raise ValueError("Test groups must be real renders, never synthetic shifts")
        if (not isinstance(group["start_index"], numbers.Integral) or group["start_index"] < 0
                or not isinstance(group["seed"], numbers.Integral)):
            raise ValueError("Group start index and seed must be integers")
        for key in ("group_id", "instance_id", "source_root"):
            if not isinstance(group[key], str) or not group[key]:
                raise ValueError(f"Group metadata requires a nonempty {key}")
        if group.get("view_ids", list(VIEW_IDS)) != list(VIEW_IDS):
            raise ValueError("Group views must follow FRONT, LEFT, RIGHT, TOP, BACK, CLOSER")
        if not isinstance(group["images"], list) or len(group["images"]) != len(VIEW_IDS):
            raise ValueError("Group must have exactly six source images")
        for view_id, image in zip(VIEW_IDS, group["images"]):
            if not _relative_path(image) or PureWindowsPath(image).stem != view_id:
                raise ValueError("Group source image path or view order is invalid")
            key = (group["source_root"], image)
            if key in paths:
                raise ValueError("Duplicate source image across groups")
            paths.add(key)
        scene = (group["instance_id"], group["start_index"], group["condition"])
        if group["group_id"] in ids or scene in scenes:
            raise ValueError("Duplicate group or scene identity")
        ids.add(group["group_id"])
        scenes.add(scene)
        for field, seen in identities.items():
            value = group.get(field)
            if value is None and field != "instance_id":
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"Invalid group identity: {field}")
            current = (group["split"], group["instance_id"], group["class_name"])
            previous = seen.setdefault(value, current)
            if previous[0] != current[0]:
                raise ValueError(f"Cross-split identity leakage via {field}")
            if previous != current:
                raise ValueError(f"Inconsistent group identity via {field}")
        # Also reject NaN in nested scene parameters and camera provenance.
        try:
            json.dumps(group, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ValueError("Group metadata must contain finite JSON values") from error


@dataclass
class FeatureBank:
    groups: list
    probabilities: np.ndarray
    embeddings: np.ndarray
    positions: np.ndarray
    radii: np.ndarray
    manifest: dict

    def __post_init__(self):
        self.groups = copy.deepcopy(list(self.groups))
        self.manifest = copy.deepcopy(self.manifest)
        if not isinstance(self.manifest.get("fingerprint"), str) or not self.manifest["fingerprint"]:
            raise ValueError("Feature bank requires a fingerprint")
        _check_groups(self.groups)
        for name, trailing in ARRAY_SHAPES.items():
            array = getattr(self, name)
            if not isinstance(array, np.ndarray) or array.dtype != np.float32:
                raise ValueError(f"{name} must be a float32 NumPy array")
            if array.shape != (len(self.groups), *trailing) or not np.isfinite(array).all():
                raise ValueError(f"Invalid {name} shape or nonfinite values")
        if (np.any(self.probabilities < 0) or np.any(self.probabilities > 1)
                or not np.allclose(self.probabilities.sum(axis=2), 1, atol=1e-5, rtol=0)):
            raise ValueError("Class probabilities must be nonnegative and normalized")
        if np.any(self.radii <= 0):
            raise ValueError("Camera radii must be positive")
        for name in ARRAY_SHAPES:
            getattr(self, name).setflags(write=False)

    @property
    def fingerprint(self) -> str:
        return self.manifest["fingerprint"]

    def __len__(self):
        return len(self.groups)

    def for_split(self, split: str, *, allow_final_test: bool = False) -> "FeatureBank":
        if split == FINAL_TEST_SPLIT and not allow_final_test:
            raise FinalTestAccessError("The final-test split requires allow_final_test=True")
        if split not in ALL_SPLITS:
            raise ValueError(f"Unknown split: {split}")
        indices = np.asarray([index for index, group in enumerate(self.groups) if group["split"] == split],
                             dtype=np.int64)
        return FeatureBank([self.groups[index] for index in indices],
                           **{name: getattr(self, name)[indices] for name in ARRAY_SHAPES},
                           manifest=self.manifest)


def _checked_file(root: Path, record: dict) -> Path:
    name = record.get("path")
    if not _relative_path(name):
        raise ValueError("Invalid cache file path")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Missing or escaping cache file")
    if file_sha256(path) != record.get("sha256"):
        raise ValueError(f"Feature bank file hash mismatch: {name}")
    return path


def load_feature_bank(output_dir) -> FeatureBank:
    root = Path(output_dir).resolve()
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("state") != "COMPLETE"
            or manifest.get("class_names") != list(CLASS_NAMES)
            or manifest.get("view_ids") != list(VIEW_IDS)):
        raise ValueError("Unsupported or incomplete feature-bank schema")
    if manifest.get("fingerprint") != _canonical_hash(manifest.get("recipe")):
        raise ValueError("Feature bank recipe fingerprint mismatch")
    expected_files = {*ARRAY_SHAPES, "groups"}
    if set(manifest.get("files", {})) != expected_files:
        raise ValueError("Incomplete feature-bank file manifest")
    arrays = {name: np.load(_checked_file(root, manifest["files"][name]), allow_pickle=False)
              for name in ARRAY_SHAPES}
    groups = json.loads(_checked_file(root, manifest["files"]["groups"]).read_text(encoding="utf-8"))
    bank = FeatureBank(groups, **arrays, manifest=manifest)
    if (manifest.get("group_count") != len(bank)
            or manifest.get("counts") != {split: sum(g["split"] == split for g in bank.groups)
                                          for split in SPLITS + ((FINAL_TEST_SPLIT,) if FINAL_TEST_SPLIT in manifest.get("counts", {}) else ())}):
        raise ValueError("Feature bank group counts disagree with metadata")
    for name in ARRAY_SHAPES:
        record = manifest["files"][name]
        if record.get("shape") != list(arrays[name].shape) or record.get("dtype") != "float32":
            raise ValueError(f"Feature bank {name} schema mismatch")
    return bank


def _group_prepared_rows(datasets: dict, source_root: str):
    groups, references, positions, radii = [], {}, [], []
    for split, dataset in datasets.items():
        by_group = {}
        for index, row in enumerate(dataset.rows):
            if row.get("split") != split or not isinstance(row.get("group_id"), str):
                raise ValueError("Prepared row has invalid group identity or split")
            by_group.setdefault(row["group_id"], []).append((index, row))
        for group_id, indexed in by_group.items():
            if len(indexed) != 6 or {row["view_id"] for _, row in indexed} != set(VIEW_IDS):
                raise ValueError(f"Incomplete or duplicate views in group {group_id}")
            ordered = sorted(indexed, key=lambda pair: VIEW_IDS.index(pair[1]["view_id"]))
            rows = [row for _, row in ordered]
            per_view_fields = {"index", "view_id", "image", "camera_position", "camera_orientation_wxyz",
                               "camera_intrinsics", "rgb_shape", "image_sha256", "pixel_sha256", "preparation_index"}
            common = {key: value for key, value in rows[0].items() if key not in per_view_fields}
            for row in rows[1:]:
                if {key: value for key, value in row.items() if key not in per_view_fields} != common:
                    raise ValueError(f"Conflicting metadata inside group {group_id}")
                if row.get("camera_intrinsics") != rows[0].get("camera_intrinsics"):
                    raise ValueError(f"Conflicting camera intrinsics inside group {group_id}")
            for field in ("source_uid", "source_sha256", "geometry_sha256"):
                if not isinstance(common.get(field), str) or not common[field]:
                    raise ValueError(f"Missing source identity in group {group_id}: {field}")
            try:
                radius = float(common["scene_parameters"]["camera_radius_m"])
                xyz = np.asarray([row["camera_position"] for row in rows], dtype=np.float32)
                quaternions = np.asarray([row["camera_orientation_wxyz"] for row in rows], dtype=np.float64)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid camera metadata in group {group_id}") from error
            if (not math.isfinite(radius) or radius <= 0 or xyz.shape != (6, 3)
                    or not np.isfinite(xyz).all() or quaternions.shape != (6, 4)
                    or not np.isfinite(quaternions).all()
                    or not np.allclose(np.linalg.norm(quaternions, axis=1), 1, atol=1e-4, rtol=0)):
                raise ValueError(f"Invalid camera pose or radius in group {group_id}")
            group = dict(common, source_root=source_root, view_ids=list(VIEW_IDS),
                         images=[row["image"] for row in rows],
                         image_sha256=[row["image_sha256"] for row in rows],
                         pixel_sha256=[row["pixel_sha256"] for row in rows],
                         camera_orientations_wxyz=quaternions.tolist(),
                         camera_intrinsics=rows[0]["camera_intrinsics"])
            group_index = len(groups)
            groups.append(group)
            positions.append(xyz)
            radii.append(radius)
            for view_index, (row_index, _) in enumerate(ordered):
                references[split, row_index] = (group_index, view_index)
    _check_groups(groups)
    if not groups:
        raise ValueError("Prepared dataset contains no six-view groups")
    return groups, references, np.asarray(positions, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def _recipe(prepared_dir: Path, checkpoint_path: Path, calibration_path: Path, *, device: str, batch_size: int):
    from torchvision import __version__ as torchvision_version

    prepared_path = prepared_dir / "prepared_manifest.json"
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    checkpoint_hash = file_sha256(checkpoint_path)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if calibration.get("best_checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Calibration checkpoint hash mismatch")
    if prepared.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Prepared class order differs from the fixed six classes")
    temperature = calibration.get("temperature")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Calibration temperature must be finite and positive")
    root = Path(__file__).resolve().parents[1]
    code_hashes = {name: file_sha256(root / name) for name in CODE_DEPENDENCIES}
    recipe = {
        "schema_version": SCHEMA_VERSION, "prepared_fingerprint": prepared["fingerprint"],
        "source_fingerprint": prepared["source_fingerprint"],
        "prepared_manifest_sha256": file_sha256(prepared_path),
        "checkpoint_sha256": checkpoint_hash, "calibration_sha256": file_sha256(calibration_path),
        "temperature": temperature, "class_names": list(CLASS_NAMES), "view_ids": list(VIEW_IDS),
        "image_size": prepared["image_size"], "dtype": "float32", "tf32": False,
        "batch_size": batch_size, "device": str(torch.device(device)),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision_version),
        "numpy_version": str(np.__version__), "code_sha256": code_hashes,
    }
    return recipe, prepared


def build_feature_bank(prepared_dir, checkpoint_path, calibration_path, output_dir,
                       device="cpu", batch_size=64) -> FeatureBank:
    """Infer all splits without fitting or evaluating, and publish checked outputs.

    Existing complete caches require the exact same input/software recipe and
    valid files. Incomplete nonempty output directories are rejected, preserving
    evidence; choose a fresh directory after resolving the failed run.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    prepared_dir, checkpoint_path = Path(prepared_dir).resolve(), Path(checkpoint_path).resolve()
    calibration_path, output_dir = Path(calibration_path).resolve(), Path(output_dir).resolve()
    if output_dir == prepared_dir or prepared_dir.is_relative_to(output_dir):
        raise ValueError("Feature-bank output must be separate from the prepared dataset")
    recipe, prepared = _recipe(prepared_dir, checkpoint_path, calibration_path, device=device, batch_size=batch_size)
    fingerprint = _canonical_hash(recipe)
    if (output_dir / MANIFEST_NAME).exists():
        bank = load_feature_bank(output_dir)
        if bank.fingerprint != fingerprint:
            raise ValueError("Feature-bank recipe changed; use an independent output directory")
        # Constructing each split verifies original prepared cache hashes too.
        for split in SPLITS:
            PreparedImageDataset(prepared_dir, split)
        print(f"REUSED checked frozen feature bank: {len(bank)} groups", flush=True)
        return bank
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Feature-bank output is incomplete; use an empty directory")
    datasets = {split: PreparedImageDataset(prepared_dir, split) for split in SPLITS}
    groups, references, positions, radii = _group_prepared_rows(datasets, prepared["source_root"])
    recognizer = ResNet18Recognizer(checkpoint_path, device=device, calibration_path=calibration_path)
    if recognizer.image_size != prepared["image_size"] or tuple(recognizer.class_names) != CLASS_NAMES:
        raise ValueError("Recognizer input size or class order differs from prepared data")
    recognizer.model.requires_grad_(False).float().eval()
    if recognizer.device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    probabilities = np.empty((len(groups), 6, 6), dtype=np.float32)
    embeddings = np.empty((len(groups), 6, 512), dtype=np.float32)
    with torch.inference_mode():
        # Disable autocast explicitly even if a caller wrapped this function in it.
        with torch.autocast(device_type=recognizer.device.type, enabled=False):
            for split, dataset in datasets.items():
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
                completed = 0
                for inputs, _, indices in loader:
                    logits, vectors = recognizer.model.forward_with_embedding(inputs.to(recognizer.device, dtype=torch.float32))
                    values = torch.softmax(logits / recognizer.temperature, dim=1).float().cpu().numpy()
                    vectors = vectors.float().cpu().numpy()
                    for item, source_index in enumerate(indices.tolist()):
                        group_index, view_index = references[split, source_index]
                        probabilities[group_index, view_index] = values[item]
                        embeddings[group_index, view_index] = vectors[item]
                    completed += len(indices)
                    if completed % (batch_size * 8) == 0 or completed == len(dataset):
                        print(f"FEATURES {split}: {completed}/{len(dataset)}", flush=True)
    manifest = {
        "schema_version": SCHEMA_VERSION, "state": "COMPLETE", "recipe": recipe,
        "fingerprint": fingerprint, "class_names": list(CLASS_NAMES), "view_ids": list(VIEW_IDS),
        "group_count": len(groups), "counts": {split: sum(g["split"] == split for g in groups) for split in SPLITS},
        "source_paths": {"prepared_dir": str(prepared_dir), "checkpoint": str(checkpoint_path),
                         "calibration": str(calibration_path)}, "files": {},
    }
    bank = FeatureBank(groups, probabilities, embeddings, positions, radii, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".building_", dir=output_dir))
    try:
        for name in ARRAY_SHAPES:
            path = stage / f"{name}.npy"
            array = getattr(bank, name)
            np.save(path, array, allow_pickle=False)
            manifest["files"][name] = {"path": path.name, "sha256": file_sha256(path),
                                       "shape": list(array.shape), "dtype": "float32"}
        groups_path = stage / "groups.json"
        groups_path.write_text(json.dumps(groups, ensure_ascii=True, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        manifest["files"]["groups"] = {"path": groups_path.name, "sha256": file_sha256(groups_path)}
        (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        load_feature_bank(stage)
        for path in stage.iterdir():
            if path.name != MANIFEST_NAME:
                os.replace(path, output_dir / path.name)
        os.replace(stage / MANIFEST_NAME, output_dir / MANIFEST_NAME)
    finally:
        if stage.resolve().parent == output_dir:
            shutil.rmtree(stage, ignore_errors=True)
    return load_feature_bank(output_dir)
