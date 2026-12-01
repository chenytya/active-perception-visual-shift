"""Prepare verified source RGB PNGs into reproducible, instance-disjoint caches."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, __version__ as PILLOW_VERSION
from torch.utils.data import Dataset

from vision import preprocessing
from vision.preprocessing import normalize_chw, resize_rgb

CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
SPLITS = ("train", "val", "test")
# The diversity-v3 final test: kept out of every training and selection path (see FinalTestAccessError).
FINAL_TEST_SPLIT = "final_test"
# Methodology v3: independent Normal-only development objects. recognizer_val drives recognizer
# early stopping and checkpoint selection; calibration fits the temperature only.
DEVELOPMENT_SPLITS = ("recognizer_val", "calibration")
ALL_SPLITS = SPLITS + (FINAL_TEST_SPLIT,) + DEVELOPMENT_SPLITS


class FinalTestAccessError(PermissionError):
    """Raised when final-test data is requested without the explicit allow_final_test flag."""
VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
CONDITIONS = ("iid_normal", "low_light", "partial_occlusion")
# Image-space approximations of the two real shifts, derived from normal-light
# renders of training and validation instances only (policy/shift_bank.py).
SYNTHETIC_CONDITIONS = ("synthetic_low_light", "synthetic_occlusion")


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def _preprocessing_recipe() -> dict:
    return {
        "transform_version": preprocessing.TRANSFORM_VERSION,
        "implementation_sha256": file_sha256(Path(preprocessing.__file__)),
        "resize": "PIL bilinear full-frame", "pillow_version": PILLOW_VERSION,
        "source_shape": [512, 512, 3], "cached_dtype": "uint8", "cached_layout": "NCHW",
        "divide_by": 255.0, "mean": list(preprocessing.IMAGENET_MEAN),
        "std": list(preprocessing.IMAGENET_STD), "normalized_dtype": "float32",
    }


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contained_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or PureWindowsPath(relative).is_absolute():
        raise ValueError(f"Invalid relative path: {relative!r}")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes dataset root: {relative!r}".lower())
    return result


SUPPLEMENT_SPLITS = ("train", "val")


def _read_source_rows(source_root: Path, *, supplement: bool = False, final_test: bool = False,
                      development: bool = False):
    """Validate a source index. A supplement holds only train/validation groups, and
    may carry real shifted conditions there; the primary dataset keeps normal light.
    A final-test source holds only final_test groups (all conditions). A development
    source holds only recognizer_val and calibration groups, in normal light only."""
    if supplement + final_test + development > 1:
        raise ValueError("A source is a train/val supplement, the final test or a development set, not several")
    splits = ((FINAL_TEST_SPLIT,) if final_test else SUPPLEMENT_SPLITS if supplement
              else DEVELOPMENT_SPLITS if development else SPLITS)
    index_path = source_root / "dataset_index.jsonl"
    index_bytes = index_path.read_bytes()
    rows = [json.loads(line) for line in index_bytes.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Source index is empty")
    paths, identities = set(), {key: {} for key in (
        "instance_id", "source_uid", "source_sha256", "geometry_sha256",
    )}
    grouped = {split: [] for split in splits}
    for row in rows:
        split, name = row["split"], row["class_name"]
        if split not in splits or name not in CLASS_NAMES:
            raise ValueError(f"Unsupported class or split: {name}/{split}")
        if row["class_index"] != CLASS_NAMES.index(name):
            raise ValueError(f"Frozen class_index mismatch: {name}")
        if row["condition"] not in CONDITIONS or (
                split != "test" and row["condition"] != "iid_normal" and not supplement and not final_test):
            raise ValueError(f"Unexpected condition in {split}: {row['condition']}")
        if row["view_id"] not in VIEW_IDS or row.get("rgb_shape") != [512, 512, 3]:
            raise ValueError("Source must contain six defined views and RGB 512x512 images")
        image_path = _contained_path(source_root, row["image"])
        if image_path.suffix.lower() != ".png":
            raise ValueError("Source image must be PNG")
        parts = Path(row["image"]).parts
        if len(parts) < 3 or parts[:3] != (split, name, row["instance_id"]):
            raise ValueError(f"Source image path disagrees with index: {row['image']}")
        if image_path in paths:
            raise ValueError(f"Duplicate source image path: {row['image']}")
        paths.add(image_path)
        for key, seen in identities.items():
            value = row.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Missing identity field: {key}")
            previous = seen.setdefault(value, (split, name, row["instance_id"]))
            if previous[0] != split:
                raise ValueError(f"Instance leakage across splits via {key}: {value}")
            if previous[1:] != (name, row["instance_id"]):
                raise ValueError(f"Repeated or inconsistent source identity via {key}: {value}")
        grouped[split].append(dict(row, preparation_index=len(grouped[split])))
    if any(not grouped[split] for split in splits):
        raise ValueError("Each prepared split must contain images")
    inventory = {path.resolve() for split in splits for path in (source_root / split).rglob("*.png")}
    if inventory != paths:
        raise ValueError("Source PNG inventory does not match dataset index")
    return grouped, hashlib.sha256(index_bytes).hexdigest()


def _verified_rgb(source_root: Path, row: dict) -> np.ndarray:
    path = _contained_path(source_root, row["image"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"source image hash mismatch: {row['image']}")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (512, 512):
            raise ValueError(f"Source must be RGB 512x512 PNG: {row['image']}")
        rgb = np.array(image)
    if hashlib.sha256(rgb.tobytes()).hexdigest() != row["pixel_sha256"]:
        raise ValueError(f"Source pixel hash mismatch: {row['image']}")
    return rgb


def _verify_cache(prepared_dir: Path, manifest: dict, split: str):
    record = manifest["splits"][split]
    for key in ("images", "labels", "rows"):
        path = _contained_path(prepared_dir, record[key])
        if not path.is_file() or file_sha256(path) != record["sha256"][key]:
            raise ValueError(f"cache file hash mismatch: {split}/{key}")
    images = np.load(prepared_dir / record["images"], mmap_mode="r", allow_pickle=False)
    labels = np.load(prepared_dir / record["labels"], mmap_mode="r", allow_pickle=False)
    rows = [json.loads(line) for line in (prepared_dir / record["rows"]).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    expected = (record["count"], 3, manifest["image_size"], manifest["image_size"])
    if images.shape != expected or images.dtype != np.uint8:
        raise ValueError(f"Incorrect cached image format: {split}")
    if labels.shape != (record["count"],) or labels.dtype != np.int64 or len(rows) != record["count"]:
        raise ValueError(f"Incorrect cached label/row format: {split}")
    for index, (label, row) in enumerate(zip(labels, rows)):
        if (not 0 <= int(label) < len(CLASS_NAMES)
                or row["split"] != split or row["preparation_index"] != index
                or row["class_index"] != int(label)
                or CLASS_NAMES[int(label)] != row["class_name"]):
            raise ValueError(f"Cached label/row mismatch: {split}/{index}")
    return images, labels, rows


def _verify_manifest(manifest: dict):
    if manifest.get("schema_version") != 1 or manifest.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Prepared dataset schema or class order mismatch")
    if manifest.get("preprocessing") != _preprocessing_recipe():
        raise ValueError("Prepared preprocessing differs from the current runtime")
    recipe = {key: manifest[key] for key in (
        "schema_version", "source_fingerprint", "class_names", "image_size", "preprocessing",
    )}
    if manifest["fingerprint"] != _json_hash(recipe):
        raise ValueError("Prepared dataset recipe fingerprint mismatch")
    if not manifest["splits"] or not set(manifest["splits"]) <= set(ALL_SPLITS) or set(manifest["counts"]) != set(manifest["splits"]):
        raise ValueError("Prepared splits are inconsistent")
    for split, record in manifest["splits"].items():
        if manifest["counts"][split] != record["count"]:
            raise ValueError(f"Prepared count mismatch: {split}")


def prepare_dataset(source_root, output_dir, image_size: int = 224, *, supplement: bool = False,
                    final_test: bool = False, allow_final_test: bool = False, development: bool = False) -> dict:
    """Validate every original image and save separate uint8 NCHW split caches.

    Existing directories are reused only after all source and cache hashes pass.
    A different recipe or damaged cache raises rather than silently overwriting.
    The manifest is published last and serves as the completion receipt.
    """
    if not isinstance(image_size, int) or image_size < 1:
        raise ValueError("image_size must be a positive integer")
    source_root, output_dir = Path(source_root).resolve(), Path(output_dir).resolve()
    if source_root == output_dir or source_root.is_relative_to(output_dir):
        raise ValueError("Prepared output must be separate from source root")
    if final_test and not allow_final_test:
        raise FinalTestAccessError("Preparing the final test requires allow_final_test=True")
    grouped, source_fingerprint = _read_source_rows(source_root, supplement=supplement, final_test=final_test,
                                                    development=development)
    splits = tuple(grouped)
    recipe = {
        "schema_version": 1, "source_fingerprint": source_fingerprint,
        "class_names": list(CLASS_NAMES), "image_size": image_size,
        "preprocessing": _preprocessing_recipe(),
    }
    fingerprint = _json_hash(recipe)
    existing_path = output_dir / "prepared_manifest.json"
    # Check originals on reuse as well: a valid cache does not excuse altered source data.
    if existing_path.exists():
        existing = _read_json(existing_path)
        if existing.get("fingerprint") != fingerprint:
            raise ValueError("Existing preparation recipe differs; use an independent output directory")
        _verify_manifest(existing)
        if tuple(existing["splits"]) != splits:
            raise ValueError("Existing preparation covers different splits; use an independent output directory")
        for split in splits:
            for row in grouped[split]:
                _verified_rgb(source_root, row)
            _verify_cache(output_dir, existing, split)
        print(f"REUSED checked prepared dataset: {output_dir}", flush=True)
        return existing
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory has no complete preparation receipt; use an empty directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".preparing_", dir=output_dir))
    manifest = dict(recipe, fingerprint=fingerprint, source_root=str(source_root),
                    counts={split: len(grouped[split]) for split in splits}, splits={},
                    preview="input_preview.png")
    representatives = {}
    cache = None
    try:
        for split in splits:
            rows = grouped[split]
            record = {"images": f"{split}_images.npy", "labels": f"{split}_labels.npy",
                      "rows": f"{split}_rows.jsonl", "count": len(rows)}
            cache = np.lib.format.open_memmap(stage / record["images"], mode="w+", dtype=np.uint8,
                                            shape=(len(rows), 3, image_size, image_size))
            labels = np.empty(len(rows), dtype=np.int64)
            for index, row in enumerate(rows):
                resized = resize_rgb(_verified_rgb(source_root, row), image_size)
                cache[index] = resized.transpose(2, 0, 1)
                labels[index] = row["class_index"]
                if split == "train" and row["class_name"] not in representatives:
                    representatives[row["class_name"]] = (resized, row["instance_id"], row["view_id"])
                if (index + 1) % 256 == 0 or index + 1 == len(rows):
                    print(f"PREPARE {split}: {index + 1}/{len(rows)}", flush=True)
            cache.flush()
            del cache
            cache = None
            np.save(stage / record["labels"], labels, allow_pickle=False)
            (stage / record["rows"]).write_text("".join(
                json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n" for row in rows
            ), encoding="utf-8")
            record["sha256"] = {key: file_sha256(stage / record[key]) for key in ("images", "labels", "rows")}
            manifest["splits"][split] = record
        # This is an inspection sheet of resized inputs, never a training sample.
        tile = max(image_size, 224)
        sheet = Image.new("RGB", (tile * 3, (tile + 52) * 2), "#eeeeee")
        draw = ImageDraw.Draw(sheet)
        for index, name in enumerate(CLASS_NAMES):
            x, y = (index % 3) * tile, (index // 3) * (tile + 52)
            if name in representatives:
                pixels, instance_id, view = representatives[name]
                sheet.paste(Image.fromarray(pixels), (x, y))
                draw.text((x + 5, y + tile + 3), f"{name} / {view}", fill="black")
                draw.text((x + 5, y + tile + 20), instance_id[:30], fill="black")
            else:
                draw.text((x + 5, y + 5), f"{name}: no train sample", fill="black")
        sheet.save(stage / manifest["preview"])
        manifest["preview_sha256"] = file_sha256(stage / manifest["preview"])
        for split in splits:
            images, labels, _ = _verify_cache(stage, manifest, split)
            del images, labels
        _verify_manifest(manifest)
        for path in stage.iterdir():
            os.replace(path, output_dir / path.name)
        manifest_tmp = output_dir / "prepared_manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        os.replace(manifest_tmp, existing_path)
    finally:
        if cache is not None:
            cache.flush()
            del cache
        shutil.rmtree(stage, ignore_errors=True)
    return manifest


class PreparedImageDataset(Dataset):
    """Memory-map one verified split and normalize individual images on access."""

    def __init__(self, prepared_dir, split: str, *, allow_final_test: bool = False):
        if split == FINAL_TEST_SPLIT and not allow_final_test:
            raise FinalTestAccessError("Reading final-test images requires allow_final_test=True")
        if split not in ALL_SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.prepared_dir = Path(prepared_dir).resolve()
        self.split = split
        self.manifest = _read_json(self.prepared_dir / "prepared_manifest.json")
        _verify_manifest(self.manifest)
        self.fingerprint = self.manifest["fingerprint"]
        self.images, self.labels, self.rows = _verify_cache(self.prepared_dir, self.manifest, split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return normalize_chw(self.images[index]), int(self.labels[index]), int(index)


class CombinedPreparedDataset(Dataset):
    """Several prepared caches of one split, indexed as one dataset.

    Rows keep their own ``source_root`` so reports can find the original PNGs,
    and ``__getitem__`` returns the combined index.
    """

    def __init__(self, parts):
        self.parts = list(parts)
        if not self.parts:
            raise ValueError("CombinedPreparedDataset needs at least one part")
        if len({part.split for part in self.parts}) != 1:
            raise ValueError("All parts must belong to the same split")
        first = self.parts[0].manifest
        for part in self.parts[1:]:
            if (part.manifest["class_names"] != first["class_names"] or part.manifest["image_size"] != first["image_size"]
                    or part.manifest["preprocessing"] != first["preprocessing"]):
                raise ValueError("Parts differ in classes, image size or preprocessing")
        self.split = self.parts[0].split
        self.manifest = first
        self.fingerprint = _json_hash([part.fingerprint for part in self.parts])
        self.rows = [dict(row, source_root=part.manifest["source_root"]) for part in self.parts for row in part.rows]
        self._offsets = np.cumsum([0] + [len(part) for part in self.parts])

    def __len__(self):
        return int(self._offsets[-1])

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = int(np.searchsorted(self._offsets, index, side="right") - 1)
        image, label, _ = self.parts[part][index - int(self._offsets[part])]
        return image, label, index


class ConditionSubsetDataset(Dataset):
    """A prepared split restricted to the listed visual conditions (Normal-only training).

    Rows of other conditions are never returned; the fingerprint binds the kept conditions.
    """

    def __init__(self, dataset, conditions):
        kept = tuple(conditions)
        if not kept or not set(kept) <= set(CONDITIONS):
            raise ValueError(f"conditions must be a nonempty subset of {CONDITIONS}")
        self.dataset = dataset
        self.split = dataset.split
        self.manifest = dataset.manifest
        self.conditions = sorted(kept)
        self._indices = [index for index, row in enumerate(dataset.rows) if row["condition"] in kept]
        if not self._indices:
            raise ValueError("No rows remain after the condition filter")
        self.rows = [dataset.rows[index] for index in self._indices]
        self.fingerprint = _json_hash(dict(base=dataset.fingerprint, conditions=self.conditions))

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        image, label, _ = self.dataset[self._indices[index]]
        return image, label, index


class InstanceSubsetDataset(Dataset):
    """A prepared split without the listed instances (strict out-of-fold recognizer training).

    The dropped instances' images are never returned; ``rows`` lists the kept rows only and
    ``__getitem__`` returns the subset index. The fingerprint binds the dropped IDs.
    """

    def __init__(self, dataset, drop_instance_ids):
        dropped = frozenset(drop_instance_ids)
        if not dropped:
            raise ValueError("InstanceSubsetDataset needs at least one instance to drop")
        self.dataset = dataset
        self.split = dataset.split
        self.manifest = dataset.manifest
        self.dropped_instance_ids = sorted(dropped)
        self._indices = [index for index, row in enumerate(dataset.rows) if row["instance_id"] not in dropped]
        self.rows = [dataset.rows[index] for index in self._indices]
        self.fingerprint = _json_hash(dict(base=dataset.fingerprint, dropped_instance_ids=self.dropped_instance_ids))

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        image, label, _ = self.dataset[self._indices[index]]
        return image, label, index
