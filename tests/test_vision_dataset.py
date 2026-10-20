"""Checks for reproducible RGB preparation and instance-disjoint caches."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from vision.dataset import CLASS_NAMES, PreparedImageDataset, prepare_dataset
from vision.preprocessing import normalize_chw, preprocess_rgb, resize_rgb


def source_fixture(root: Path):
    rows = []
    for split, class_name in zip(("train", "val", "test"), CLASS_NAMES):
        instance = f"instance_{split}"
        relative = f"{split}/{class_name}/{instance}/FRONT.png"
        path = root / relative
        path.parent.mkdir(parents=True)
        rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        rgb[:, :, len(rows)] = 255
        Image.fromarray(rgb).save(path)
        rows.append({
            "split": split, "class_name": class_name,
            "class_index": CLASS_NAMES.index(class_name), "instance_id": instance,
            "source_uid": instance, "source_sha256": hashlib.sha256(instance.encode()).hexdigest(),
            "geometry_sha256": hashlib.sha256((instance + "geometry").encode()).hexdigest(),
            "condition": "iid_normal", "view_id": "FRONT", "image": relative,
            "rgb_shape": [512, 512, 3],
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        })
    write_index(root, rows)
    return rows


def write_index(root, rows):
    (root / "dataset_index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_preprocess_preserves_rgb_and_full_frame():
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    rgb[:32, :32] = (0, 255, 0)
    rgb[-32:, -32:] = (0, 0, 255)
    resized = resize_rgb(rgb)
    assert resized.shape == (224, 224, 3)
    assert resized.dtype == np.uint8
    assert resized[0, 0].tolist() == [0, 255, 0]
    assert resized[-1, -1].tolist() == [0, 0, 255]
    tensor = preprocess_rgb(rgb)
    assert tensor.dtype == torch.float32
    assert tensor.shape == (3, 224, 224)
    assert tensor[:, 112, 112].tolist() == pytest.approx([
        (1 - .485) / .229, -.456 / .224, -.406 / .225,
    ])
    assert torch.equal(tensor, normalize_chw(resized.transpose(2, 0, 1)))


@pytest.mark.parametrize("bad", [np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4, 3), dtype=np.float32)])
def test_preprocess_rejects_implicit_channel_or_dtype_conversion(bad):
    with pytest.raises(ValueError):
        preprocess_rgb(bad)


def test_preparation_records_provenance_and_matches_live_preprocessing(tmp_path):
    source = tmp_path / "source"
    rows = source_fixture(source)
    prepared = tmp_path / "prepared"
    receipt = prepare_dataset(source, prepared)
    assert receipt["class_names"] == list(CLASS_NAMES)
    assert receipt["counts"] == {"train": 1, "val": 1, "test": 1}
    assert (prepared / receipt["preview"]).is_file()
    data = PreparedImageDataset(prepared, "train")
    tensor, label, index = data[0]
    rgb = np.asarray(Image.open(source / rows[0]["image"]))
    assert torch.equal(tensor, preprocess_rgb(rgb))
    assert (label, index) == (0, 0)
    assert data.rows[0]["instance_id"] == "instance_train"
    assert np.load(prepared / "train_images.npy", mmap_mode="r").dtype == np.uint8
    before = (prepared / "train_images.npy").stat().st_mtime_ns
    assert prepare_dataset(source, prepared)["fingerprint"] == receipt["fingerprint"]
    assert (prepared / "train_images.npy").stat().st_mtime_ns == before


@pytest.mark.parametrize("key", ["instance_id", "source_uid", "source_sha256", "geometry_sha256"])
def test_cross_split_instance_alias_is_rejected(tmp_path, key):
    source = tmp_path / "source"
    rows = source_fixture(source)
    rows[1][key] = rows[0][key]
    if key == "instance_id":
        old_path = source / rows[1]["image"]
        rows[1]["image"] = rows[1]["image"].replace("instance_val", "instance_train")
        new_path = source / rows[1]["image"]
        new_path.parent.mkdir(parents=True)
        old_path.rename(new_path)
    write_index(source, rows)
    with pytest.raises(ValueError, match="leakage"):
        prepare_dataset(source, tmp_path / "prepared")


def test_frozen_class_indices_are_not_alphabetical(tmp_path):
    source = tmp_path / "source"
    rows = source_fixture(source)
    rows[0]["class_index"] = 5
    write_index(source, rows)
    with pytest.raises(ValueError, match="class_index"):
        prepare_dataset(source, tmp_path / "prepared")


def test_path_escape_is_rejected(tmp_path):
    source = tmp_path / "source"
    rows = source_fixture(source)
    rows[0]["image"] = "../outside.png"
    write_index(source, rows)
    with pytest.raises(ValueError, match="path"):
        prepare_dataset(source, tmp_path / "prepared")


def test_corrupt_source_and_cache_are_never_reused(tmp_path):
    source = tmp_path / "source"
    rows = source_fixture(source)
    prepared = tmp_path / "prepared"
    prepare_dataset(source, prepared)
    cached = prepared / "train_images.npy"
    contents = bytearray(cached.read_bytes())
    contents[-1] ^= 1
    cached.write_bytes(contents)
    with pytest.raises(ValueError, match="cache.*hash"):
        PreparedImageDataset(prepared, "train")
    with pytest.raises(ValueError, match="cache.*hash"):
        prepare_dataset(source, prepared)
    (source / rows[0]["image"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="source.*hash"):
        prepare_dataset(source, prepared)


def test_different_resize_recipe_cannot_reuse_directory(tmp_path):
    source = tmp_path / "source"
    source_fixture(source)
    prepared = tmp_path / "prepared"
    prepare_dataset(source, prepared)
    with pytest.raises(ValueError, match="recipe"):
        prepare_dataset(source, prepared, image_size=128)


def test_source_replacement_with_matching_file_hash_still_checks_pixels(tmp_path):
    source = tmp_path / "source"
    rows = source_fixture(source)
    path = source / rows[0]["image"]
    Image.new("RGB", (512, 512), "white").save(path)
    rows[0]["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_index(source, rows)
    with pytest.raises(ValueError, match="pixel"):
        prepare_dataset(source, tmp_path / "prepared")


def test_loader_rejects_changed_runtime_preprocessing(tmp_path, monkeypatch):
    from vision import preprocessing
    source = tmp_path / "source"
    source_fixture(source)
    prepared = tmp_path / "prepared"
    prepare_dataset(source, prepared, image_size=32)
    assert PreparedImageDataset(prepared, "train")[0][0].shape == (3, 32, 32)
    monkeypatch.setattr(preprocessing, "IMAGENET_MEAN", (0, 0, 0))
    with pytest.raises(ValueError, match="preprocessing"):
        PreparedImageDataset(prepared, "train")


def supplement_fixture(root: Path, conditions=("low_light", "partial_occlusion")):
    """Train/val-only shifted groups, one FRONT image per condition (no test split)."""
    rows = []
    for split, class_name in zip(("train", "val"), CLASS_NAMES):
        instance = f"instance_{split}"
        for number, condition in enumerate(conditions):
            relative = f"{split}/{class_name}/{instance}/start_000/{condition}/FRONT.png"
            path = root / relative
            path.parent.mkdir(parents=True)
            rgb = np.full((512, 512, 3), 40 + 30 * number, dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            rows.append({
                "split": split, "class_name": class_name, "class_index": CLASS_NAMES.index(class_name),
                "instance_id": instance, "source_uid": instance,
                "source_sha256": hashlib.sha256(instance.encode()).hexdigest(),
                "geometry_sha256": hashlib.sha256((instance + "geometry").encode()).hexdigest(),
                "condition": condition, "view_id": "FRONT", "image": relative, "rgb_shape": [512, 512, 3],
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
    write_index(root, rows)
    return rows


def test_supplement_prepares_shifted_train_val_only_and_rejects_the_primary_path(tmp_path):
    from vision.dataset import CombinedPreparedDataset
    primary, extra = tmp_path / "primary", tmp_path / "extra"
    primary.mkdir(), extra.mkdir()
    source_fixture(primary)
    supplement_fixture(extra)
    with pytest.raises(ValueError, match="Unexpected condition"):
        prepare_dataset(extra, tmp_path / "wrong")
    receipt = prepare_dataset(extra, tmp_path / "cache_extra", supplement=True)
    assert receipt["counts"] == {"train": 2, "val": 2} and set(receipt["splits"]) == {"train", "val"}
    assert prepare_dataset(extra, tmp_path / "cache_extra", supplement=True)["fingerprint"] == receipt["fingerprint"]
    with pytest.raises(ValueError, match="Unexpected condition"):
        prepare_dataset(extra, tmp_path / "cache_extra")  # a shifted source never passes the primary rules
    base = prepare_dataset(primary, tmp_path / "cache_primary")
    with pytest.raises(KeyError):
        PreparedImageDataset(tmp_path / "cache_extra", "test")
    combined = CombinedPreparedDataset([PreparedImageDataset(tmp_path / "cache_primary", "train"),
                                        PreparedImageDataset(tmp_path / "cache_extra", "train")])
    assert len(combined) == 3 and combined.split == "train" and combined.manifest["image_size"] == base["image_size"]
    assert [row["condition"] for row in combined.rows] == ["iid_normal", "low_light", "partial_occlusion"]
    assert all(row["source_root"] for row in combined.rows) and combined.rows[0]["source_root"] != combined.rows[1]["source_root"]
    first, second, third = combined[0], combined[1], combined[2]
    assert [first[2], second[2], third[2]] == [0, 1, 2] and first[1] == second[1] == third[1] == 0
    assert torch.equal(second[0], PreparedImageDataset(tmp_path / "cache_extra", "train")[0][0])
    with pytest.raises(IndexError):
        combined[3]
    with pytest.raises(ValueError, match="same split"):
        CombinedPreparedDataset([PreparedImageDataset(tmp_path / "cache_primary", "train"),
                                 PreparedImageDataset(tmp_path / "cache_extra", "val")])
    assert combined.fingerprint != PreparedImageDataset(tmp_path / "cache_primary", "train").fingerprint


def test_supplement_rejects_test_split_and_unknown_condition(tmp_path):
    extra = tmp_path / "extra"
    extra.mkdir()
    rows = supplement_fixture(extra)
    rows[0]["split"] = "test"
    write_index(extra, rows)
    with pytest.raises(ValueError, match="Unsupported class or split"):
        prepare_dataset(extra, tmp_path / "cache", supplement=True)
    other = tmp_path / "other"
    other.mkdir()
    rows = supplement_fixture(other)
    rows[0]["condition"] = "fog"
    write_index(other, rows)
    with pytest.raises(ValueError, match="Unexpected condition"):
        prepare_dataset(other, tmp_path / "cache2", supplement=True)
