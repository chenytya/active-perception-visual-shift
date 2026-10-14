"""Frozen six-view cache integrity and grouping tests without pretrained downloads."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from policy.feature_bank import FeatureBank, build_feature_bank, load_feature_bank
from vision.dataset import CLASS_NAMES, VIEW_IDS


def group_record(index=0, split="train"):
    name = CLASS_NAMES[index % 6]
    instance = f"instance_{index}"
    return {
        "group_id": f"{instance}_start_000_iid_normal", "instance_id": instance,
        "class_name": name, "class_index": index % 6, "split": split,
        "condition": "iid_normal", "start_index": 0, "seed": 42,
        "images": [f"{split}/{name}/{instance}/{view}.png" for view in VIEW_IDS],
        "source_root": "fixture_source", "view_ids": list(VIEW_IDS),
        "source_uid": instance, "source_sha256": hashlib.sha256(instance.encode()).hexdigest(),
        "geometry_sha256": hashlib.sha256((instance + "geometry").encode()).hexdigest(),
    }


def arrays(count):
    probabilities = np.zeros((count, 6, 6), dtype=np.float32)
    probabilities[:, :, 0] = 1
    return {
        "probabilities": probabilities,
        "embeddings": np.zeros((count, 6, 512), dtype=np.float32),
        "positions": np.tile(np.arange(18, dtype=np.float32).reshape(1, 6, 3), (count, 1, 1)),
        "radii": np.ones(count, dtype=np.float32),
    }


def test_synthetic_shift_conditions_are_allowed_for_train_and_val_only():
    synthetic = group_record(0) | {"condition": "synthetic_low_light", "group_id": "instance_0_synthetic_low_light",
                                   "source_root": "fixture_synthetic"}
    bank = FeatureBank([group_record(0), synthetic], **arrays(2), manifest={"fingerprint": "fixture"})
    assert [g["condition"] for g in bank.for_split("train").groups] == ["iid_normal", "synthetic_low_light"]
    for bad in ({"condition": "synthetic_fog"}, {"condition": "synthetic_occlusion", "split": "test"}):
        with pytest.raises(ValueError):
            FeatureBank([group_record(0) | bad | {"group_id": "other"}], **arrays(1), manifest={"fingerprint": "f"})
    # Real shifted renders are valid training and validation conditions since the v4 supplement.
    real = group_record(0) | {"condition": "low_light", "group_id": "instance_0_real_low_light", "source_root": "supplement"}
    assert len(FeatureBank([group_record(0), real], **arrays(2), manifest={"fingerprint": "f"}).for_split("train").groups) == 2


def test_constructor_and_split_preserve_bank_identity():
    bank = FeatureBank([group_record(0), group_record(1, "val")],
                       **arrays(2), manifest={"fingerprint": "fixture"})
    val = bank.for_split("val")
    assert val.fingerprint == bank.fingerprint == "fixture"
    assert len(val.groups) == 1
    assert val.groups[0]["instance_id"] == "instance_1"
    assert val.probabilities.shape == (1, 6, 6)
    assert not val.embeddings.flags.writeable
    assert bank.for_split("test").probabilities.shape == (0, 6, 6)


@pytest.mark.parametrize("field,value", [
    ("probabilities", np.zeros((1, 6, 6), np.float32)),
    ("probabilities", np.full((1, 6, 6), np.nan, np.float32)),
    ("embeddings", np.zeros((1, 6, 511), np.float32)),
    ("positions", np.full((1, 6, 3), np.inf, np.float32)),
    ("radii", np.zeros(1, np.float32)),
    ("radii", np.ones(1, np.float64)),
])
def test_constructor_rejects_invalid_arrays(field, value):
    values = arrays(1)
    values[field] = value
    with pytest.raises(ValueError):
        FeatureBank([group_record()], **values, manifest={"fingerprint": "fixture"})


@pytest.mark.parametrize("mutation", ["missing_view", "view_order", "leakage", "duplicate_group"])
def test_constructor_rejects_bad_group_metadata(mutation):
    groups = [group_record(0), group_record(1, "val")]
    if mutation == "missing_view":
        groups[0]["images"].pop()
    elif mutation == "view_order":
        groups[0]["view_ids"] = list(reversed(VIEW_IDS))
    elif mutation == "leakage":
        groups[1]["source_uid"] = groups[0]["source_uid"]
    else:
        groups[1]["group_id"] = groups[0]["group_id"]
    with pytest.raises(ValueError):
        FeatureBank(groups, **arrays(2), manifest={"fingerprint": "fixture"})


def fake_prepared_and_recognizer(tmp_path, monkeypatch):
    """Use production build/persistence with small deterministic inference tensors."""
    import policy.feature_bank as module

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    manifest = {"fingerprint": "prepared-fixture", "source_fingerprint": "source-fixture",
                "class_names": list(CLASS_NAMES), "image_size": 32, "source_root": "fixture_source"}
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture checkpoint")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"temperature": 2.0,
        "best_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "class_names": list(CLASS_NAMES)}), encoding="utf-8")
    rows_by_split = {}
    for index, split in enumerate(("train", "val", "test")):
        group = group_record(index, split)
        rows = []
        # Deliberately scramble rows so cache order cannot rely on input order.
        for view_index in (4, 1, 5, 0, 3, 2):
            row = {key: value for key, value in group.items() if key not in ("images", "source_root", "view_ids")}
            row.update(view_id=VIEW_IDS[view_index], image=group["images"][view_index],
                       camera_position=[float(view_index), 0., 0.],
                       camera_orientation_wxyz=[1., 0., 0., 0.],
                       camera_intrinsics={"focal_length_mm": 20.},
                       scene_parameters={"camera_radius_m": 2., "condition": "iid_normal"},
                       image_sha256=hashlib.sha256(group["images"][view_index].encode()).hexdigest(),
                       pixel_sha256=hashlib.sha256((group["images"][view_index] + "pixels").encode()).hexdigest())
            rows.append(row)
        rows_by_split[split] = rows

    class FakeDataset:
        def __init__(self, path, split):
            self.rows = rows_by_split[split]
            self.manifest = manifest
            self.fingerprint = manifest["fingerprint"]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            view = VIEW_IDS.index(self.rows[index]["view_id"])
            return torch.full((3, 32, 32), float(view)), self.rows[index]["class_index"], index

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.tensor(1.))

        def forward_with_embedding(self, inputs):
            assert not self.training
            assert not torch.is_grad_enabled()
            assert not self.parameter.requires_grad
            assert inputs.dtype == torch.float32
            value = inputs[:, 0, 0, 0]
            logits = value[:, None] * torch.arange(6, dtype=torch.float32)[None]
            return logits, value[:, None].expand(-1, 512)

    class FakeRecognizer:
        calls = 0

        def __init__(self, path, device="cpu", calibration_path=None):
            type(self).calls += 1
            self.device = torch.device(device)
            self.image_size = 32
            self.class_names = CLASS_NAMES
            self.temperature = 2.
            self.model = FakeModel()

    monkeypatch.setattr(module, "PreparedImageDataset", FakeDataset)
    monkeypatch.setattr(module, "ResNet18Recognizer", FakeRecognizer)
    return prepared, checkpoint, calibration, rows_by_split, FakeRecognizer


def test_build_checked_roundtrip_fixed_view_order_and_reuse(tmp_path, monkeypatch):
    prepared, checkpoint, calibration, rows, recognizer = fake_prepared_and_recognizer(tmp_path, monkeypatch)
    output = tmp_path / "bank"
    bank = build_feature_bank(prepared, checkpoint, calibration, output, batch_size=2)
    assert bank.probabilities.shape == (3, 6, 6)
    assert bank.embeddings[0, :, 0].tolist() == list(range(6))
    expected = torch.softmax(torch.arange(6, dtype=torch.float32) * 5 / 2., dim=0).numpy()
    np.testing.assert_allclose(bank.probabilities[0, 5], expected)
    loaded = load_feature_bank(output)
    assert loaded.fingerprint == bank.fingerprint
    np.testing.assert_array_equal(loaded.positions, bank.positions)
    assert loaded.groups[0]["images"][0].endswith("FRONT.png")
    assert loaded.manifest["recipe"]["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    build_feature_bank(prepared, checkpoint, calibration, output, batch_size=2)
    assert recognizer.calls == 1


def test_changed_recipe_cannot_reuse_bank(tmp_path, monkeypatch):
    prepared, checkpoint, calibration, _, _ = fake_prepared_and_recognizer(tmp_path, monkeypatch)
    output = tmp_path / "bank"
    build_feature_bank(prepared, checkpoint, calibration, output)
    record = json.loads(calibration.read_text())
    record["temperature"] = 3.
    calibration.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="recipe"):
        build_feature_bank(prepared, checkpoint, calibration, output)


@pytest.mark.parametrize("mode", ["file_hash", "invalid_array"])
def test_corrupt_cache_rejected_even_when_file_hash_is_updated(tmp_path, monkeypatch, mode):
    prepared, checkpoint, calibration, _, _ = fake_prepared_and_recognizer(tmp_path, monkeypatch)
    output = tmp_path / "bank"
    build_feature_bank(prepared, checkpoint, calibration, output)
    path = output / "probabilities.npy"
    value = np.load(path)
    value[0, 0] = 0
    np.save(path, value)
    if mode == "invalid_array":
        manifest_path = output / "feature_bank_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["probabilities"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # A valid file checksum must not substitute for normalized probabilities.
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash|probabilities"):
        load_feature_bank(output)


@pytest.mark.parametrize("mode", ["missing", "duplicate", "conflicting_metadata"])
def test_build_rejects_incomplete_or_inconsistent_group(tmp_path, monkeypatch, mode):
    prepared, checkpoint, calibration, rows, _ = fake_prepared_and_recognizer(tmp_path, monkeypatch)
    if mode == "missing":
        rows["train"].pop()
    elif mode == "duplicate":
        rows["train"][1] = copy.deepcopy(rows["train"][0])
    else:
        rows["train"][1]["seed"] = 99
    with pytest.raises(ValueError, match="group|view|metadata"):
        build_feature_bank(prepared, checkpoint, calibration, tmp_path / "bank")


def test_incomplete_output_is_not_silently_reused(tmp_path, monkeypatch):
    prepared, checkpoint, calibration, _, _ = fake_prepared_and_recognizer(tmp_path, monkeypatch)
    output = tmp_path / "bank"
    output.mkdir()
    (output / "unrelated.txt").write_text("preserve this")
    with pytest.raises(ValueError, match="incomplete|empty"):
        build_feature_bank(prepared, checkpoint, calibration, output)
    assert (output / "unrelated.txt").read_text() == "preserve this"
