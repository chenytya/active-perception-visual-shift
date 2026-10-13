"""Synthetic shifts, group derivation, OOF training probabilities, and bank round trips."""
import hashlib

import numpy as np
import pytest

from policy.feature_bank import load_feature_bank
from policy.shift_bank import (OCCLUDER_GREY, OCCLUDER_RULES, oof_training_probabilities, save_feature_bank,
                               synthesize_views, synthetic_group)
from vision.dataset import CLASS_NAMES, VIEW_IDS


def _views(value=200, size=32):
    return np.full((6, 3, size, size), value, dtype=np.uint8)


def test_low_light_scales_and_requantizes_every_pixel():
    dark = synthesize_views(_views(200), "synthetic_low_light", low_light_scale=0.35)
    assert dark.dtype == np.uint8 and dark.shape == (6, 3, 32, 32)
    assert np.all(dark == 70)
    assert np.all(synthesize_views(_views(255), "synthetic_low_light") == 89)
    with pytest.raises(ValueError):
        synthesize_views(_views(), "synthetic_low_light", low_light_scale=1.5)
    with pytest.raises(ValueError):
        synthesize_views(_views().astype(np.float32), "synthetic_low_light")
    with pytest.raises(ValueError):
        synthesize_views(_views(), "synthetic_fog")


def test_occlusion_pastes_a_per_view_slab_and_leaves_back_untouched():
    occluded = synthesize_views(_views(200, 100), "synthetic_occlusion")
    changed = {view: int((occluded[i] != 200).any(axis=0).sum()) for i, view in enumerate(VIEW_IDS)}
    assert changed["BACK"] == 0 and changed["CLOSER"] == 4 * changed["FRONT"] == 24 * 50
    assert changed["LEFT"] == changed["RIGHT"] == 4 * 25 and changed["TOP"] == 12 * 3
    front = occluded[VIEW_IDS.index("FRONT")]
    rows, cols = np.nonzero((front != 200).any(axis=0))
    assert rows.max() - rows.min() + 1 == 25 and cols.max() - cols.min() + 1 == 12
    assert abs((rows.min() + rows.max()) / 2 - 55) <= 1 and abs((cols.min() + cols.max()) / 2 - 44) <= 1
    assert np.all(front[:, rows.min():rows.max() + 1, cols.min():cols.max() + 1] == OCCLUDER_GREY)
    assert OCCLUDER_RULES["FRONT"][0] * 2 == OCCLUDER_RULES["CLOSER"][0]


def _group(index, split="train", condition="iid_normal", start=0):
    name = CLASS_NAMES[index % 6]
    instance = f"instance_{index}"
    return dict(group_id=f"{instance}_start_{start:03d}_{condition}", instance_id=instance, class_name=name,
                class_index=index % 6, split=split, condition=condition, start_index=start, seed=1,
                images=[f"{split}/{name}/{instance}/start_{start:03d}/{condition}/{v}.png" for v in VIEW_IDS],
                source_root="real_root", source_uid=instance, source_sha256=hashlib.sha256(instance.encode()).hexdigest(),
                geometry_sha256=hashlib.sha256((instance + "g").encode()).hexdigest(), image_sha256=["x"] * 6,
                scene_parameters=dict(camera_radius_m=2.0))


def test_synthetic_group_copies_metadata_and_relinks_images():
    parent = _group(3)
    images = [f"train/bowl/instance_3/start_000/synthetic_low_light/{v}.png" for v in VIEW_IDS]
    child = synthetic_group(parent, "synthetic_low_light", "synthetic_root", images)
    assert child["condition"] == "synthetic_low_light" and child["synthetic_from"] == parent["group_id"]
    assert child["group_id"] != parent["group_id"] and child["images"] == images and child["source_root"] == "synthetic_root"
    assert "image_sha256" not in child and child["scene_parameters"]["synthetic_condition"] == "synthetic_low_light"
    assert child["instance_id"] == parent["instance_id"] and parent["condition"] == "iid_normal"
    for bad in (dict(condition="low_light"), dict(split="test")):
        with pytest.raises(ValueError):
            synthetic_group(parent | bad, "synthetic_occlusion", "s", images)
    with pytest.raises(ValueError):
        synthetic_group(parent, "low_light", "s", images)


def _separable_bank(with_synthetic=True):
    """36 training instances (six per class), two validation, two test; class-coded embeddings."""
    groups, embeddings, probabilities = [], [], []
    rng = np.random.default_rng(0)

    def add(group):
        groups.append(group)
        vector = np.zeros((6, 512), dtype=np.float32)
        vector[:, group["class_index"]] = 10.0
        embeddings.append(vector + rng.normal(0, .1, (6, 512)).astype(np.float32))
        probabilities.append(np.full((6, 6), 1 / 6, dtype=np.float32))

    for index in range(36):
        add(_group(index))
        if with_synthetic:
            add(synthetic_group(_group(index), "synthetic_low_light", "synthetic_root",
                                [f"train/x/instance_{index}/start_000/synthetic_low_light/{v}.png" for v in VIEW_IDS]))
    for index in (36, 37):
        add(_group(index, split="val"))
        add(_group(index + 2, split="test"))
    return groups, np.stack(embeddings), np.stack(probabilities)


def test_oof_replaces_training_rows_with_instance_disjoint_heads():
    groups, embeddings, probabilities = _separable_bank()
    # The toy fitting sets are ~300 rows, so give the linear heads enough steps to converge.
    result, annotations, report = oof_training_probabilities(groups, embeddings, probabilities, dict(epochs=40, lr=.01))
    train = [i for i, g in enumerate(groups) if g["split"] == "train"]
    others = [i for i, g in enumerate(groups) if g["split"] != "train"]
    assert set(annotations) == set(train) and np.array_equal(result[others], probabilities[others])
    assert np.allclose(result[train].sum(axis=2), 1, atol=1e-5)
    assert all(groups[i]["instance_id"] not in annotations[i]["fit_instance_ids"] for i in train)
    assert all(annotations[i]["fit_instance_ids"] == annotations[j]["fit_instance_ids"]
               for i in train for j in train if groups[i]["instance_id"] == groups[j]["instance_id"])
    predicted = result[train].argmax(axis=2)
    assert (predicted == np.asarray([groups[i]["class_index"] for i in train])[:, None]).mean() > 0.9
    assert len(report["folds"]) == 3 and len(report["calibrations"]) == 3
    assert all(c["temperature"] > 0 for c in report["calibrations"])


def test_bank_round_trip_keeps_synthetic_groups(tmp_path):
    groups, embeddings, probabilities = _separable_bank()
    probabilities[:] = 0
    probabilities[:, :, 0] = 1
    arrays = dict(probabilities=probabilities, embeddings=embeddings,
                  positions=np.tile(np.arange(18, dtype=np.float32).reshape(1, 6, 3), (len(groups), 1, 1)),
                  radii=np.ones(len(groups), dtype=np.float32))
    bank = save_feature_bank(groups, arrays, dict(recipe=dict(kind="test"), source_paths={}), tmp_path / "bank")
    loaded = load_feature_bank(tmp_path / "bank")
    assert len(loaded) == len(groups) and loaded.manifest["recipe"] == dict(kind="test")
    assert sum(g["condition"] == "synthetic_low_light" for g in loaded.for_split("train").groups) == 36
    assert loaded.manifest["counts"] == dict(train=72, val=2, test=2)
