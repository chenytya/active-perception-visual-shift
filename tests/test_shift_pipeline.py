"""Stage receipts and validation-only protocol selection on a toy bank."""
import hashlib
import json

import numpy as np
import pytest

from policy.shift_bank import save_feature_bank
from policy.shift_pipeline import _claim, _complete, stage_protocol
from vision.dataset import CLASS_NAMES, VIEW_IDS


def _group(index, split="train"):
    name, instance = CLASS_NAMES[index % 6], f"instance_{index}"
    return dict(group_id=f"{instance}_start_000_iid_normal", instance_id=instance, class_name=name,
                class_index=index % 6, split=split, condition="iid_normal", start_index=0, seed=1,
                images=[f"{split}/{name}/{instance}/start_000/iid_normal/{v}.png" for v in VIEW_IDS],
                source_root="real_root", source_uid=instance, source_sha256=hashlib.sha256(instance.encode()).hexdigest(),
                geometry_sha256=hashlib.sha256((instance + "g").encode()).hexdigest(),
                scene_parameters=dict(camera_radius_m=2.0))


def _separable_bank():
    groups = [_group(i) for i in range(36)] + [_group(36, "val"), _group(37, "val"), _group(38, "test"), _group(39, "test")]
    embeddings = np.zeros((len(groups), 6, 512), dtype=np.float32)
    for index, group in enumerate(groups):
        embeddings[index, :, group["class_index"]] = 10.0
    return groups, embeddings, np.full((len(groups), 6, 6), 1 / 6, dtype=np.float32)


def _write_bank(tmp_path):
    groups, embeddings, probabilities = _separable_bank()
    # Validation FRONT views are uncertain so that moving matters; other views are confident and correct.
    for index, group in enumerate(groups):
        probabilities[index] = 0.0
        probabilities[index, :, group["class_index"]] = 1.0
        if group["split"] == "val":
            probabilities[index, 0] = 1 / 6
    arrays = dict(probabilities=probabilities, embeddings=embeddings,
                  positions=np.tile(np.array([(0, -2, 0), (-2, 0, 0), (2, 0, 0), (0, 0, 2), (0, 2, 0), (0, -1, 0)], np.float32), (len(groups), 1, 1)),
                  radii=np.full(len(groups), 2.0, dtype=np.float32))
    return save_feature_bank(groups, arrays, dict(recipe=dict(kind="toy"), source_paths={}), tmp_path / "bank")


CFG = dict(fusion_candidates=["mean", "geo"], min_views_candidates=[1, 2], seeds=[11, 23], oracle_cost_weight=.05,
           utility_cost_weight=.02, max_views=4, teacher_cost_weight=0.)


def test_claim_and_complete_round_trip_and_reject_changes(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    recipe = dict(a=1)
    assert _claim(stage, recipe) is False
    (stage / "out.json").write_text("{}", encoding="utf-8")
    _complete(stage, recipe, ["out.json"])
    assert _claim(stage, recipe) is True
    (stage / "out.json").write_text("{\"changed\": 1}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        _claim(stage, recipe)
    with pytest.raises(ValueError, match="recipe changed"):
        _claim(stage, dict(a=2))


def test_protocol_selection_uses_validation_only_and_is_reproducible(tmp_path, monkeypatch):
    _write_bank(tmp_path)
    monkeypatch.setattr("policy.shift_pipeline._code_hashes", lambda: {})
    selection = stage_protocol(tmp_path, CFG)
    assert selection["selection_split"] == "val" and selection["validation_groups"] == 2
    assert len(selection["candidates"]) == 4
    assert selection["chosen"] in [dict(fusion=f, min_views=m) for f in ("mean", "geo") for m in (1, 2)]
    assert selection["protocol"]["cost_weight"] == .05 and selection["teacher_protocol"]["cost_weight"] == 0.
    assert selection["protocol"]["fusion"] == selection["chosen"]["fusion"]
    best = max(selection["candidates"], key=lambda c: c["mean_baseline_utility"])
    assert best["fusion"] == selection["chosen"]["fusion"] and best["min_views"] == selection["chosen"]["min_views"]
    for candidate in selection["candidates"]:
        assert set(candidate["per_method"]) == {"front_only", "coverage", "fixed_sequence", "random"}
    assert (tmp_path / "protocol" / "complete.json").exists()
    again = stage_protocol(tmp_path, CFG)
    assert again == selection
    assert json.loads((tmp_path / "protocol" / "selection.json").read_text(encoding="utf-8")) == selection
