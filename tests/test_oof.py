"""Instance-disjoint fitting and durable OOF feature-bank contracts."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from policy.feature_bank import ARRAY_SHAPES, load_feature_bank
from vision.dataset import CLASS_NAMES, VIEW_IDS, file_sha256


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    from torchvision.models import resnet18
    root = tmp_path_factory.mktemp("oof_weights")
    torch.manual_seed(4)
    model = resnet18(weights=None)
    reference = {k: v for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked")}
    imagenet = root / "imagenet.pt"
    torch.save(reference, imagenet)
    model.fc = torch.nn.Linear(512, 6)
    checkpoint = root / "best.pt"
    torch.save(dict(architecture="resnet18", class_names=list(CLASS_NAMES),
                    model_state={"backbone." + k: v for k, v in model.state_dict().items()}), checkpoint)
    return checkpoint, imagenet


def write_source(root, checkpoint, *, groups=None, arrays=None):
    root.mkdir(exist_ok=True)
    if groups is None:
        groups = []
        for split, instances in (("train", 6), ("val", 1), ("test", 1)):
            for class_index, name in enumerate(CLASS_NAMES):
                for instance in range(instances):
                    iid = f"{split}_{name}_{instance}"
                    groups.append(dict(group_id=iid + "_0", instance_id=iid, class_index=class_index,
                                       class_name=name, split=split, condition="iid_normal", start_index=0,
                                       seed=42, source_root="fixture", view_ids=list(VIEW_IDS),
                                       images=[f"{split}/{iid}/{view}.png" for view in VIEW_IDS]))
    if arrays is None:
        rng = np.random.default_rng(73)
        arrays = dict(probabilities=np.full((len(groups), 6, 6), 1 / 6, np.float32),
                      embeddings=rng.normal(0, .1, (len(groups), 6, 512)).astype(np.float32),
                      positions=rng.normal(size=(len(groups), 6, 3)).astype(np.float32),
                      radii=np.ones(len(groups), np.float32))
        for index, group in enumerate(groups):
            arrays["embeddings"][index, :, group["class_index"]] += 2
    recipe = dict(checkpoint_sha256=file_sha256(checkpoint), source="test fixture")
    manifest = dict(schema_version=1, state="COMPLETE", recipe=recipe, fingerprint=sha_json(recipe),
                    class_names=list(CLASS_NAMES), view_ids=list(VIEW_IDS), group_count=len(groups),
                    counts={s: sum(g["split"] == s for g in groups) for s in ("train", "val", "test")}, files={})
    for name, value in arrays.items():
        path = root / (name + ".npy")
        np.save(path, value)
        manifest["files"][name] = dict(path=path.name, sha256=file_sha256(path), shape=list(value.shape), dtype="float32")
    path = root / "groups.json"
    path.write_text(json.dumps(groups), encoding="utf-8")
    manifest["files"]["groups"] = dict(path=path.name, sha256=file_sha256(path))
    (root / "feature_bank_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return load_feature_bank(root)


@pytest.fixture
def trusted_reference(monkeypatch, weights):
    import policy.oof as module
    monkeypatch.setattr(module, "IMAGENET_SHA256", file_sha256(weights[1]))


@pytest.fixture(autouse=True)
def trust_test_weights(trusted_reference):
    pass


@pytest.fixture
def source(tmp_path, weights):
    write_source(tmp_path / "source", weights[0])
    return tmp_path / "source"


def build(source, weights, output, **config):
    from policy.oof import build_oof_bank
    return build_oof_bank(source, *weights, output, config={"epochs": 1, "cpu_threads": 1, **config})


def test_folds_are_instance_stratified_order_independent_and_nested(source):
    from policy.oof import make_instance_folds
    groups = load_feature_bank(source).groups
    folds = make_instance_folds(groups)
    assert folds == make_instance_folds(list(reversed(groups)))
    train = {g["instance_id"]: g["class_index"] for g in groups if g["split"] == "train"}
    assigned = []
    for fold in folds:
        fit, held = set(fold["fit_instance_ids"]), set(fold["heldout_instance_ids"])
        assert len(fit) == 24 and len(held) == 12 and not fit & held
        assert fit | held == set(train)
        assert np.bincount([train[i] for i in held], minlength=6).tolist() == [2] * 6
        assigned.extend(held)
        calibration = []
        for inner in fold["inner_folds"]:
            inner_fit, cal = set(inner["fit_instance_ids"]), set(inner["calibration_instance_ids"])
            assert len(inner_fit) == len(cal) == 12 and not inner_fit & cal
            assert inner_fit | cal == fit and not (inner_fit | cal) & held
            assert np.bincount([train[i] for i in cal], minlength=6).tolist() == [2] * 6
            calibration.extend(cal)
        assert sorted(calibration) == sorted(fit)
    assert sorted(assigned) == sorted(train)


def test_folds_reject_missing_instances(source):
    from policy.oof import make_instance_folds
    groups = load_feature_bank(source).groups
    with pytest.raises(ValueError, match="equal number of training instances"):
        make_instance_folds(groups[1:])


def test_folds_scale_to_twelve_instances_per_class():
    from policy.oof import make_instance_folds
    groups = [dict(instance_id=f"c{c}_i{i}", class_index=c, split="train") for c in range(6) for i in range(12)]
    folds = make_instance_folds(groups)
    held = [set(f["heldout_instance_ids"]) for f in folds]
    assert [len(h) for h in held] == [24, 24, 24] and set.union(*held) == {g["instance_id"] for g in groups}
    assert all(len(f["fit_instance_ids"]) == 48 for f in folds)
    for fold in folds:
        assert not set(fold["fit_instance_ids"]) & set(fold["heldout_instance_ids"])
        cal = [set(n["calibration_instance_ids"]) for n in fold["inner_folds"]]
        assert [len(c) for c in cal] == [24, 24] and not cal[0] & cal[1]
        assert cal[0] | cal[1] == set(fold["fit_instance_ids"])
        for inner in fold["inner_folds"]:
            assert not set(inner["fit_instance_ids"]) & set(inner["calibration_instance_ids"])
    with pytest.raises(ValueError, match="multiple of three"):
        make_instance_folds([g for g in groups if not g["instance_id"].endswith("_i11")])


def test_backbone_proof_rejects_changed_weight_or_batchnorm_counter(weights, tmp_path):
    from policy.oof import verify_frozen_backbone
    proof = verify_frozen_backbone(*weights)
    assert proof["matched_backbone_tensors"] == 100
    assert proof["zero_batchnorm_counters"] == 20
    for name in ("backbone.conv1.weight", "backbone.bn1.num_batches_tracked"):
        checkpoint = torch.load(weights[0], weights_only=True)
        checkpoint["model_state"][name].view(-1)[0] += 1
        bad = tmp_path / "changed.pt"
        torch.save(checkpoint, bad)
        with pytest.raises(ValueError, match="backbone|BatchNorm"):
            verify_frozen_backbone(bad, weights[1])


def test_public_api_accepts_string_paths(source, weights, tmp_path):
    from policy.oof import build_oof_bank, verify_frozen_backbone
    assert verify_frozen_backbone(*map(str, weights))["all_equal"]
    bank = build_oof_bank(str(source), *map(str, weights), str(tmp_path / "oof"),
                          config={"epochs": 1, "cpu_threads": 1})
    assert len(bank) == 48


def test_wrong_imagenet_reference_is_rejected(weights, tmp_path):
    from policy.oof import verify_frozen_backbone
    wrong = tmp_path / "wrong.pth"
    wrong.write_bytes(b"not the official weights")
    with pytest.raises(ValueError, match="official|checksum"):
        verify_frozen_backbone(weights[0], wrong)


def test_build_preserves_nontrain_and_coordinates_and_reloads(source, weights, tmp_path):
    original = load_feature_bank(source)
    output = tmp_path / "oof"
    bank = build(source, weights, output)
    assert bank.fingerprint != original.fingerprint
    assert not np.array_equal(bank.probabilities[:36], original.probabilities[:36])
    for name in ("embeddings", "positions", "radii"):
        assert getattr(bank, name).tobytes() == getattr(original, name).tobytes()
    assert bank.probabilities[36:].tobytes() == original.probabilities[36:].tobytes()
    assert bank.groups[36:] == original.groups[36:]
    assert all("oof" in group for group in bank.groups[:36])
    assert load_feature_bank(output).fingerprint == bank.fingerprint
    before = {str(p.relative_to(output)): file_sha256(p) for p in output.rglob("*") if p.is_file()}
    assert build(source, weights, output).fingerprint == bank.fingerprint
    assert before == {str(p.relative_to(output)): file_sha256(p) for p in output.rglob("*") if p.is_file()}


def test_outer_heldout_features_cannot_change_heads_or_temperature(source, weights, tmp_path):
    from policy.oof import make_instance_folds
    original = load_feature_bank(source)
    held = set(make_instance_folds(original.groups)[0]["heldout_instance_ids"])
    arrays = {name: getattr(original, name).copy() for name in ARRAY_SHAPES}
    for i, group in enumerate(original.groups):
        if group["instance_id"] in held or group["split"] != "train":
            arrays["embeddings"][i] += 100
    write_source(tmp_path / "altered", weights[0], groups=original.groups, arrays=arrays)
    build(source, weights, tmp_path / "a")
    build(tmp_path / "altered", weights, tmp_path / "b")
    for name in ("outer_0", "outer_0_inner_0", "outer_0_inner_1"):
        a, b = [torch.load(tmp_path / output / "heads" / name / "checkpoint.pt", weights_only=True)
                for output in ("a", "b")]
        assert all(torch.equal(a["model_state"][key], b["model_state"][key]) for key in a["model_state"])
    a, b = [json.loads((tmp_path / p / "fold_0_calibration.json").read_text()) for p in ("a", "b")]
    assert a["temperature"] == b["temperature"]


def test_fit_excludes_heldout_features_and_labels(source):
    from policy.oof import DEFAULT_CONFIG, _fit_head, make_instance_folds
    bank = load_feature_bank(source)
    ids = make_instance_folds(bank.groups)[0]["inner_folds"][0]["fit_instance_ids"]
    cfg = DEFAULT_CONFIG | {"epochs": 1, "cpu_threads": 1}
    before, _ = _fit_head(bank, ids, cfg)
    changed = copy.deepcopy(bank)
    changed.embeddings = bank.embeddings.copy()
    for index, group in enumerate(changed.groups):
        if group["instance_id"] not in ids:
            changed.embeddings[index] *= 100
            group["class_index"] = (group["class_index"] + 1) % 6
    after, _ = _fit_head(changed, ids, cfg)
    assert all(torch.equal(before[key], after[key]) for key in before)


@pytest.mark.parametrize("changed", ["config", "data", "checkpoint"])
def test_changed_recipe_is_rejected_without_overwrite(source, weights, tmp_path, changed):
    output = tmp_path / "oof"
    build(source, weights, output)
    receipt = (output / "run_recipe.json").read_bytes()
    kwargs, chosen = {}, weights
    if changed == "config":
        kwargs["lr"] = .002
    elif changed == "data":
        bank = load_feature_bank(source)
        arrays = {name: getattr(bank, name).copy() for name in ARRAY_SHAPES}
        arrays["embeddings"][0] += 1
        write_source(source, weights[0], groups=bank.groups, arrays=arrays)
    else:
        value = torch.load(weights[0], weights_only=True)
        value["model_state"]["backbone.fc.bias"] += 1
        path = tmp_path / "other.pt"
        torch.save(value, path)
        chosen = path, weights[1]
    with pytest.raises(ValueError, match="recipe|checkpoint"):
        build(source, chosen, output, **kwargs)
    assert (output / "run_recipe.json").read_bytes() == receipt


@pytest.mark.parametrize("artifact", ["heads/outer_0/checkpoint.pt", "heads/outer_0/summary.json", "embeddings.npy"])
def test_complete_cache_missing_or_corrupt_artifact_fails_closed(source, weights, tmp_path, artifact):
    output = tmp_path / "oof"
    build(source, weights, output)
    path = output / artifact
    path.unlink()
    with pytest.raises(ValueError, match="artifact|missing|Missing|incomplete|checksum"):
        build(source, weights, output)
    assert not path.exists()


def test_corrupt_completed_head_is_rejected(source, weights, tmp_path):
    output = tmp_path / "oof"
    build(source, weights, output)
    path = output / "heads" / "outer_0" / "checkpoint.pt"
    original = path.read_bytes()
    path.write_bytes(original[:-8] + b"corrupt!")
    with pytest.raises(ValueError, match="checksum"):
        build(source, weights, output)
    assert path.read_bytes() == original[:-8] + b"corrupt!"


def test_diagnostics_are_posthoc_and_all_heads_have_auditable_calibration(source, weights, tmp_path):
    output = tmp_path / "oof"
    build(source, weights, output)
    report = json.loads((output / "fold_report.json").read_text())
    assert report["used_for_selection"] is False and len(report["folds"]) == 3
    for fold in report["folds"]:
        assert fold["raw"]["num_samples"] == fold["calibrated"]["num_samples"] == 72
        assert 0 <= fold["calibrated"]["confident_error_rate"] <= 1
    for path in (output / "heads").glob("*/checkpoint.pt"):
        checkpoint = torch.load(path, weights_only=True)
        assert checkpoint["epoch"] == 1
        assert not set(checkpoint["fit_instance_ids"]) & set(checkpoint["heldout_instance_ids"])
        assert not set(checkpoint["calibration_instance_ids"]) & set(checkpoint["heldout_instance_ids"])
        if "inner" in path.parent.name:
            assert not set(checkpoint["fit_instance_ids"]) & set(checkpoint["calibration_instance_ids"])


def test_diagnostics_confidence_uses_entropy_gate():
    from policy.oof import _diagnostics
    # Maximum probability reaches .7, but predictive entropy is 1.094 nats.
    logits = torch.log(torch.tensor([[.7, .06, .06, .06, .06, .06]], dtype=torch.float64))
    report = _diagnostics(logits, torch.tensor([1]), 1.)
    assert report["mean_entropy"] > .7
    assert report["confident_count"] == 0
    assert report["confident_coverage"] == 0
    assert report["confident_error_rate"] == 0
    assert report["error_rate_among_confident"] is None
    assert report["diagnostic_metric"] == "predictive_entropy_nats"
    assert report["diagnostic_threshold"] == .7


def test_interrupted_build_reuses_completed_heads(source, weights, tmp_path, monkeypatch):
    import policy.oof as module
    output = tmp_path / "oof"
    original = module._fit_head
    count = 0
    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "_fit_head", fail_second)
    with pytest.raises(RuntimeError, match="interruption"):
        build(source, weights, output)
    completed = list((output / "heads").glob("*/summary.json"))
    assert len(completed) == 1
    prior = {p: (p.stat().st_mtime_ns, file_sha256(p)) for p in completed[0].parent.iterdir()}
    monkeypatch.setattr(module, "_fit_head", original)
    build(source, weights, output)
    assert len(list((output / "heads").glob("*/summary.json"))) == 9
    assert prior == {p: (p.stat().st_mtime_ns, file_sha256(p)) for p in prior}


def test_partial_resume_rejects_a_disappeared_completed_head(source, weights, tmp_path, monkeypatch):
    import policy.oof as module
    output = tmp_path / "oof"
    original, count = module._fit_head, 0
    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "_fit_head", fail_second)
    with pytest.raises(RuntimeError, match="interruption"):
        build(source, weights, output)
    completed = next((output / "heads").glob("*/summary.json")).parent
    preserved = output / "removed_completed_head"
    completed.rename(preserved)
    monkeypatch.setattr(module, "_fit_head", original)
    with pytest.raises(ValueError, match="missing|Missing|checksum"):
        build(source, weights, output)
    assert not completed.exists() and preserved.exists()
