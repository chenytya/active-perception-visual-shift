"""R1 Step 1 sanity gate on a synthetic formal-run tree (no real data needed)."""
import hashlib
import json

import numpy as np
import pytest
import torch
import yaml

from evaluation import r1_sanity as s
from policy.offline import RandomPolicy, ShiftProtocol, OfflineEpisode, run_episode
from policy.shift_bank import save_feature_bank
from policy.strict_oof import KIND
from simulation.camera_views import CameraViewPlanner
from vision.dataset import CLASS_NAMES, VIEW_IDS

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
PROTOCOL = dict(stop_threshold=0.7, cost_weight=0.02, max_views=4, fusion="mean", min_views=2)
CONDITIONS = ("iid_normal", "low_light", "partial_occlusion")


def _group(instance_index, split, condition="iid_normal"):
    name, instance = CLASS_NAMES[instance_index % 6], f"inst_{instance_index}"
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    return dict(group_id=f"{instance}_start_000_{condition}", instance_id=instance, class_name=name,
                class_index=instance_index % 6, split=split, condition=condition, start_index=0, seed=1,
                images=[f"{split}/{name}/{instance}/start_000/{condition}/{v}.png" for v in VIEW_IDS],
                source_root="root", source_uid=instance, source_sha256=digest(instance),
                geometry_sha256=digest(instance + "g"))


def _head(rng, scale=0.08):
    return rng.normal(0, scale, (6, 512)), rng.normal(0, 0.1, 6)


def _save_checkpoint(path, weight, bias, conv):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state={"backbone.conv1.weight": torch.tensor(conv, dtype=torch.float32),
                                 "backbone.fc.weight": torch.tensor(weight, dtype=torch.float32),
                                 "backbone.fc.bias": torch.tensor(bias, dtype=torch.float32)}), path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_formal_run(tmp_path):
    """A tiny formal-run tree with every artifact the sanity script reads, mutually consistent."""
    rng = np.random.default_rng(0)
    root = tmp_path / "formal"
    groups = ([_group(i, "train") for i in range(12)] + [_group(12 + i, "val") for i in range(6)]
              + [_group(18 + i, "test", c) for i in range(6) for c in CONDITIONS])
    embeddings = rng.normal(0, 1, (len(groups), 6, 512)).astype(np.float32)
    for index, group in enumerate(groups):                # make the class mostly recoverable
        embeddings[index, :, group["class_index"]] += 4.0
    unit = np.array([CameraViewPlanner.view_position(v, (0, 0, 0), 2.0) for v in VIEW_IDS], np.float32)
    arrays = dict(embeddings=embeddings, positions=np.tile(unit, (len(groups), 1, 1)),
                  radii=np.full(len(groups), 2.0, np.float32))

    conv = rng.normal(0, 1, (4, 3, 3, 3))
    weight, bias = _head(rng)
    weight[np.arange(6), np.arange(6)] += 1.0
    temperature = 1.33
    _save_checkpoint(root / "recognizer" / "best.pt", weight, bias, conv)
    (root / "recognizer" / "calibration.json").write_text(json.dumps(dict(temperature=temperature)))
    production_probs = s.softmax(s.recover_logits(embeddings, weight, bias), temperature).astype(np.float32)
    production = save_feature_bank(groups, dict(arrays, probabilities=production_probs),
                                   dict(recipe=dict(kind="production"), source_paths={}), root / "bank")

    strict_groups = [dict(g) for g in groups]
    strict_probs = production_probs.copy()
    records = []
    for fold in (0, 1):
        fold_weight, fold_bias = _head(rng)
        fold_weight[np.arange(6), np.arange(6)] += 1.0
        fold_temperature = 1.1 + 0.2 * fold
        directory = root / "oof_recognizers" / f"fold_{fold}"
        _save_checkpoint(directory / "best.pt", fold_weight, fold_bias, conv)
        (directory / "calibration.json").write_text(json.dumps(dict(temperature=fold_temperature)))
        rows = [i for i, g in enumerate(groups) if g["split"] == "train" and i % 2 == fold]
        strict_probs[rows] = s.softmax(s.recover_logits(embeddings[rows], fold_weight, fold_bias), fold_temperature)
        for i in rows:
            strict_groups[i]["oof"] = dict(kind=KIND, outer_fold=fold)
        records.append(dict(outer_fold=fold, temperature=fold_temperature,
                            recognizer_checkpoint_sha256=_sha(directory / "best.pt"),
                            calibration_sha256=_sha(directory / "calibration.json")))
    save_feature_bank(strict_groups, dict(arrays, probabilities=strict_probs),
                      dict(recipe=dict(kind="strict"), source_paths={}), root / "strict_bank")
    (root / "strict_bank" / "fold_records.json").write_text(json.dumps(records))

    (root / "protocol").mkdir(parents=True)
    (root / "protocol" / "selection.json").write_text(json.dumps(dict(protocol=PROTOCOL)))
    protocol = ShiftProtocol(**PROTOCOL)
    (root / "benchmark").mkdir(parents=True)
    (root / "benchmark" / "selection_frozen.json").write_text(json.dumps(dict(protocol=PROTOCOL)))
    expected = {}
    with (root / "benchmark" / "episodes.jsonl").open("w") as stream:
        for split in ("val", "test"):
            bank = production.for_split(split)
            fixed = s.replay_fixed_sequence(bank, protocol)
            expected[split] = {c: {k: round(v[k], 4) for k in ("accuracy", "views", "cost", "utility")}
                               for c, v in s.summarize(fixed, 0.02).items()}
            for index, record in enumerate(fixed):
                record.update(method="fixed_sequence", policy_seed=0, group_metadata=bank.groups[index])
                stream.write(json.dumps(record) + "\n")
            for index in range(len(bank.groups)):
                record = run_episode(OfflineEpisode(bank, index, protocol), RandomPolicy(index))
                record.update(method="random", policy_seed=11, group_metadata=bank.groups[index])
                stream.write(json.dumps(record) + "\n")

    cfg = yaml.safe_load((ROOT / "configs" / "r1_fusion.yaml").read_text())
    cfg["formal_run"] = str(root)
    cfg["sanity"]["expected_fixed_sequence"] = expected
    config = tmp_path / "r1.yaml"
    config.write_text(yaml.safe_dump(cfg))
    return root, config


def _run(config, out):
    from scripts.r1_sanity import main
    return main(["--config", str(config), "--output-dir", str(out)])


def test_sanity_gate_passes_on_a_consistent_run(tmp_path):
    _, config = make_formal_run(tmp_path)
    assert _run(config, tmp_path / "out") == 0
    report = json.loads((tmp_path / "out" / "sanity.json").read_text())
    assert report["passed"]
    checks = report["checks"]
    assert set(checks) == {"logit_recovery", "frozen_backbone", "fixed_sequence", "refusion"}
    assert checks["logit_recovery"]["production"]["max_abs_diff"] < 1e-6
    assert checks["logit_recovery"]["production"]["splits"] == ["test", "val"]
    assert checks["logit_recovery"]["production"]["excluded_train_groups"] == 12
    assert checks["frozen_backbone"]["embeddings"]["groups"] == 12
    assert checks["fixed_sequence"]["test"]["benchmark"]["replayed"] == 18
    assert checks["refusion"]["episodes"] == 2 * (6 + 18)


def test_sanity_gate_fails_when_a_fold_backbone_differs(tmp_path):
    root, config = make_formal_run(tmp_path)
    path = root / "oof_recognizers" / "fold_1" / "best.pt"
    state = torch.load(path, weights_only=True)
    state["model_state"]["backbone.conv1.weight"] += 1e-3
    torch.save(state, path)
    records = json.loads((root / "strict_bank" / "fold_records.json").read_text())
    records[1]["recognizer_checkpoint_sha256"] = _sha(path)
    (root / "strict_bank" / "fold_records.json").write_text(json.dumps(records))
    assert _run(config, tmp_path / "out") == 1
    report = json.loads((tmp_path / "out" / "sanity.json").read_text())
    backbone = report["checks"]["frozen_backbone"]
    assert not backbone["passed"] and backbone["checkpoints"]["fold_1_vs_production"]["differing_tensors"] == 1
    assert report["checks"]["logit_recovery"]["passed"]          # the head itself is untouched


def test_sanity_gate_refuses_a_fold_checkpoint_that_differs_from_its_record(tmp_path):
    root, config = make_formal_run(tmp_path)
    (root / "oof_recognizers" / "fold_0" / "calibration.json").write_text(json.dumps(dict(temperature=9.0)))
    with pytest.raises(SystemExit, match="fold 0"):
        _run(config, tmp_path / "out")


def test_sanity_gate_detects_a_benchmark_episode_that_does_not_replay(tmp_path):
    root, config = make_formal_run(tmp_path)
    path = root / "benchmark" / "episodes.jsonl"
    lines = path.read_text().splitlines()
    record = json.loads(lines[0])
    assert record["method"] == "fixed_sequence"
    record["prediction"] = (record["prediction"] + 1) % 6
    lines[0] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")
    assert _run(config, tmp_path / "out") == 1
    checks = json.loads((tmp_path / "out" / "sanity.json").read_text())["checks"]
    assert checks["fixed_sequence"]["val"]["benchmark"]["mismatches"] == 1
    assert checks["refusion"]["prediction_mismatches"] == 1


def test_logit_recovery_flags_a_wrong_temperature():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 1, (3, 6, 512))
    w, b = _head(rng, 0.2)
    p = s.softmax(s.recover_logits(e, w, b), 1.3)
    assert s.check_logit_recovery(p, e, w, b, 1.3, atol=1e-9)["passed"]
    assert not s.check_logit_recovery(p, e, w, b, 1.0, atol=1e-4)["passed"]


def test_production_recovery_skips_out_of_fold_train_rows():
    groups = [dict(split="train"), dict(split="val"), dict(split="train"), dict(split="test")]
    assert s.production_recovery_rows(groups).tolist() == [1, 3]
    with pytest.raises(ValueError, match="non-train"):
        s.production_recovery_rows([dict(split="train")])


def test_benchmark_comparison_tolerates_platform_cost_noise_but_not_more():
    record = dict(group_id="g", prediction=1, num_views=2, termination_reason="stop", total_cost_normalized=3.0322476,
                  trace=[dict(view_id="FRONT", probabilities=[0.5, 0.5]), dict(view_id="LEFT", probabilities=[0.9, 0.1])])
    near = dict(record, total_cost_normalized=record["total_cost_normalized"] + 1.2e-7)
    far = dict(record, total_cost_normalized=record["total_cost_normalized"] + 1e-4)
    result = s.compare_to_benchmark([record], [near], atol=1e-6)
    assert result["passed"] and result["max_cost_diff"] > 1e-7
    result = s.compare_to_benchmark([record], [far], atol=1e-6)
    assert not result["passed"] and result["first_mismatches"][0]["reason"] == "cost"


def test_compare_to_published_uses_table_rounding():
    summary = dict(iid_normal=dict(accuracy=0.98333, views=2.334, cost=0.9149, utility=0.96507))
    assert s.compare_to_published(summary, dict(iid_normal=dict(accuracy=0.9833, views=2.33, cost=0.91,
                                                                utility=0.9651)))["passed"]
    assert not s.compare_to_published(summary, dict(iid_normal=dict(accuracy=0.9750)))["passed"]
    assert not s.compare_to_published({}, dict(low_light=dict(accuracy=0.9)))["passed"]


def test_refusion_detects_a_different_fusion_rule(tmp_path):
    _, _ = make_formal_run(tmp_path)
    from policy.feature_bank import load_feature_bank
    bank = load_feature_bank(tmp_path / "formal" / "bank")
    records = s.read_episodes(tmp_path / "formal" / "benchmark" / "episodes.jsonl")
    assert s.check_refusion(bank, records, rule="mean", atol=1e-6)["passed"]
    assert s.check_refusion(bank, records, rule="geo", atol=1e-6)["max_abs_diff"] > 1e-6


def test_final_test_is_refused(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(dict(method="fixed_sequence", split="final_test")) + "\n")
    with pytest.raises(RuntimeError, match="final-test"):
        s.read_episodes(path)
    with pytest.raises(RuntimeError, match="final-test"):
        s.assert_no_final_test(type("B", (), dict(groups=[dict(split="final_test")]))(), "bank")
