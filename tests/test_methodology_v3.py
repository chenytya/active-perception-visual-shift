"""Methodology v3: object roles, Normal-only development data, separate selection roles, strict OOF
with recognizer_val/calibration, unified 0.02 movement cost, STOP semantics, the 531-d belief state,
shared PPO normalization, and the evaluation-only clairvoyant ceiling."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch
from PIL import Image

from policy.actions import ACTIONS, Action
from policy.feature_bank import FeatureBank
from policy.offline import OfflineEpisode, ShiftProtocol, generate_demonstrations, run_episode
from simulation.methodology_v3 import (CLASS_NAMES, DATA_SPLIT, DEVELOPMENT_SPLITS, ORIGIN, SPLITS, TARGET_PER_CLASS,
                                       development_jobs, instance_ids, validate_manifest)
from vision.dataset import VIEW_IDS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/methodology_v3/frozen_assets_methodology_v3.json"
DIVERSITY = ROOT / "data/manifests/diversity_v3/frozen_assets_diversity_v3.json"
CONFIG = ROOT / "configs/methodology_v3.yaml"
STOP = ACTIONS.index(Action.STOP)


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8")), json.loads(DIVERSITY.read_text(encoding="utf-8"))


def _config():
    import yaml
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


# --- 1. object roles ------------------------------------------------------------------------

def test_role_sizes_and_exact_class_balance():
    manifest, diversity = _manifest()
    counts = validate_manifest(manifest, diversity)["counts"]
    assert all(counts[f"{c}/{s}"] == TARGET_PER_CLASS[s] for c in CLASS_NAMES for s in SPLITS)
    sizes = Counter(i["split"] for i in manifest["instances"])
    assert sizes == dict(train=72, recognizer_val=12, calibration=12, policy_val=18, dev_test=12, final_test=30)
    for role, per_class in (("recognizer_val", 2), ("calibration", 2), ("policy_val", 3), ("train", 12)):
        assert Counter(i["class_name"] for i in manifest["instances"] if i["split"] == role) == {c: per_class for c in CLASS_NAMES}


def test_the_72_training_and_18_policy_val_objects_are_the_diversity_v3_ones_unchanged():
    manifest, diversity = _manifest()
    for old_role, new_role in (("train", "train"), ("val", "policy_val")):
        old = {i["instance_id"]: i for i in diversity["instances"] if i["split"] == old_role}
        new = {i["instance_id"]: i for i in manifest["instances"] if i["split"] == new_role}
        assert old.keys() == new.keys() and len(old) == {"train": 72, "val": 18}[old_role]
        for iid in old:
            for field in ("uid", "source_sha256", "geometry_sha256", "usd_sha256", "family_id", "pose_euler_xyz_deg"):
                assert new[iid][field] == old[iid][field]
    assert {i["data_split"] for i in manifest["instances"] if i["split"] == "policy_val"} == {"val"}
    assert DATA_SPLIT["policy_val"] == "val" and DATA_SPLIT["recognizer_val"] == "recognizer_val"


def test_all_roles_are_object_disjoint_and_development_objects_are_new_and_independent():
    manifest, diversity = _manifest()
    roles = {role: instance_ids(manifest, role) for role in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not roles[a] & roles[b], (a, b)
    development = [i for i in manifest["instances"] if i["split"] in DEVELOPMENT_SPLITS]
    old = diversity["instances"]
    assert len(development) == 24 and all(i["origin"] == ORIGIN for i in development)
    for field in ("uid", "source_sha256", "geometry_sha256", "usd_sha256", "family_id"):
        values = [i[field] for i in development]
        assert len(set(values)) == 24 and not set(values) & {i[field] for i in old}
    authors = lambda items: {(i.get("author_username") or i.get("author") or "").lower() for i in items}
    assert not authors(development) & authors(old) and len(authors(development)) == 24
    assert all(i["quality_accepted"] and i["license"]["slug"] in ("by", "cc0") for i in development)


def test_development_roles_are_subtype_balanced_and_recorded_once():
    manifest, _ = _manifest()
    development = [i for i in manifest["instances"] if i["split"] in DEVELOPMENT_SPLITS]
    assert all(i.get("subtype") for i in development) and "development_assignment" in manifest
    paired = {"can": {"aerosol can", "conventional drink/food can"}, "bottle": {"wine bottle", "non-wine bottle"},
              "bowl": {"unglazed earthenware bowl", "glazed ceramic bowl"}}
    for cls, subtypes in paired.items():
        for role in DEVELOPMENT_SPLITS:
            assert {i["subtype"] for i in development if i["class_name"] == cls and i["split"] == role} == subtypes
    for cls in CLASS_NAMES:
        members = [i for i in development if i["class_name"] == cls]
        for subtype, count in Counter(i["subtype"] for i in members).items():
            if count == 2:
                assert {i["split"] for i in members if i["subtype"] == subtype} == set(DEVELOPMENT_SPLITS), (cls, subtype)
    review = json.loads((ROOT / "data/manifests/methodology_v3/qa_review.json").read_text(encoding="utf-8"))
    recorded = {r["uid"]: (r["development_role"], r["subtype"]) for r in review["records"] if r.get("development_role")}
    assert {i["uid"]: (i["split"], i["subtype"]) for i in development} == recorded


def test_validator_rejects_role_leakage_and_imbalance():
    manifest, diversity = _manifest()
    broken = json.loads(json.dumps(manifest))
    item = next(i for i in broken["instances"] if i["split"] == "calibration")
    item["geometry_sha256"] = next(i for i in broken["instances"] if i["split"] == "train")["geometry_sha256"]
    with pytest.raises(ValueError, match="Duplicate geometry_sha256"):
        validate_manifest(broken)
    moved = json.loads(json.dumps(manifest))
    next(i for i in moved["instances"] if i["split"] == "recognizer_val")["split"] = "calibration"
    with pytest.raises(ValueError, match="balance"):
        validate_manifest(moved)
    old_role = json.loads(json.dumps(manifest))
    next(i for i in old_role["instances"] if i["split"] == "policy_val")["split"] = "recognizer_val"
    with pytest.raises(ValueError, match="only the new methodology-v3 objects"):
        validate_manifest(old_role)


def test_development_render_jobs_are_normal_only_with_ten_starts_and_the_shared_seeding():
    from simulation.dataset_protocol import BASE_SEED
    manifest, _ = _manifest()
    jobs = list(development_jobs(manifest["instances"]))
    assert len(jobs) == 24 * 10 and {j["condition"] for j in jobs} == {"iid_normal"}
    assert {j["split"] for j in jobs} == set(DEVELOPMENT_SPLITS)
    assert all(j["seed"] == BASE_SEED + j["start_index"] and j["start_count"] == 10 for j in jobs)


# --- 2-5. Normal-only data, augmentation, separate roles -----------------------------------------

def _png(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[:, :, value % 3] = 40 + value
    Image.fromarray(rgb).save(path)
    return path, rgb


def _row(root, split, label, instance, condition, value):
    name = CLASS_NAMES[label]
    relative = f"{split}/{name}/{instance}/{condition}/FRONT.png"
    path, rgb = _png(root, relative, value)
    return dict(split=split, class_name=name, class_index=label, instance_id=instance, source_uid=instance,
                source_sha256=hashlib.sha256(instance.encode()).hexdigest(),
                geometry_sha256=hashlib.sha256((instance + "g").encode()).hexdigest(), condition=condition,
                view_id="FRONT", image=relative, rgb_shape=[512, 512, 3],
                image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())


def _index(root, rows):
    (root / "dataset_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fixture(tmp_path):
    """Primary (train/val/test, Normal), a supplement with low-light train/val rows, a development cache."""
    from vision.dataset import prepare_dataset
    primary, supplement, development = tmp_path / "primary", tmp_path / "supplement", tmp_path / "development"
    rows = []
    for label in range(6):
        for k in range(3):
            rows.append(_row(primary, "train", label, f"train_{label}_{k}", "iid_normal", 10 * label + k))
        rows.append(_row(primary, "val", label, f"policyval_{label}", "iid_normal", 70 + label))
        rows.append(_row(primary, "test", label, f"test_{label}", "iid_normal", 80 + label))
    _index(primary, rows)
    shifted = [_row(supplement, "train", label, f"train_{label}_0", "low_light", 90 + label) for label in range(6)]
    shifted += [_row(supplement, "val", label, f"policyval_{label}", "low_light", 100 + label) for label in range(6)]
    _index(supplement, shifted)
    dev = [_row(development, split, label, f"{split}_{label}", "iid_normal", 110 + 6 * i + label)
           for i, split in enumerate(DEVELOPMENT_SPLITS) for label in range(6)]
    _index(development, dev)
    caches = {}
    for name, source, kind in (("primary", primary, {}), ("supplement", supplement, dict(supplement=True)),
                               ("development", development, dict(development=True))):
        prepare_dataset(source, tmp_path / f"{name}_cache", image_size=32, **kind)
        caches[name] = tmp_path / f"{name}_cache"
    return caches


TINY = dict(pretrained=False, head_epochs=1, finetune_epochs=1, batch_size=4, amp=False, cpu_threads=1)


def _record_loads(monkeypatch):
    from vision.dataset import PreparedImageDataset
    loaded = []
    original = PreparedImageDataset.__getitem__

    def recording(self, index):
        row = self.rows[int(index)]
        loaded.append((self.split, row["instance_id"], row["condition"]))
        return original(self, index)

    monkeypatch.setattr(PreparedImageDataset, "__getitem__", recording)
    return loaded


def test_recognizer_uses_recognizer_val_to_stop_calibration_to_calibrate_and_normal_only_to_train(tmp_path, monkeypatch):
    from vision.train import run_training
    caches = _fixture(tmp_path)
    loaded = _record_loads(monkeypatch)
    summary = run_training(caches["primary"], tmp_path / "rec", TINY, device="cpu", supplement_dir=caches["supplement"],
                           development_dir=caches["development"], train_conditions=("iid_normal",))
    splits = Counter(split for split, _, _ in loaded)
    assert set(splits) == {"train", "recognizer_val", "calibration"}            # policy_val ('val') never loaded
    assert {c for _, _, c in loaded} == {"iid_normal"}                          # no low light anywhere
    assert summary["early_stopping_instance_ids"] == sorted(f"recognizer_val_{c}" for c in range(6))
    assert summary["calibration_instance_ids"] == sorted(f"calibration_{c}" for c in range(6))
    calibration = json.loads((tmp_path / "rec" / "calibration.json").read_text())
    assert calibration["fitted_on"] == "calibration" and calibration["calibration_instance_ids"] == summary["calibration_instance_ids"]
    recipe = json.loads((tmp_path / "rec" / "run_recipe.json").read_text())
    assert recipe["train_conditions"] == ["iid_normal"] and recipe["development"]["calibration_split"] == "calibration"
    assert summary["train_images"] == 18                                         # the 6 low-light rows were dropped


def test_strict_fold_recognizers_stop_on_recognizer_val_and_calibrate_on_calibration(tmp_path, monkeypatch):
    from policy.strict_oof import strict_folds, train_fold_recognizers, verify_fold_record
    caches = _fixture(tmp_path)
    groups = [dict(instance_id=f"train_{c}_{k}", class_index=c, split="train") for c in range(6) for k in range(3)]
    fold = strict_folds(groups)[0]
    loaded = _record_loads(monkeypatch)
    (record,) = train_fold_recognizers(tmp_path / "oof", caches["primary"], [fold], TINY, device="cpu",
                                       supplement_dir=caches["supplement"], development_dir=caches["development"],
                                       train_conditions=("iid_normal",))
    held = set(fold["heldout_instance_ids"])
    assert not {i for _, i, _ in loaded} & held and {c for _, _, c in loaded} == {"iid_normal"}
    assert record["early_stopping_instance_ids"] == sorted(f"recognizer_val_{c}" for c in range(6))
    assert record["calibration_instance_ids"] == sorted(f"calibration_{c}" for c in range(6))
    assert record["calibration_split"] == "calibration" and record["train_conditions"] == ["iid_normal"]
    checks = record["checks"]
    assert checks["heldout_not_in_early_stopping"] and checks["heldout_not_in_calibration"]
    assert checks["early_stopping_not_in_calibration"] and checks["training_not_in_early_stopping"]
    leaked = dict(record, calibration_instance_ids=record["calibration_instance_ids"] + record["early_stopping_instance_ids"][:1])
    with pytest.raises(ValueError, match="early_stopping_not_in_calibration"):
        verify_fold_record(leaked)


def test_development_sources_are_normal_only_and_roles_cannot_overlap(tmp_path):
    from vision.dataset import _read_source_rows, prepare_dataset
    from vision.train import run_training
    source = tmp_path / "dev"
    rows = [_row(source, "recognizer_val", 0, "a", "low_light", 1), _row(source, "calibration", 1, "b", "iid_normal", 2)]
    _index(source, rows)
    with pytest.raises(ValueError, match="Unexpected condition"):
        _read_source_rows(source, development=True)
    caches = _fixture(tmp_path / "f")
    overlap = tmp_path / "overlap"
    _index(overlap, [_row(overlap, "recognizer_val", 0, "train_0_0", "iid_normal", 3), _row(overlap, "calibration", 1, "x", "iid_normal", 4)])
    with pytest.raises(ValueError, match="leakage across splits|leakage"):
        prepare_dataset(overlap, tmp_path / "overlap_cache", image_size=32, development=True)
        run_training(caches["primary"], tmp_path / "r", TINY, device="cpu", development_dir=tmp_path / "overlap_cache")


def test_bank_filter_keeps_normal_train_val_and_every_test_condition():
    from policy.shift_bank import filter_train_val_conditions
    groups = [dict(split=s, condition=c) for s in ("train", "val", "test") for c in ("iid_normal", "low_light", "partial_occlusion")]
    stacks, positions, radii = np.arange(9)[:, None], np.arange(9)[:, None], np.arange(9)
    kept, kept_stacks, _, _ = filter_train_val_conditions(groups, stacks, positions, radii, ("iid_normal",))
    assert [(g["split"], g["condition"]) for g in kept] == [("train", "iid_normal"), ("val", "iid_normal"), ("test", "iid_normal"),
                                                          ("test", "low_light"), ("test", "partial_occlusion")]
    assert kept_stacks[:, 0].tolist() == [0, 3, 6, 7, 8]


def test_pipeline_guards_reject_shifted_or_development_data_in_policy_paths(tmp_path):
    from policy.shift_pipeline import _assert_selection_clean
    manifest_path = tmp_path / "m.json"
    manifest_path.write_text(json.dumps(dict(instances=[dict(instance_id="dev", split="calibration")])))
    cfg = dict(normal_only=True, manifest=str(manifest_path))
    _assert_selection_clean([dict(instance_id="a", split="train", condition="iid_normal"),
                             dict(instance_id="t", split="test", condition="low_light")], cfg, "ok")
    with pytest.raises(ValueError, match="low-light or occlusion"):
        _assert_selection_clean([dict(instance_id="a", split="val", condition="partial_occlusion")], cfg, "x")
    with pytest.raises(ValueError, match="recognizer_val/calibration object"):
        _assert_selection_clean([dict(instance_id="dev", split="train", condition="iid_normal")], cfg, "x")


def test_config_uses_no_target_shift_augmentation_and_flip_only_changes_orientation():
    from vision.train import augment_batch, validate_augmentation
    cfg = validate_augmentation(_config()["recognizer"]["augmentation"])
    assert cfg["brightness_probability"] == cfg["gamma_probability"] == cfg["erase_probability"] == 0
    assert cfg["flip_probability"] == .5
    from vision.preprocessing import IMAGENET_MEAN, IMAGENET_STD
    pixels = torch.randint(0, 256, (16, 3, 8, 8)).float() / 255
    mean, std = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    images = (pixels - mean) / std
    out = augment_batch(images, cfg, torch.Generator().manual_seed(0))
    for i in range(len(images)):
        assert torch.allclose(out[i], images[i], atol=1e-5) or torch.allclose(out[i], images[i].flip(-1), atol=1e-5)


# --- 8. one movement cost ---------------------------------------------------------------------

def test_one_movement_cost_coefficient_everywhere():
    from policy.shift_pipeline import _check_costs, _teacher_cost_weight
    cfg = _config()
    assert cfg["movement_cost_weight"] == cfg["teacher_cost_weight"] == cfg["oracle_cost_weight"] == .02
    assert cfg["ppo"]["cost_weight"] == cfg["utility_cost_weight"] == .02 and _teacher_cost_weight(cfg) == .02
    _check_costs(cfg)
    with pytest.raises(ValueError, match="movement_cost_weight"):
        _check_costs(dict(cfg, utility_cost_weight=.05))
    with pytest.raises(ValueError, match="movement_cost_weight"):
        _check_costs(dict(cfg, ppo=dict(cfg["ppo"], cost_weight=.05)))


# --- 7. STOP semantics ------------------------------------------------------------------------

def _bank(count=4, confident_front=True):
    groups = []
    for index in range(count):
        name, iid = CLASS_NAMES[index % 6], f"val_{index}"
        groups.append(dict(group_id=f"{iid}_g", instance_id=iid, class_index=index % 6, class_name=name, split="val",
                           condition="iid_normal", start_index=0, seed=1, source_root="fixture",
                           images=[f"val/{name}/{iid}/{v}.png" for v in VIEW_IDS]))
    probabilities = np.full((count, 6, 6), .02, np.float32)
    for index in range(count):
        probabilities[index, :, index % 6] = .9
        if not confident_front:
            probabilities[index, 0] = 1 / 6
    probabilities /= probabilities.sum(-1, keepdims=True)
    rng = np.random.default_rng(0)
    return FeatureBank(groups, probabilities, rng.normal(size=(count, 6, 512)).astype(np.float32),
                       np.tile(np.array([(0, -2, 0), (-2, 0, 0), (2, 0, 0), (0, 0, 2), (0, 2, 0), (0, -1, 0)], np.float32), (count, 1, 1)),
                       np.full(count, 2.0, np.float32), manifest={"fingerprint": "toy"})


class _Always:
    def __init__(self, action):
        self.action = action

    def select(self, state):
        if self.action == Action.STOP:
            return Action.STOP
        return next(a for a in ACTIONS[:-1] if state.legal_action_mask[ACTIONS.index(a)])


def test_learned_stop_is_legal_right_after_front_and_ends_with_one_view():
    protocol = ShiftProtocol(.7, .02, 4, "mean", 2)
    env = OfflineEpisode(_bank(), 0, protocol)
    env.reset()
    assert env.state().legal_action_mask[STOP]
    record = run_episode(OfflineEpisode(_bank(), 0, protocol), _Always(Action.STOP))
    assert record["termination_reason"] == "policy_stop" and record["num_views"] == 1


def test_automatic_confidence_stop_still_waits_for_two_views():
    protocol = ShiftProtocol(.7, .02, 4, "mean", 2)
    record = run_episode(OfflineEpisode(_bank(), 0, protocol), _Always(Action.LEFT))
    assert record["termination_reason"] == "confidence_threshold" and record["num_views"] == 2
    assert record["initial_uncertainty"] <= .7      # confident at FRONT, yet min_views=2 kept it going


# --- 10. the 531-d belief state ----------------------------------------------------------------

def test_policy_state_is_531_dimensions_with_the_fused_posterior_of_acquired_views_only():
    from policy.ppo import ActorCritic, state_tensors, state_widths
    from policy.train_bc import _model
    bank = _bank(confident_front=False)
    env = OfflineEpisode(bank, 1, ShiftProtocol(.7, .02, 4, "mean", 2))
    env.reset()
    env.step(Action.TOP)
    state = env.state()
    expected = bank.probabilities[1, [0, VIEW_IDS.index("TOP")]].astype(np.float64).mean(axis=0)
    assert np.allclose(state.class_probabilities, expected) and state.class_probabilities.shape == (6,)
    assert int(np.argmax(state.class_probabilities)) == bank.groups[1]["class_index"]   # class order follows CLASS_NAMES
    widths = state_widths(belief=True)
    assert widths == (512, 6, 1, 6, 6, 6) and sum(widths[:-1]) == 531                 # legal mask is not an input
    assert _model("full", 128, belief=True).network[0].in_features == 531
    assert ActorCritic(belief_state=True).actor[0].in_features == 531
    tensors = state_tensors([state], belief=True)
    assert torch.allclose(tensors[1][0].double(), torch.from_numpy(state.class_probabilities).double())
    assert tensors[-1].dtype == torch.bool and len(tensors) == 6


def _belief_bc(tmp_path, bank, normalization=None):
    from policy.train_bc import train_bc
    protocol = ShiftProtocol(.7, .02, 4, "mean", 2)
    data = generate_demonstrations(bank, protocol, class_probabilities=True)
    assert "class_probabilities" not in generate_demonstrations(bank, protocol)   # legacy fields unchanged
    assert data["class_probabilities"].shape == (len(data["actions"]), 6)
    train_bc(data, data, tmp_path / "bc", variant="full", seed=11, config=dict(belief_state=True, epochs=2, patience=1, cpu_threads=1),
             identity={}, normalization=normalization)
    return tmp_path / "bc" / "best.pt", protocol


def test_bc_and_ppo_consume_the_same_belief_state_and_ppo_bc_starts_as_bc(tmp_path):
    from policy.ppo import ActorCritic
    from policy.shift_pipeline import _check_state_definition
    from policy.train_bc import LearnedBCPolicy
    bank = _bank(6, confident_front=False)
    checkpoint, protocol = _belief_bc(tmp_path, bank)
    bc = LearnedBCPolicy(checkpoint)
    ppo = ActorCritic.from_bc(checkpoint, belief_state=True)
    for index in range(len(bank.groups)):
        env = OfflineEpisode(bank, index, protocol)
        env.reset()
        state = env.state()
        legal = state.legal_action_mask
        logits = ppo(*__import__("policy.ppo", fromlist=["state_tensors"]).state_tensors([state], belief=True))[0][0]
        assert torch.allclose(logits[torch.from_numpy(legal)], torch.from_numpy(bc.logits(state)[legal]))
        assert ppo.select(state) == bc.select(state)
    with pytest.raises(ValueError, match="525-d vs 531-d"):
        ActorCritic.from_bc(checkpoint, belief_state=False)
    with pytest.raises(ValueError, match="must agree"):
        _check_state_definition(dict(bc=dict(training=dict(belief_state=True)), ppo=dict(belief_state=False)))
    assert _check_state_definition(_config()) is True


def test_belief_no_stop_actor_never_selects_stop():
    from policy.ppo import ActorCritic
    bank = _bank()
    torch.manual_seed(3)
    model = ActorCritic(belief_state=True, allow_stop=False)
    with torch.no_grad():
        model.actor[2].bias[STOP] = 1e6
    for index in range(len(bank.groups)):
        env = OfflineEpisode(bank, index, ShiftProtocol(.7, .02, 4, "mean", 2))
        env.reset()
        assert model.select(env.state()) != Action.STOP


# --- 9. one normalization for all four PPO variants ---------------------------------------------

def test_all_four_ppo_variants_and_bc_share_one_normalization(tmp_path, monkeypatch):
    from test_shift_pipeline import _write_bank
    from policy import shift_pipeline as pipeline
    from policy.shift_bank import save_feature_bank
    production = _write_bank(tmp_path)
    monkeypatch.setattr("policy.shift_pipeline._code_hashes", lambda: {})
    save_feature_bank(production.groups, dict(probabilities=production.probabilities, embeddings=production.embeddings + 1,
                      positions=production.positions, radii=production.radii),
                      dict(recipe=dict(kind="strict stand-in"), source_paths={}), tmp_path / "strict_bank")
    cfg = dict(seeds=[11], oracle_cost_weight=.02, teacher_cost_weight=.02, utility_cost_weight=.02, movement_cost_weight=.02,
               max_views=4, unified_oracle=True, fixed_protocol=dict(stop_threshold=.7, fusion="mean", min_views=2),
               oof_mode="strict", shared_policy_normalization=True,
               bc=dict(variants=["full"], training=dict(epochs=2, patience=1, cpu_threads=1, belief_state=True)),
               ppo=dict(updates=1, episodes_per_update=8, ppo_epochs=1, minibatch_size=8, cpu_threads=1, eval_interval=1,
                        target_kl=.5, lr=.001, cost_weight=.02, belief_state=True),
               ppo_variants={"ppo_bc": dict(init="bc", allow_stop=True), "ppo_bc_nostop": dict(init="bc", allow_stop=False),
                             "ppo_scratch": dict(init="random", allow_stop=True), "ppo_scratch_nostop": dict(init="random", allow_stop=False)})
    pipeline.stage_protocol(tmp_path, cfg)
    pipeline.stage_bc(tmp_path, cfg)
    pipeline.stage_ppo(tmp_path, cfg)
    saved = torch.load(tmp_path / "normalization" / "policy_normalization.pt", weights_only=True)
    from policy.train_ppo import embedding_normalization
    from policy.feature_bank import load_feature_bank
    mean, std = embedding_normalization(load_feature_bank(tmp_path / "strict_bank").for_split("train"))
    assert torch.equal(saved["embedding_mean"], mean) and torch.equal(saved["embedding_std"], std)
    bc = torch.load(tmp_path / "bc" / "models" / "full" / "seed_11" / "best.pt", weights_only=True)
    assert torch.equal(bc["embedding_mean"], mean) and torch.equal(bc["embedding_std"], std) and bc["belief_state"] is True
    for name in cfg["ppo_variants"]:
        initial = torch.load(tmp_path / "ppo" / name / "seed_11" / "initial.pt", weights_only=True)["model_state_dict"]
        assert torch.equal(initial["embedding_mean"], mean) and torch.equal(initial["embedding_std"], std), name
        assert initial["actor.0.weight"].shape == (128, 531)
        recipe = json.loads((tmp_path / "ppo" / name / "stage_recipe.json").read_text())
        assert recipe["shared_policy_normalization_sha256"] == hashlib.sha256((tmp_path / "normalization" / "policy_normalization.pt").read_bytes()).hexdigest()


def test_ppo_bc_refuses_a_bc_checkpoint_with_a_different_normalization(tmp_path):
    from policy.train_ppo import train_ppo
    bank = _bank(6, confident_front=False)
    checkpoint, protocol = _belief_bc(tmp_path, bank)
    train = FeatureBank([dict(g, split="train", instance_id="t" + g["instance_id"], group_id="t" + g["group_id"],
                              images=[i.replace("val/", "train/") for i in g["images"]]) for g in bank.groups],
                        bank.probabilities, bank.embeddings, bank.positions, bank.radii, manifest={"fingerprint": "toy-train"})
    other = (torch.zeros(512), torch.full((512,), 2.0))
    with pytest.raises(ValueError, match="shared policy normalization"):
        train_ppo(train, bank, checkpoint, tmp_path / "ppo", seed=11, protocol=protocol, normalization=other, identity={},
                  config=dict(updates=1, episodes_per_update=4, ppo_epochs=1, minibatch_size=4, cpu_threads=1, eval_interval=1,
                              cost_weight=.02, belief_state=True))


# --- 12. clairvoyant ceiling ------------------------------------------------------------------

def test_clairvoyant_ceiling_enumerates_legal_trajectories_and_bounds_every_policy():
    from evaluation.clairvoyant_ceiling import policy_gaps, scene_ceiling, scene_trajectories
    from vision.uncertainty import predictive_entropy
    bank = _bank(3, confident_front=False)
    protocol = ShiftProtocol(.7, .02, 3, "mean", 2)
    trajectories = scene_trajectories(bank, 0, protocol, .02)
    # Derive the count from the protocol: FRONT is a decision point (STOP or 5 moves); after a move the
    # scene either stops automatically (fused entropy <= 0.7 with 2 views) or is a decision point again
    # (STOP or 4 moves, each ending at the budget of 3 views).
    expected = 1
    for view in range(1, 6):
        fused = bank.probabilities[0, [0, view]].astype(np.float64).mean(axis=0)
        expected += 1 if predictive_entropy(fused) <= .7 else 1 + 4
    assert len(trajectories) == expected
    assert {t["termination"] for t in trajectories} <= {"policy_stop", "confidence_threshold", "budget_exhausted"}
    assert all(t["views"] == len(t["actions"]) + 1 <= 3 and len(set(t["actions"])) == len(t["actions"]) for t in trajectories)
    assert len({tuple(t["actions"]) + (t["termination"],) for t in trajectories}) == len(trajectories)
    assert any(t["actions"] == [] and t["termination"] == "policy_stop" for t in trajectories)
    ceilings = [scene_ceiling(bank, i, protocol, .02) for i in range(3)]
    episodes = []
    for index in range(3):
        for policy, name in ((_Always(Action.STOP), "stop"), (_Always(Action.LEFT), "left")):
            record = run_episode(OfflineEpisode(bank, index, protocol), policy)
            episodes.append(dict(record, method=name, policy_seed=0))
    rows, summary = policy_gaps(ceilings, episodes, .02)
    assert all(r["gap"] >= -1e-12 for r in rows)
    stop = [r for r in rows if r["method"] == "stop"]
    assert all(r["recoverable_failure"] == (not r["correct"]) for r in stop)   # some move always fixes FRONT here
    assert {s["method"] for s in summary} == {"stop", "left"}


def test_clairvoyant_ceiling_is_never_imported_by_training_or_selection_code():
    pattern = re.compile(r"clairvoyant")
    for folder in ("policy", "vision", "simulation", "integration"):
        for path in (ROOT / folder).rglob("*.py"):
            assert not pattern.search(path.read_text(encoding="utf-8")), path
    for name in ("run_shift_pipeline.py", "ablate_bc_teacher.py"):
        assert not pattern.search((ROOT / "scripts" / name).read_text(encoding="utf-8"))
    for name in ("robustness.py", "bc_report.py", "stop_diagnostics.py"):
        assert not pattern.search((ROOT / "evaluation" / name).read_text(encoding="utf-8"))


def test_config_turns_on_the_v3_protocol():
    cfg = _config()
    assert cfg["normal_only"] and cfg["oof_mode"] == "strict" and cfg["unified_oracle"] and cfg["shared_policy_normalization"]
    assert cfg["bc"]["training"]["belief_state"] and cfg["ppo"]["belief_state"]
    assert cfg["fixed_protocol"] == dict(stop_threshold=0.7000000000000001, fusion="mean", min_views=2) and cfg["max_views"] == 4
    assert not any("shifted_trainval" in str(s) for s in cfg["supplement_sources"])   # no shift-only training data
    assert cfg["manifest"].endswith("frozen_assets_methodology_v3.json") and cfg["development_source"]
