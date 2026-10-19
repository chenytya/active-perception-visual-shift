"""Methodology v2: strict out-of-fold recognizer features, one cost-aware oracle for the BC
teacher and the benchmark, and PPO with BC or random initialization and learned STOP on or off."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from policy.actions import ACTIONS, ACTION_NAMES, Action
from policy.feature_bank import FeatureBank, load_feature_bank
from policy.offline import (EpisodeProtocol, OfflineEpisode, OraclePolicy, ShiftProtocol, generate_demonstrations,
                            run_episode)
from policy.shift_bank import save_feature_bank
from policy.strict_oof import (KIND, assemble_strict_bank, check_partition, fold_outputs, strict_folds,
                               train_fold_recognizers, verify_fold_record, verify_strict_bank)
from vision.dataset import CLASS_NAMES, VIEW_IDS

ROOT = Path(__file__).resolve().parents[1]
STOP = ACTIONS.index(Action.STOP)


# --- fixtures ------------------------------------------------------------------------------

def _group(index, split="train", per_class=3):
    """Instance ``index`` belongs to class index % 6 (shared with test_shift_bank's layout)."""
    name, instance = CLASS_NAMES[index % 6], f"instance_{index}"
    return dict(group_id=f"{instance}_start_000_iid_normal", instance_id=instance, class_name=name,
                class_index=index % 6, split=split, condition="iid_normal", start_index=0, seed=1,
                images=[f"{split}/{name}/{instance}/start_000/iid_normal/{v}.png" for v in VIEW_IDS],
                source_root="real_root", source_uid=instance, source_sha256=hashlib.sha256(instance.encode()).hexdigest(),
                geometry_sha256=hashlib.sha256((instance + "g").encode()).hexdigest(),
                scene_parameters=dict(camera_radius_m=2.0))


def _production_bank(per_class=3):
    """Train: per_class instances per class (two scenes each); then 6 validation and 6 test instances."""
    train = [_group(i) for i in range(6 * per_class)]
    train += [dict(g, group_id=g["group_id"].replace("start_000", "start_001"), start_index=1,
                   images=[image.replace("start_000", "start_001") for image in g["images"]]) for g in train]
    groups = train + [_group(6 * per_class + i, "val") for i in range(6)] + [_group(6 * per_class + 6 + i, "test") for i in range(6)]
    rng = np.random.default_rng(3)
    probabilities = rng.dirichlet(np.ones(6), size=(len(groups), 6)).astype(np.float32)
    embeddings = rng.normal(size=(len(groups), 6, 512)).astype(np.float32)
    positions = np.tile(np.array([(0, -2, 0), (-2, 0, 0), (2, 0, 0), (0, 0, 2), (0, 2, 0), (0, -1, 0)], np.float32), (len(groups), 1, 1))
    return FeatureBank(groups, probabilities, embeddings, positions, np.full(len(groups), 2.0, np.float32),
                       manifest={"fingerprint": "production"})


def _records(bank, tmp_path):
    """Fold records as train_fold_recognizers writes them, with placeholder recognizer files."""
    validation = sorted({g["instance_id"] for g in bank.groups if g["split"] == "val"})
    records = []
    for fold in strict_folds(bank.groups):
        directory = tmp_path / f"fold_{fold['outer_fold']}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "best.pt").write_bytes(f"fold {fold['outer_fold']}".encode())
        (directory / "calibration.json").write_text('{"temperature": 1.0}', encoding="utf-8")
        record = dict(kind=KIND, outer_fold=fold["outer_fold"], seed=fold["seed"],
                      heldout_instance_ids=fold["heldout_instance_ids"],
                      expected_training_instance_ids=fold["recognizer_training_instance_ids"],
                      recognizer_training_instance_ids=fold["recognizer_training_instance_ids"],
                      calibration_instance_ids=validation, recognizer_config={}, recognizer_dir=str(directory),
                      recognizer_checkpoint_sha256=hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest(),
                      calibration_sha256=hashlib.sha256((directory / "calibration.json").read_bytes()).hexdigest(),
                      temperature=1.0)
        record["checks"] = verify_fold_record(record)
        records.append(record)
    return records


def _tiny_source(root, per_class=3):
    """A 512x512 PNG source with per_class training instances per class, one validation and one test."""
    rows = []

    def add(split, label, instance, value):
        name = CLASS_NAMES[label]
        relative = f"{split}/{name}/{instance}/FRONT.png"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        rgb[:, :, label % 3] = value
        Image.fromarray(rgb).save(path)
        rows.append(dict(split=split, class_name=name, class_index=label, instance_id=instance, source_uid=instance,
                         source_sha256=hashlib.sha256(instance.encode()).hexdigest(),
                         geometry_sha256=hashlib.sha256((instance + "geometry").encode()).hexdigest(),
                         condition="iid_normal", view_id="FRONT", image=relative, rgb_shape=[512, 512, 3],
                         image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))

    for label in range(6):
        for k in range(per_class):
            add("train", label, f"train_{label}_{k}", 80 + 50 * k + label)
        add("val", label, f"val_{label}", 200 + label)
        add("test", label, f"test_{label}", 230 + label)
    (root / "dataset_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


TINY_RECOGNIZER = dict(pretrained=False, head_epochs=1, finetune_epochs=1, batch_size=4, amp=False, cpu_threads=1)


# --- 1. strict out-of-fold recognizer features ------------------------------------------------

@pytest.mark.parametrize("per_class", [3, 12])
def test_strict_folds_partition_training_instances_and_never_train_their_heldout(per_class):
    groups = [_group(i) for i in range(6 * per_class)] + [_group(6 * per_class, "val")]
    folds = strict_folds(groups, seed=20261008)
    train = {g["instance_id"] for g in groups if g["split"] == "train"}
    held = [set(f["heldout_instance_ids"]) for f in folds]
    assert len(folds) == 3 and set().union(*held) == train and sum(map(len, held)) == len(train)
    for fold in folds:
        assert not set(fold["heldout_instance_ids"]) & set(fold["recognizer_training_instance_ids"])
        assert set(fold["recognizer_training_instance_ids"]) == train - set(fold["heldout_instance_ids"])
        assert fold["seed"] == 20261008
        classes = [CLASS_NAMES[int(i.split("_")[1]) % 6] for i in fold["heldout_instance_ids"]]
        assert all(classes.count(c) == per_class // 3 for c in CLASS_NAMES)     # class-stratified
    assert strict_folds(groups, seed=20261008) == folds                       # deterministic


def test_partition_and_fold_record_checks_reject_leakage(tmp_path):
    bank = _production_bank()
    records = _records(bank, tmp_path)
    folds = [dict(outer_fold=r["outer_fold"], heldout_instance_ids=r["heldout_instance_ids"],
                  recognizer_training_instance_ids=r["recognizer_training_instance_ids"]) for r in records]
    train = sorted({g["instance_id"] for g in bank.groups if g["split"] == "train"})
    check_partition(folds, train)
    overlap = copy.deepcopy(folds)
    overlap[1]["heldout_instance_ids"] = overlap[1]["heldout_instance_ids"] + overlap[0]["heldout_instance_ids"][:1]
    with pytest.raises(ValueError):
        check_partition(overlap, train)
    gap = copy.deepcopy(folds)
    gap[2]["heldout_instance_ids"] = gap[2]["heldout_instance_ids"][1:]
    with pytest.raises(ValueError):
        check_partition(gap, train)
    leaked = copy.deepcopy(records[0])
    leaked["recognizer_training_instance_ids"] = leaked["recognizer_training_instance_ids"] + leaked["heldout_instance_ids"][:1]
    with pytest.raises(ValueError, match="heldout_not_in_training"):
        verify_fold_record(leaked)
    calibrated = copy.deepcopy(records[0])
    calibrated["calibration_instance_ids"] = calibrated["calibration_instance_ids"] + calibrated["heldout_instance_ids"][:1]
    with pytest.raises(ValueError, match="heldout_not_in_calibration"):
        verify_fold_record(calibrated)


def test_fold_recognizers_never_load_heldout_images_and_record_ids_and_hashes(tmp_path, monkeypatch):
    from vision.dataset import PreparedImageDataset, prepare_dataset
    from vision.train import file_sha

    _tiny_source(tmp_path / "source")
    prepare_dataset(tmp_path / "source", tmp_path / "prepared", image_size=32)
    loaded = []
    original = PreparedImageDataset.__getitem__

    def recording(self, index):
        loaded.append((self.split, self.rows[int(index)]["instance_id"]))
        return original(self, index)

    monkeypatch.setattr(PreparedImageDataset, "__getitem__", recording)
    groups = [dict(instance_id=f"train_{c}_{k}", class_index=c, split="train") for c in range(6) for k in range(3)]
    groups += [dict(instance_id=f"val_{c}", class_index=c, split="val") for c in range(6)]
    folds = strict_folds(groups)
    records = []
    for fold in folds:
        loaded.clear()
        records += train_fold_recognizers(tmp_path / "oof", tmp_path / "prepared", [fold], TINY_RECOGNIZER, device="cpu")
        held = set(fold["heldout_instance_ids"])
        seen = {instance for _, instance in loaded}
        assert seen and not seen & held, "a held-out image reached training, validation or calibration"
        assert {instance for split, instance in loaded if split == "val"} == {f"val_{c}" for c in range(6)}
    for fold, record in zip(folds, records):
        directory = tmp_path / "oof" / f"fold_{fold['outer_fold']}"
        assert record["heldout_instance_ids"] == fold["heldout_instance_ids"]
        assert set(record["recognizer_training_instance_ids"]) == set(fold["recognizer_training_instance_ids"])
        assert record["calibration_instance_ids"] == [f"val_{c}" for c in range(6)]
        assert record["recognizer_checkpoint_sha256"] == file_sha(directory / "best.pt")
        assert record["calibration_sha256"] == file_sha(directory / "calibration.json")
        assert record["seed"] == fold["seed"] and record["recognizer_config"] == TINY_RECOGNIZER
        assert all(value is not False for value in record["checks"].values())
        assert json.loads((tmp_path / "oof" / f"fold_{fold['outer_fold']}_record.json").read_text()) == record
        recipe = json.loads((directory / "run_recipe.json").read_text())
        assert recipe["holdout_instance_ids"] == sorted(fold["heldout_instance_ids"])


def test_recognizer_training_rejects_heldout_validation_or_unknown_instances(tmp_path):
    from vision.dataset import prepare_dataset
    from vision.train import run_training

    _tiny_source(tmp_path / "source")
    prepare_dataset(tmp_path / "source", tmp_path / "prepared", image_size=32)
    with pytest.raises(ValueError, match="validation or calibration|training instances"):
        run_training(tmp_path / "prepared", tmp_path / "a", TINY_RECOGNIZER, device="cpu", holdout_instance_ids=["val_0"])
    with pytest.raises(ValueError, match="training instances"):
        run_training(tmp_path / "prepared", tmp_path / "b", TINY_RECOGNIZER, device="cpu", holdout_instance_ids=["nobody"])


def test_every_training_group_gets_exactly_one_strict_prediction_from_its_own_fold(tmp_path):
    bank = _production_bank()
    records = _records(bank, tmp_path)
    outputs = []
    for record in records:
        indices = [i for i, g in enumerate(bank.groups) if g["split"] == "train" and g["instance_id"] in record["heldout_instance_ids"]]
        probabilities = np.zeros((len(indices), 6, 6), np.float32)
        probabilities[:, :, record["outer_fold"]] = 1
        outputs.append((indices, probabilities, np.full((len(indices), 6, 512), record["outer_fold"] + 10, np.float32)))
    groups, arrays = assemble_strict_bank(bank, outputs, records)
    train = [i for i, g in enumerate(groups) if g["split"] == "train"]
    others = [i for i, g in enumerate(groups) if g["split"] != "train"]
    assert np.array_equal(arrays["probabilities"][others], bank.probabilities[others])
    assert np.array_equal(arrays["embeddings"][others], bank.embeddings[others])
    for index in train:
        fold = groups[index]["oof"]["outer_fold"]
        assert groups[index]["instance_id"] in records[fold]["heldout_instance_ids"]
        assert (arrays["embeddings"][index] == fold + 10).all() and (arrays["probabilities"][index][:, fold] == 1).all()
    saved = save_feature_bank(groups, arrays, dict(recipe=dict(kind="strict"), source_paths={}), tmp_path / "strict")
    assignment = verify_strict_bank(load_feature_bank(tmp_path / "strict"), records)
    assert set(assignment) == {g["instance_id"] for g in groups if g["split"] == "train"} and len(saved) == len(groups)
    duplicated = list(outputs)
    duplicated[1] = (duplicated[1][0] + duplicated[0][0][:1], *(np.concatenate([a, a[:1]]) for a in duplicated[1][1:]))
    with pytest.raises(ValueError):
        assemble_strict_bank(bank, duplicated, records)
    missing = list(outputs)
    missing[2] = (missing[2][0][1:], missing[2][1][1:], missing[2][2][1:])
    with pytest.raises(ValueError, match="exactly one"):
        assemble_strict_bank(bank, missing, records)


def test_fold_outputs_run_each_fold_recognizer_on_its_heldout_groups_only(tmp_path, monkeypatch):
    bank = _production_bank()
    records = _records(bank, tmp_path)
    number = {g["group_id"]: i for i, g in enumerate(bank.groups)}

    class Images:
        def __init__(self, value):
            self.images = np.full((6, 3, 2, 2), value, np.uint8)

    monkeypatch.setattr("policy.strict_oof._group_rows", lambda dirs: {
        g["group_id"]: (Images(number[g["group_id"]]), list(range(6)), None) for g in bank.groups if g["split"] == "train"})

    class Recognizer:
        def __init__(self, path, device, calibration_path):
            self.fold = int(Path(path).parent.name.split("_")[1])

    def outputs(recognizer, images, batch_size):
        probabilities = np.full((len(images), 6), 1 / 6, np.float32)
        embeddings = np.zeros((len(images), 512), np.float32)
        embeddings[:, 0], embeddings[:, 1] = images[:, 0, 0, 0], recognizer.fold
        return probabilities, embeddings

    monkeypatch.setattr("vision.inference.ResNet18Recognizer", Recognizer)
    monkeypatch.setattr("policy.shift_bank.recognizer_outputs", outputs)
    results = fold_outputs(bank, records, [])
    for record, (indices, probabilities, embeddings) in zip(records, results):
        held = set(record["heldout_instance_ids"])
        assert indices == [i for i, g in enumerate(bank.groups) if g["split"] == "train" and g["instance_id"] in held]
        assert (embeddings[:, :, 1] == record["outer_fold"]).all()
        assert (embeddings[:, :, 0] == np.asarray(indices)[:, None]).all()
    (Path(records[0]["recognizer_dir"]) / "best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        fold_outputs(bank, records, [])


# --- 2. one cost-aware oracle for the teacher and the benchmark --------------------------------

def _oracle_decisions(bank, protocol):
    """Benchmark OraclePolicy at every reachable decision state, in generate_demonstrations order."""
    decisions = []
    for group_index in range(len(bank.groups)):
        seen = set()

        def visit(prefix):
            env = OfflineEpisode(bank, group_index, protocol)
            env.reset()
            for action in prefix:
                env.step(action)
            key = (frozenset(env.visited), env.visited[-1])
            if key in seen:
                return
            seen.add(key)
            if len(env.visited) >= protocol.max_views or protocol.may_stop(len(env.visited), env.output.uncertainty):
                return
            state = env.state()
            oracle = OraclePolicy(env)
            decisions.append((oracle.action_scores(), ACTIONS.index(oracle.select(state))))
            for action in ACTIONS[:-1]:
                if state.legal_action_mask[ACTIONS.index(action)]:
                    visit((*prefix, action))

        visit(())
    return decisions


def _varied_bank():
    bank = _production_bank()
    probabilities = np.full_like(bank.probabilities, .02)
    for index, group in enumerate(bank.groups):
        probabilities[index, :, group["class_index"]] = .9
        probabilities[index, 0] = 1 / 6                           # an uncertain FRONT view forces decisions
        probabilities[index, index % 5 + 1] = np.roll(probabilities[index, index % 5 + 1], 1)
    probabilities /= probabilities.sum(-1, keepdims=True)
    return FeatureBank(bank.groups, probabilities.astype(np.float32), bank.embeddings, bank.positions, bank.radii,
                       manifest={"fingerprint": "varied"})


def test_teacher_and_benchmark_oracle_score_and_choose_identically_under_the_unified_protocol():
    from policy.shift_pipeline import _teacher_cost_weight

    bank = _varied_bank().for_split("val")
    cfg = dict(unified_oracle=True, oracle_cost_weight=.05, teacher_cost_weight=.05)
    evaluation = ShiftProtocol(.7, cfg["oracle_cost_weight"], 4, "mean", 2)
    teacher = ShiftProtocol(.7, _teacher_cost_weight(cfg), 4, "mean", 2)
    assert teacher == evaluation
    demonstrations = generate_demonstrations(bank, teacher)
    decisions = _oracle_decisions(bank, evaluation)
    assert len(decisions) == len(demonstrations["actions"]) > 0
    assert np.array_equal(np.stack([scores for scores, _ in decisions]), demonstrations["action_scores"])
    assert [action for _, action in decisions] == demonstrations["actions"].tolist()
    # The benchmark oracle replayed with diagnostics never disagrees with itself.
    for index in range(len(bank.groups)):
        env = OfflineEpisode(bank, index, evaluation)
        record = run_episode(env, OraclePolicy(env), oracle_diagnostics=True)
        decided = [step for step in record["trace"] if step["action"] is not None]
        assert all(step["oracle_regret"] == 0 and step["oracle_agreement"] for step in decided)
    # The historical cost-free teacher really differs, so the comparison above is not vacuous.
    legacy = generate_demonstrations(bank, ShiftProtocol(.7, 0., 4, "mean", 2))
    assert not np.array_equal(legacy["action_scores"], demonstrations["action_scores"])


def test_unified_oracle_protocol_stage_and_config_guard(tmp_path, monkeypatch):
    from test_shift_pipeline import CFG, _write_bank
    from policy.shift_pipeline import _teacher_cost_weight, stage_protocol

    _write_bank(tmp_path)
    monkeypatch.setattr("policy.shift_pipeline._code_hashes", lambda: {})
    cfg = dict(CFG, unified_oracle=True)
    cfg.pop("teacher_cost_weight")
    selection = stage_protocol(tmp_path, cfg)
    assert selection["teacher_protocol"] == selection["protocol"] and selection["teacher_matches_oracle"] is True
    assert selection["protocol"]["cost_weight"] == .05
    with pytest.raises(ValueError, match="unified_oracle"):
        _teacher_cost_weight(dict(unified_oracle=True, oracle_cost_weight=.05, teacher_cost_weight=0.))
    assert _teacher_cost_weight(dict(oracle_cost_weight=.05, teacher_cost_weight=0.)) == 0.   # historical configs unchanged


# --- 3 and 4. PPO initialization and learned STOP ----------------------------------------------

def _ppo():
    import policy.train_ppo as module
    return module


def _ppo_inputs(tmp_path):
    from test_ppo import bc_checkpoint
    from test_ppo_training import bank
    path, _ = bc_checkpoint(tmp_path)
    return bank("train", 6), bank("val", 4), path


TINY_PPO = dict(updates=1, episodes_per_update=16, ppo_epochs=1, minibatch_size=8, cpu_threads=1, eval_interval=1,
                target_kl=.5, lr=.001)


def _train(tmp_path, name, *, init, allow_stop, seed=23, bc="default"):
    train, val, path = _ppo_inputs(tmp_path)
    checkpoint = (path if init == "bc" else None) if bc == "default" else bc
    return _ppo().train_ppo(train, val, checkpoint, tmp_path / name, seed=seed, protocol=EpisodeProtocol(0., max_views=3),
                            config=dict(TINY_PPO, init=init, allow_stop=allow_stop), identity={"source": "toy"})


def test_ppo_bc_update_zero_reproduces_the_bc_actor(tmp_path):
    from policy.train_bc import LearnedBCPolicy

    result = _train(tmp_path, "bc", init="bc", allow_stop=True)
    _, val, path = _ppo_inputs(tmp_path)
    initial, reference = _ppo().LearnedPPOPolicy(tmp_path / "bc" / "initial.pt"), LearnedBCPolicy(path)
    assert initial.init == "bc" and initial.allow_stop is True
    assert result["source_identity"]["initialization"]["bc_checkpoint_dependency"] is True
    for index in range(len(val.groups)):
        env = OfflineEpisode(val, index, EpisodeProtocol(0., max_views=3))
        env.reset()
        state = env.state()
        legal = state.legal_action_mask
        assert np.array_equal(initial.logits(state)[legal], reference.logits(state)[legal])
        assert initial.select(state) == reference.select(state)


def test_ppo_scratch_is_random_deterministic_and_independent_of_bc(tmp_path, monkeypatch):
    module = _ppo()
    from policy.ppo import ActorCritic

    monkeypatch.setattr(ActorCritic, "from_bc", classmethod(lambda cls, *a, **k: pytest.fail("PPO-Scratch loaded BC weights")))
    first = _train(tmp_path, "scratch_a", init="random", allow_stop=True)
    again = _train(tmp_path, "scratch_b", init="random", allow_stop=True)
    other = _train(tmp_path, "scratch_c", init="random", allow_stop=True, seed=37)
    initialization = first["source_identity"]["initialization"]
    assert initialization == dict(init="random", bc_checkpoint_dependency=False, bc_checkpoint_sha256=None,
                                  embedding_normalization="training_bank_all_views", embedding_std_floor=1e-4)
    assert first["source_identity"]["bc_checkpoint_sha256"] is None
    states = [torch.load(tmp_path / name / "initial.pt", weights_only=True) for name in ("scratch_a", "scratch_b", "scratch_c")]
    assert all(s["architecture"] == "random_initialized_actor_critic" and s["init"] == "random" for s in states)
    a, b, c = (s["model_state_dict"] for s in states)
    assert all(torch.equal(a[key], b[key]) for key in a)                       # same seed, same weights
    assert not torch.equal(a["actor.0.weight"], c["actor.0.weight"])          # another seed differs
    bc_weights = torch.load(tmp_path / "bc.pt", weights_only=True)["model_state"]["network.0.weight"]
    assert not torch.equal(a["actor.0.weight"], bc_weights)
    train, _, _ = _ppo_inputs(tmp_path)
    mean, std = module.embedding_normalization(train)
    assert torch.equal(a["embedding_mean"], mean) and torch.equal(a["embedding_std"], std)
    with pytest.raises(ValueError, match="must not receive a BC checkpoint"):
        _train(tmp_path, "scratch_d", init="random", allow_stop=True, bc=tmp_path / "bc.pt")


def test_ppo_bc_requires_a_checkpoint_and_config_validates_the_new_options():
    module = _ppo()
    with pytest.raises(ValueError, match="init must be"):
        module.validate_config(dict(init="pretrained"))
    with pytest.raises(ValueError, match="allow_stop"):
        module.validate_config(dict(allow_stop="no"))
    defaults = module.validate_config({})
    assert defaults["init"] == "bc" and defaults["allow_stop"] is True        # older configs keep their behavior
    with pytest.raises(ValueError, match="requires a Full BC checkpoint"):
        module._initialization(defaults, None)


def test_stop_is_masked_whenever_learned_stop_is_disabled():
    from policy.ppo import ActorCritic, state_tensors
    from test_ppo import observed_state

    torch.manual_seed(5)
    allowed = ActorCritic(allow_stop=True)
    blocked = ActorCritic(allow_stop=False)
    blocked.load_state_dict(allowed.state_dict())
    with torch.no_grad():
        for model in (allowed, blocked):
            model.actor[2].bias[STOP] = 1e6                       # STOP would dominate if it were legal
    inputs = state_tensors([observed_state(), observed_state(1)])
    logits_allowed, values_allowed = allowed(*inputs)
    logits_blocked, values_blocked = blocked(*inputs)
    assert torch.isneginf(logits_blocked[:, STOP]).all()
    assert torch.equal(values_allowed, values_blocked)                                 # same state features
    movement = inputs[-1].clone()
    movement[:, STOP] = False
    assert torch.equal(logits_allowed[movement], logits_blocked[movement])
    assert allowed.select(observed_state()) == Action.STOP
    assert blocked.select(observed_state()) != Action.STOP
    only_stop = list(inputs)
    only_stop[-1] = torch.zeros_like(inputs[-1])
    only_stop[-1][:, STOP] = True
    with pytest.raises(ValueError, match="No legal camera movement"):
        blocked(*only_stop)


@pytest.mark.parametrize("init", ["bc", "random"])
def test_no_stop_training_never_selects_stop_and_checkpoints_keep_the_flag(tmp_path, init):
    module = _ppo()
    _train(tmp_path, "run", init=init, allow_stop=False)
    rollouts = [json.loads(line) for line in (tmp_path / "run" / "train_rollouts.jsonl").read_text().splitlines()]
    validation = [json.loads(line) for line in (tmp_path / "run" / "validation_episodes.jsonl").read_text().splitlines()]
    assert rollouts and validation
    for record in rollouts + validation:
        assert record["termination_reason"] != "policy_stop"
        assert all(step["action"] != "STOP" for step in record["trace"])
    for name in ("initial.pt", "best.pt", "last.pt"):
        assert torch.load(tmp_path / "run" / name, weights_only=True)["allow_stop"] is False
    policy = module.LearnedPPOPolicy(tmp_path / "run" / "best.pt")
    assert policy.allow_stop is False and policy.init == init
    _, val, _ = _ppo_inputs(tmp_path)
    for index in range(len(val.groups)):
        env = OfflineEpisode(val, index, EpisodeProtocol(0., max_views=3))
        record = run_episode(env, policy)
        assert record["termination_reason"] == "budget_exhausted"


@pytest.mark.parametrize("init,allow_stop", [("bc", True), ("bc", False), ("random", True), ("random", False)])
def test_ppo_reward_is_unchanged_in_every_variant(tmp_path, init, allow_stop):
    module = _ppo()
    from policy.ppo import ActorCritic

    train, _, path = _ppo_inputs(tmp_path)
    cfg = module.validate_config(dict(TINY_PPO, init=init, allow_stop=allow_stop))
    torch.manual_seed(1)
    model = (ActorCritic.from_bc(path, allow_stop=allow_stop) if init == "bc"
             else ActorCritic.from_random(*(), **dict(zip(("embedding_mean", "embedding_std"), module.embedding_normalization(train))),
                                          allow_stop=allow_stop))
    rollout = module.collect_rollouts(model, train, EpisodeProtocol(.5, max_views=3), cfg, np.random.default_rng(0))
    for record, episode_return in zip(rollout["records"], rollout["episode_returns"]):
        correct = float(record["prediction"] == record["class_index"])
        assert episode_return == pytest.approx(correct - cfg["cost_weight"] * record["total_cost_normalized"])
    if not allow_stop:
        assert STOP not in rollout["actions"].tolist()


def test_state_representation_is_unchanged():
    from policy.ppo import _WIDTHS, ActorCritic
    from policy.train_bc import FEATURES, _model

    assert _WIDTHS == (512, 1, 6, 6, 6) and FEATURES == ("embedding", "uncertainty", "current_view", "history_mask",
                                                          "legal_action_mask")
    for model in (ActorCritic(allow_stop=True), ActorCritic(allow_stop=False),
                  ActorCritic.from_random(embedding_mean=torch.zeros(512), embedding_std=torch.ones(512))):
        assert model.actor[0].in_features == 525 and model.actor[2].out_features == len(ACTIONS) == 6
        assert set(model.state_dict()) == {"embedding_mean", "embedding_std", "actor.0.weight", "actor.0.bias",
                                           "actor.2.weight", "actor.2.bias", "value_head.weight", "value_head.bias"}
    assert _model("full", 128).network[0].in_features == 525


# --- 5. the 2x2 PPO matrix in the pipeline ---------------------------------------------------

def test_ppo_variants_share_every_setting_except_init_and_stop():
    from policy.shift_pipeline import _ppo_variants

    shared = dict(updates=3, lr=.001)
    variants = _ppo_variants(dict(ppo=shared, ppo_variants={
        "ppo_bc": dict(init="bc", allow_stop=True), "ppo_scratch_nostop": dict(init="random", allow_stop=False)}))
    strip = [{k: v for k, v in cfg.items() if k not in ("init", "allow_stop")} for cfg in variants.values()]
    assert strip[0] == strip[1] and variants["ppo_scratch_nostop"]["init"] == "random"
    assert _ppo_variants(dict(ppo=shared)) is None
    for bad in ({"ppo_x": dict(init="bc", allow_stop=True, lr=.1)}, {"x": dict(init="bc", allow_stop=True)},
                {"ppo_x": dict(init="bc")}):
        with pytest.raises(ValueError):
            _ppo_variants(dict(ppo=shared, ppo_variants=bad))
    with pytest.raises(ValueError, match="belong to the variants"):
        _ppo_variants(dict(ppo=dict(shared, init="bc"), ppo_variants={"ppo_a": dict(init="bc", allow_stop=True)}))


def test_pipeline_trains_the_ppo_matrix_on_the_strict_bank_and_benchmarks_every_variant(tmp_path, monkeypatch):
    from test_shift_pipeline import _write_bank
    from policy import shift_pipeline as pipeline

    production = _write_bank(tmp_path)
    monkeypatch.setattr("policy.shift_pipeline._code_hashes", lambda: {})
    # A stand-in strict bank: same groups, shifted training embeddings (built for real by stage_strict_bank).
    embeddings = production.embeddings.copy()
    embeddings[[g["split"] == "train" for g in production.groups]] += 1
    strict = save_feature_bank(production.groups, dict(probabilities=production.probabilities, embeddings=embeddings,
                               positions=production.positions, radii=production.radii),
                               dict(recipe=dict(kind="strict stand-in"), source_paths={}), tmp_path / "strict_bank")
    for name, content in (("best.pt", b"r"), ("calibration.json", b"{}"), ("training_summary.json", b"{}")):
        (tmp_path / "recognizer").mkdir(exist_ok=True)
        (tmp_path / "recognizer" / name).write_bytes(content)
    cfg = dict(seeds=[11], oracle_cost_weight=.05, utility_cost_weight=.02, max_views=4, unified_oracle=True,
               fixed_protocol=dict(stop_threshold=.7, fusion="mean", min_views=2), oof_mode="strict",
               bc=dict(variants=["full"], training=dict(epochs=2, patience=1, cpu_threads=1)),
               ppo=dict(TINY_PPO, episodes_per_update=8),
               ppo_variants={"ppo_bc": dict(init="bc", allow_stop=True), "ppo_bc_nostop": dict(init="bc", allow_stop=False),
                             "ppo_scratch": dict(init="random", allow_stop=True),
                             "ppo_scratch_nostop": dict(init="random", allow_stop=False)})
    assert pipeline.stage_oof_recognizers(tmp_path, dict(cfg, oof_mode="shared"))["state"] == "SKIPPED"
    pipeline.stage_protocol(tmp_path, cfg)
    bc = pipeline.stage_bc(tmp_path, cfg)
    bc_recipe = json.loads((tmp_path / "bc" / "stage_recipe.json").read_text())
    assert bc_recipe["bank_fingerprint"] == strict.fingerprint != production.fingerprint
    assert bc["teacher"]["cost_weight"] == .05
    with pytest.raises(ValueError, match="Unknown PPO variants"):
        pipeline.stage_ppo(tmp_path, cfg, only=["ppo_missing"])
    selections = pipeline.stage_ppo(tmp_path, cfg, only=["ppo_scratch", "ppo_scratch_nostop"])
    assert set(selections) == {"ppo_scratch", "ppo_scratch_nostop"}
    with pytest.raises(RuntimeError, match="has not completed"):
        pipeline._ppo_models(tmp_path, cfg)
    selections |= pipeline.stage_ppo(tmp_path, cfg, only=["ppo_bc", "ppo_bc_nostop"])
    for name, selection in selections.items():
        recipe = json.loads((tmp_path / "ppo" / name / "stage_recipe.json").read_text())
        assert recipe["policy_bank"] == "strict_bank" and recipe["bank_fingerprint"] == strict.fingerprint
        assert (recipe["bc_checkpoints"] is None) == (selection["init"] == "random")
        assert selection["allow_stop"] is (not name.endswith("_nostop"))
        assert selection["init"] == ("random" if "scratch" in name else "bc")
    # The toy test split has no paired low-light/occlusion renders to compare.
    metrics = pipeline._metrics
    monkeypatch.setattr("policy.shift_pipeline._metrics", lambda records, threshold: metrics(records, threshold, paired_splits=()))
    summary = pipeline.stage_benchmark(tmp_path, cfg)
    methods = {m for m, _ in summary["methods"]}
    assert {"ppo_bc", "ppo_bc_nostop", "ppo_scratch", "ppo_scratch_nostop", "bc_full", "oracle"} <= methods
    assert "ppo" not in methods
    frozen = json.loads((tmp_path / "benchmark" / "selection_frozen.json").read_text())
    assert frozen["methodology"]["oof_mode"] == "strict" and frozen["methodology"]["unified_oracle"] is True
    assert frozen["methodology"]["policy_bank_fingerprint"] == strict.fingerprint
    assert frozen["methodology"]["ppo_variants"]["ppo_scratch_nostop"] == dict(init="random", allow_stop=False)
    assert frozen["teacher"] == frozen["protocol"]
    episodes = [json.loads(line) for line in (tmp_path / "benchmark" / "episodes.jsonl").read_text().splitlines()]
    nostop = [e for e in episodes if e["method"].endswith("_nostop")]
    assert nostop and all(e["termination_reason"] != "policy_stop" for e in nostop)


def test_report_compares_every_ppo_variant_with_bc_and_keeps_the_single_ppo_rows():
    from evaluation.diversity_report import _all_ppo_vs_bc
    rows = [dict(split="test", condition="iid_normal", method=m, policy_seed=s, utility=u, accuracy=u)
            for m, s, u in (("bc_full", 11, .8), ("ppo_scratch", 11, .9), ("ppo_bc_nostop", 11, .7))]
    compared = {r["method"]: r["utility_difference_mean"] for r in _all_ppo_vs_bc(rows, "test")}
    assert compared == {"ppo_scratch": pytest.approx(.1), "ppo_bc_nostop": pytest.approx(-.1)}
    single = _all_ppo_vs_bc([dict(rows[0]), dict(rows[1], method="ppo")], "test")
    assert len(single) == 1 and "method" not in single[0]          # diversity-v3 rows are unchanged


def test_bc_teacher_ablation_trains_every_cell_and_never_reads_the_final_test(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import ablate_bc_teacher
    from test_shift_pipeline import _write_bank

    bank = _write_bank(tmp_path)
    metrics = __import__("evaluation.robustness", fromlist=["_metrics"])._metrics
    monkeypatch.setattr("evaluation.robustness._metrics", lambda records, threshold: metrics(records, threshold, paired_splits=()))
    protocol = ShiftProtocol(.7, .05, 4, "mean", 2)
    summary = ablate_bc_teacher.run_ablation(dict(shared=bank, strict=bank), bank, protocol, [0., .05], [11],
                                             dict(epochs=2, patience=1, cpu_threads=1), tmp_path / "ablation")
    names = {cell["method"] for cell in summary["cells"]}
    assert names == {"bc_shared_cost0", "bc_shared_cost0.05", "bc_strict_cost0", "bc_strict_cost0.05"}
    assert {c["teacher"]["cost_weight"] for c in summary["cells"]} == {0., .05}
    assert all(c["teacher"]["stop_threshold"] == .7 and c["teacher"]["min_views"] == 2 for c in summary["cells"])
    assert summary["final_test_read"] is False
    assert {r["split"] for r in summary["per_seed_metrics"]} == {"val", "test"}


def test_command_line_accepts_stage_lists_and_scopes_ppo_variants(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_shift_pipeline
    config = tmp_path / "c.yaml"
    config.write_text("device: cpu\n", encoding="utf-8")
    for argv, message in ((["--stage", "bc", "--ppo-variant", "ppo_bc"], "only accepted with the ppo stage"),
                          (["--stage", "bank,nonsense"], "Unknown stage"),
                          (["--stage", "benchmark,final", "--allow-final-test"], "only accepted together|runs alone")):
        monkeypatch.setattr(sys, "argv", ["run_shift_pipeline.py", "--config", str(config), "--output-root", str(tmp_path / "o")] + argv)
        with pytest.raises(SystemExit, match=message):
            run_shift_pipeline.main()


def test_methodology_config_turns_on_exactly_the_three_changes():
    import yaml
    from policy.shift_pipeline import _ppo_variants
    v2 = yaml.safe_load((ROOT / "configs" / "methodology_v2.yaml").read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / "configs" / "diversity_v3.yaml").read_text(encoding="utf-8"))
    added = {"oof_mode", "strict_oof", "unified_oracle", "ppo_variants"}
    assert set(v2) - set(v3) == added
    changed = {key for key in set(v2) & set(v3) if v2[key] != v3[key]}
    assert changed == {"teacher_cost_weight", "limitations"}
    assert v2["teacher_cost_weight"] == v2["oracle_cost_weight"] == .05 and v2["oof_mode"] == "strict"
    variants = _ppo_variants(v2)
    assert {(v["init"], v["allow_stop"]) for v in variants.values()} == {("bc", True), ("bc", False), ("random", True), ("random", False)}
