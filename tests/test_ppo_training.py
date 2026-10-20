"""Real PPO updates, terminal returns, frozen observations and durable recovery."""
import copy
import hashlib
import importlib.util
import json

import numpy as np
import pytest
import torch

from policy.actions import ACTION_NAMES
from policy.behavioral_cloning import BehavioralCloningModel
from policy.feature_bank import FeatureBank
from policy.offline import EpisodeProtocol, OfflineEpisode


def implementation():
    assert importlib.util.find_spec("policy.train_ppo") is not None, "PPO trainer is missing"
    return __import__("policy.train_ppo", fromlist=["train_ppo"])


def bank(split, count=4, *, confident=False):
    groups = []
    for index in range(count):
        label = index % 2
        name = ("mug", "bottle")[label]
        iid = f"{split}_{index}"
        groups.append(dict(group_id=f"{iid}_scene", instance_id=iid, class_index=label,
                           class_name=name, split=split, condition="iid_normal",
                           start_index=0, seed=42, source_root="fixture",
                           images=[f"{split}/{iid}/{view}.png" for view in
                                   ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")]))
    probabilities = np.zeros((count, 6, 6), np.float32)
    probabilities[:, :, :2] = (.5, .5)
    for index in range(count):
        probabilities[index, 1:, index % 2] = .8
        probabilities[index, 1:, 1 - index % 2] = .2
    if confident:
        probabilities[:, 0, :2] = (1., 0.)
    embeddings = np.zeros((count, 6, 512), np.float32)
    embeddings[:, :, 0] = np.arange(count)[:, None] - 1.5
    embeddings[:, :, 1] = np.arange(6)[None, :]
    return FeatureBank(groups, probabilities, embeddings,
                       np.tile(np.arange(18, dtype=np.float32).reshape(1, 6, 3), (count, 1, 1)),
                       np.full(count, 10, np.float32), manifest={"fingerprint": "toy"})


def bc_checkpoint(path):
    torch.manual_seed(101)
    model = BehavioralCloningModel(512, 6, 6, hidden_dim=128)
    with torch.no_grad():
        model.network[2].weight.zero_()
        model.network[2].bias.zero_()
    torch.save(dict(architecture="bc_mlp", variant="full", hidden_dim=128,
                    model_state=model.state_dict(), embedding_mean=torch.zeros(512),
                    embedding_std=torch.ones(512), action_names=list(ACTION_NAMES), identity={}), path)
    return path


CFG = dict(updates=2, episodes_per_update=24, ppo_epochs=2, minibatch_size=16,
           cpu_threads=1, eval_interval=1, target_kl=.5, lr=.001)


def arguments(tmp_path):
    return bank("train"), bank("val", 2), bc_checkpoint(tmp_path / "bc.pt"), dict(
        seed=23, protocol=EpisodeProtocol(0., max_views=3), config=CFG,
        identity={"source": "toy"})


def test_gae_uses_zero_terminal_bootstrap_and_never_crosses_episodes():
    module = implementation()
    advantages, returns = module.compute_gae(
        torch.tensor([-.2, 1., 0., .5]), torch.tensor([.3, .4, .1, .2]),
        torch.tensor([False, True, False, True]), gamma=1., gae_lambda=.95)
    # Episode A deltas -.1, .6 -> advantages .47, .6; B .1, .3 -> .385, .3.
    torch.testing.assert_close(advantages, torch.tensor([.47, .6, .385, .3]))
    torch.testing.assert_close(returns, torch.tensor([.77, 1., .485, .5]))


def test_surrogate_clips_both_signs_with_the_pessimistic_minimum():
    module = implementation()
    new = torch.log(torch.tensor([1.5, .5, 1.5, .5]))
    old = torch.zeros(4)
    advantages = torch.tensor([2., 2., -2., -2.])
    # Four terms are 2.4, 1, -3, -1.6, whose negative mean is .3.
    assert module.ppo_surrogate_loss(new, old, advantages, .2).item() == pytest.approx(.3)


def test_real_rollout_and_update_use_frozen_on_policy_log_probs_and_masks(tmp_path, monkeypatch):
    module = implementation()
    model = module.ActorCritic.from_bc(bc_checkpoint(tmp_path / "bc.pt"))
    cfg = module.validate_config(dict(CFG, episodes_per_update=256))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    monkeypatch.setattr(OfflineEpisode, "peek", lambda *args: pytest.fail("privileged future read"))
    torch.manual_seed(23)
    rollout = module.collect_rollouts(model, bank("train"), EpisodeProtocol(0., max_views=3),
                                      cfg, np.random.default_rng(23))
    old_probs = rollout["old_log_probs"].clone()
    legal = rollout["inputs"][-1].clone()
    assert len(rollout["records"]) == 256
    assert len(rollout["inputs"]) == 5
    assert rollout["inputs"][0].shape[1] == 512
    assert legal.dtype == torch.bool
    assert legal[torch.arange(len(legal)), rollout["actions"]].all()
    assert (rollout["actions"] == 5).any(), "stochastic PPO must sample legal STOP"
    with torch.no_grad():
        logits, values = model(*rollout["inputs"])
        expected = torch.distributions.Categorical(logits=logits).log_prob(rollout["actions"])
    torch.testing.assert_close(old_probs, expected)
    torch.testing.assert_close(rollout["old_values"], values)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    stats = module.optimize_rollout(model, optimizer, rollout, cfg)
    assert stats["optimizer_steps"] > 0
    assert any(not torch.equal(before[key], value) for key, value in model.state_dict().items()
               if key.startswith("actor."))
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    assert torch.equal(rollout["old_log_probs"], old_probs)
    assert torch.equal(rollout["inputs"][-1], legal)
    assert torch.equal(model.embedding_mean, before["embedding_mean"])
    assert torch.equal(model.embedding_std, before["embedding_std"])


def test_zero_action_episodes_count_without_fabricated_transitions(tmp_path):
    module = implementation()
    model = module.ActorCritic.from_bc(bc_checkpoint(tmp_path / "bc.pt"))
    cfg = module.validate_config(CFG)
    rollout = module.collect_rollouts(model, bank("train", confident=True), EpisodeProtocol(.7),
                                      cfg, np.random.default_rng(23))
    assert len(rollout["records"]) == 24
    assert rollout["actions"].numel() == 0
    assert rollout["zero_action_episodes"] == 24
    assert len(rollout["episode_returns"]) == 24
    assert set(rollout["episode_returns"]) == {0., 1.}


def test_target_kl_measures_the_whole_batch_after_the_joint_actor_critic_step(tmp_path):
    module = implementation()
    model = module.ActorCritic.from_bc(bc_checkpoint(tmp_path / "bc.pt"))
    cfg = module.validate_config(dict(CFG, target_kl=1e-12))
    torch.manual_seed(23)
    rollout = module.collect_rollouts(model, bank("train"), EpisodeProtocol(0., max_views=3),
                                      cfg, np.random.default_rng(23))
    stats = module.optimize_rollout(model, torch.optim.Adam(model.parameters(), lr=.01), rollout, cfg)
    with torch.no_grad():
        logits, _ = model(*rollout["inputs"])
        log_ratio = torch.distributions.Categorical(logits=logits).log_prob(
            rollout["actions"]) - rollout["old_log_probs"]
        expected = (log_ratio.exp() - 1 - log_ratio).mean().item()
    assert stats["optimizer_steps"] == 1
    assert stats["kl_stopped"] is True
    assert stats["post_update_kl"] == pytest.approx(expected)
    assert expected > cfg["target_kl"]


def test_labels_cannot_change_first_decision_observations_or_actions(tmp_path):
    module = implementation()
    model = module.ActorCritic.from_bc(bc_checkpoint(tmp_path / "bc.pt"))
    original = bank("train")
    changed = copy.deepcopy(original)
    for group in changed.groups:
        group["class_index"] = 1 - group["class_index"]
        group["class_name"] = ("mug", "bottle")[group["class_index"]]
    cfg = module.validate_config(CFG)
    outputs = []
    for source in (original, changed):
        torch.manual_seed(77)
        outputs.append(module.collect_rollouts(model, source, EpisodeProtocol(0., max_views=2),
                                              cfg, np.random.default_rng(77)))
    assert torch.equal(outputs[0]["actions"], outputs[1]["actions"])
    assert all(torch.equal(a, b) for a, b in zip(outputs[0]["inputs"], outputs[1]["inputs"]))
    assert outputs[0]["episode_returns"] != outputs[1]["episode_returns"]


def test_tiny_training_saves_initial_best_last_and_reuses_verified_completion(tmp_path):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    output = tmp_path / "run"
    result = module.train_ppo(train, val, bc, output, **args)
    assert result["state"] == "COMPLETE"
    assert result["updates_completed"] == 2
    assert result["best_update"] in (0, 1, 2)
    assert set(result["validation_metrics"]) >= {
        "accuracy", "macro_f1", "mean_views", "mean_cost_normalized",
        "wrong_policy_stop_count", "utility"}
    metrics = result["validation_metrics"]
    assert metrics["utility"] == pytest.approx(metrics["accuracy"] - .02 * metrics["mean_cost_normalized"])
    saved = {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
             for p in output.iterdir() if p.is_file()}
    assert module.train_ppo(train, val, bc, output, **args) == result
    assert saved == {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                     for p in output.iterdir() if p.is_file()}
    checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["update"] == 2
    assert "optimizer_state_dict" in checkpoint and "rng_state" in checkpoint
    assert all(value.device.type == "cpu" for value in checkpoint["model_state_dict"].values())
    policy = module.LearnedPPOPolicy(output / "best.pt")
    env = OfflineEpisode(val, 0, args["protocol"])
    env.reset()
    selected = policy.select(env.state())
    assert env.state().legal_action_mask[list(ACTION_NAMES).index(selected.value)]


def test_initial_checkpoint_wins_exact_validation_ties(tmp_path):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    val = bank("val", 2, confident=True)
    args["protocol"] = EpisodeProtocol(.7)
    result = module.train_ppo(train, val, bc, tmp_path / "run", **args)
    assert result["best_update"] == 0
    assert result["best_checkpoint_sha256"] == result["initial_checkpoint_sha256"]


def test_interrupted_run_restores_rng_optimizer_and_parameters_exactly(tmp_path, monkeypatch):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    save = module.atomic_torch_save

    def interrupt(payload, path):
        save(payload, path)
        if path.name == "last.pt" and payload["update"] == 1:
            raise KeyboardInterrupt("after completed update")

    monkeypatch.setattr(module, "atomic_torch_save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        module.train_ppo(train, val, bc, tmp_path / "resumed", **args)
    monkeypatch.setattr(module, "atomic_torch_save", save)
    resumed = module.train_ppo(train, val, bc, tmp_path / "resumed", **args)
    whole = module.train_ppo(train, val, bc, tmp_path / "whole", **args)
    a = torch.load(tmp_path / "resumed" / "last.pt", weights_only=True)
    b = torch.load(tmp_path / "whole" / "last.pt", weights_only=True)
    assert resumed["best_update"] == whole["best_update"]
    for key, value in a["model_state_dict"].items():
        assert torch.equal(value, b["model_state_dict"][key]), key
    assert a["rng_state"]["numpy_generator"] == b["rng_state"]["numpy_generator"]
    assert torch.equal(a["rng_state"]["torch"], b["rng_state"]["torch"])
    assert a["rollout_records"] == b["rollout_records"]
    assert json.loads((tmp_path / "resumed" / "status.json").read_text())["state"] == "COMPLETE"


@pytest.mark.parametrize("change", ["bank", "bc", "config", "identity", "artifact"])
def test_completion_rejects_changed_source_recipe_and_corrupt_artifact(tmp_path, change):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    output = tmp_path / "run"
    module.train_ppo(train, val, bc, output, **args)
    if change == "bank":
        train = copy.deepcopy(train)
        train.embeddings.setflags(write=True)
        train.embeddings[0, 0, 2] += .1
    elif change == "bc":
        bc.write_bytes(b"changed source")
    elif change == "config":
        args["config"] = dict(CFG, lr=.002)
    elif change == "identity":
        args["identity"] = {"source": "changed"}
    else:
        (output / "metrics.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="recipe|checksum"):
        module.train_ppo(train, val, bc, output, **args)


@pytest.mark.parametrize("config", [{"updates": True}, {"lr": "1"}, {"gamma": .99},
                                    {"gae_lambda": 2.}, {"clip_range": 0.},
                                    {"unknown": 1}, {"target_kl": float("nan")}])
def test_invalid_config_rejected_before_output(tmp_path, config):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    args["config"] = config
    with pytest.raises(ValueError):
        module.train_ppo(train, val, bc, tmp_path / "run", **args)
    assert not (tmp_path / "run").exists()


def test_training_and_validation_require_single_disjoint_splits(tmp_path):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    with pytest.raises(ValueError, match="train"):
        module.train_ppo(val, val, bc, tmp_path / "wrong", **args)
    val.groups[0]["instance_id"] = train.groups[0]["instance_id"]
    with pytest.raises(ValueError, match="overlap|disjoint|leak"):
        module.train_ppo(train, val, bc, tmp_path / "leak", **args)


def test_missing_partial_last_checkpoint_preserves_evidence(tmp_path, monkeypatch):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    save = module.atomic_torch_save

    def interrupt(payload, path):
        save(payload, path)
        if path.name == "last.pt" and payload["update"] == 1:
            raise KeyboardInterrupt()

    output = tmp_path / "run"
    monkeypatch.setattr(module, "atomic_torch_save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        module.train_ppo(train, val, bc, output, **args)
    monkeypatch.setattr(module, "atomic_torch_save", save)
    (output / "last.pt").unlink()
    evidence = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="last checkpoint"):
        module.train_ppo(train, val, bc, output, **args)
    assert evidence == {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}


@pytest.mark.parametrize("damage", ["trailing_bytes", "model_tensor", "initial", "best"])
def test_partial_checkpoint_corruption_rejected_before_resumed_updates(tmp_path, monkeypatch, damage):
    module = implementation()
    train, val, bc, args = arguments(tmp_path)
    save = module.atomic_torch_save
    output = tmp_path / "run"

    def interrupt(payload, path):
        save(payload, path)
        if path.name == "last.pt" and payload["update"] == 1:
            raise KeyboardInterrupt()

    monkeypatch.setattr(module, "atomic_torch_save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        module.train_ppo(train, val, bc, output, **args)
    monkeypatch.setattr(module, "atomic_torch_save", save)
    if damage == "trailing_bytes":
        with (output / "last.pt").open("ab") as stream:
            stream.write(b"corrupt trailing bytes")
    elif damage == "model_tensor":
        payload = torch.load(output / "last.pt", weights_only=True)
        payload["model_state_dict"]["actor.2.bias"][0] += 1.
        save(payload, output / "last.pt")
    else:
        (output / f"{damage}.pt").write_bytes(b"corrupt artifact")
    evidence = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="checksum"):
        module.train_ppo(train, val, bc, output, **args)
    assert evidence == {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
