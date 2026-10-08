"""Real BC fitting, input isolation, and resumable checkpoint contracts."""
import importlib.util
import json

import numpy as np
import pytest
import torch

from policy.actions import Action
from policy.inference import PolicyState


def implementation():
    assert importlib.util.find_spec("policy.train_bc") is not None, "BC trainer is missing"
    return __import__("policy.train_bc", fromlist=["train_bc"])


def decisions(count=64, offset=0.0):
    actions = np.arange(count, dtype=np.int64) % 2
    embedding = np.zeros((count, 512), np.float32)
    embedding[:, 0] = np.where(actions == 0, -2, 2) + offset
    current = np.zeros((count, 6), np.float32)
    current[:, 0] = 1
    legal = np.zeros((count, 6), bool)
    legal[:, [0, 1, 5]] = True
    scores = np.full((count, 6), -np.inf, np.float32)
    scores[legal] = 0
    scores[np.arange(count), actions] = 1
    return dict(embedding=embedding, uncertainty=np.ones((count, 1), np.float32),
                current_view=current, history_mask=current.copy(), legal_action_mask=legal,
                actions=actions, action_scores=scores)


CFG = dict(epochs=12, patience=12, batch_size=32, lr=0.02, cpu_threads=1)


@pytest.mark.parametrize("variant", ["vanilla", "uncertainty", "history", "full"])
def test_real_bc_learns_reloads_and_never_selects_masked_actions(tmp_path, variant):
    module = implementation()
    train, val = decisions(), decisions(16, offset=0.25)
    result = module.train_bc(train, val, tmp_path, variant=variant, seed=11,
                             config=CFG, identity={"bank": "fixture", "threshold": 0.1})
    assert result["state"] == "COMPLETE"
    assert result["val_agreement"] == 1.0
    assert result["val_oracle_regret"] == 0.0
    payload = torch.load(tmp_path / "best.pt", weights_only=True)
    torch.testing.assert_close(payload["embedding_mean"], torch.zeros(512))
    assert bool((payload["embedding_std"] > 0).all())
    policy = module.LearnedBCPolicy(tmp_path / "best.pt")
    state = PolicyState(val["embedding"][0], 1.0, val["current_view"][0],
                        val["history_mask"][0], val["legal_action_mask"][0])
    assert policy.select(state) is Action.LEFT
    logits = policy.logits(state)
    assert np.isneginf(logits[[2, 3, 4]]).all()
    stop_only = np.array([False] * 5 + [True])
    assert policy.select(PolicyState(state.visual_embedding, 1.0, state.current_view,
                                   state.history_mask, stop_only)) is Action.STOP


def test_illegal_demonstration_target_is_rejected_before_training(tmp_path):
    module = implementation()
    train = decisions()
    train["actions"][0] = 3
    with pytest.raises(ValueError, match="legal"):
        module.train_bc(train, decisions(16), tmp_path, variant="full", seed=11,
                        config=CFG, identity={})
    assert not (tmp_path / "best.pt").exists()


def test_resume_rejects_changed_inputs_and_corrupt_selected_checkpoint(tmp_path):
    module = implementation()
    train, val = decisions(), decisions(16)
    args = dict(variant="full", seed=11, config=CFG, identity={"bank": "a"})
    first = module.train_bc(train, val, tmp_path, **args)
    assert module.train_bc(train, val, tmp_path, **args) == first
    with pytest.raises(ValueError, match="recipe"):
        module.train_bc(train, val, tmp_path, **{**args, "identity": {"bank": "b"}})
    changed = decisions()
    changed["embedding"][0, 0] += 0.2
    with pytest.raises(ValueError, match="recipe"):
        module.train_bc(changed, val, tmp_path, **args)
    with pytest.raises(FileExistsError):
        module.train_bc(train, val, tmp_path, **args, resume=False)
    (tmp_path / "best.pt").write_bytes(b"incomplete checkpoint")
    with pytest.raises(ValueError, match="checksum"):
        module.train_bc(train, val, tmp_path, **args)


def test_interrupted_training_restores_optimizer_and_rng_exactly(tmp_path, monkeypatch):
    module = implementation()
    train, val = decisions(), decisions(16)
    config = dict(CFG, epochs=7, patience=7)
    args = dict(variant="full", seed=23, config=config, identity={"bank": "resume"})
    original_save = module.atomic_torch_save

    def interrupt_after_epoch_three(payload, path):
        original_save(payload, path)
        if path.name == "last.pt" and payload["epoch"] == 3:
            raise KeyboardInterrupt("Simulated process interruption after a durable checkpoint")

    monkeypatch.setattr(module, "atomic_torch_save", interrupt_after_epoch_three)
    with pytest.raises(KeyboardInterrupt):
        module.train_bc(train, val, tmp_path / "resumed", **args)
    monkeypatch.setattr(module, "atomic_torch_save", original_save)
    a = module.train_bc(train, val, tmp_path / "resumed", **args)
    b = module.train_bc(train, val, tmp_path / "whole", **args)
    assert a["completed_epochs"] == b["completed_epochs"] == 7
    checkpoint_a = torch.load(tmp_path / "resumed" / "last.pt", weights_only=True)
    checkpoint_b = torch.load(tmp_path / "whole" / "last.pt", weights_only=True)
    for key, value in checkpoint_a["model_state"].items():
        assert torch.equal(value, checkpoint_b["model_state"][key])
    assert json.loads((tmp_path / "resumed" / "status.json").read_text())["state"] == "COMPLETE"


def test_missing_last_checkpoint_never_overwrites_partial_training(tmp_path, monkeypatch):
    module = implementation()
    args = dict(variant="full", seed=23, config=dict(CFG, epochs=7), identity={"bank": "partial"})
    original_save = module.atomic_torch_save

    def interrupt_after_checkpoint(payload, path):
        original_save(payload, path)
        if path.name == "last.pt" and payload["epoch"] == 3:
            raise KeyboardInterrupt("Simulated interruption")

    monkeypatch.setattr(module, "atomic_torch_save", interrupt_after_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        module.train_bc(decisions(), decisions(16), tmp_path, **args)
    monkeypatch.setattr(module, "atomic_torch_save", original_save)
    (tmp_path / "last.pt").unlink()
    preserved = {name: (tmp_path / name).read_bytes()
                 for name in ("best.pt", "metrics.csv", "training.log", "status.json")}
    with pytest.raises(ValueError, match="last checkpoint"):
        module.train_bc(decisions(), decisions(16), tmp_path, **args)
    assert all((tmp_path / name).read_bytes() == content for name, content in preserved.items())
    assert not (tmp_path / "last.pt").exists()
