"""BC initialized actor/critic behavior and observation-only tensor boundaries."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policy.actions import ACTION_NAMES, ACTIONS, Action
from policy.inference import PolicyState
from policy.train_bc import LearnedBCPolicy, _model


def ppo_module():
    assert importlib.util.find_spec("policy.ppo") is not None, "PPO actor/critic is not implemented"
    return importlib.import_module("policy.ppo")


def bc_checkpoint(tmp_path):
    torch.manual_seed(11)
    model = _model("full", 128)
    payload = dict(architecture="bc_mlp", variant="full", hidden_dim=128,
                   model_state=model.state_dict(), action_names=list(ACTION_NAMES),
                   embedding_mean=torch.linspace(-2, 2, 512),
                   embedding_std=torch.linspace(0.25, 2, 512), identity={"fixture": True})
    path = tmp_path / "bc.pt"
    torch.save(payload, path)
    return path, payload


def observed_state(offset=0):
    return PolicyState(np.linspace(-3, 4, 512, dtype=np.float32) + offset,
                       0.65, np.array([1, 0, 0, 0, 0, 0], np.float32),
                       np.array([1, 0, 0, 0, 0, 0], np.float32),
                       np.array([True, False, True, False, True, True]))


def test_initial_actor_reproduces_bc_weights_normalization_logits_and_actions(tmp_path):
    module = ppo_module()
    path, payload = bc_checkpoint(tmp_path)
    model = module.ActorCritic.from_bc(path)
    reference = LearnedBCPolicy(path)
    assert isinstance(model, torch.nn.Module)
    for name, tensor in payload["model_state"].items():
        assert torch.equal(model.actor.state_dict()[name.removeprefix("network.")], tensor)
    buffers = dict(model.named_buffers())
    assert torch.equal(buffers["embedding_mean"], payload["embedding_mean"])
    assert torch.equal(buffers["embedding_std"], payload["embedding_std"])
    assert not ({"embedding_mean", "embedding_std"} & dict(model.named_parameters()).keys())
    for state in (observed_state(), observed_state(1)):
        inputs = module.state_tensors([state])
        assert torch.equal(inputs[0][0], torch.from_numpy(state.visual_embedding))
        logits, values = model(*inputs)
        assert torch.equal(logits[0], torch.from_numpy(reference.logits(state)))
        assert values.tolist() == [0.0]
        assert model.select(state) == reference.select(state)
    logits, values = model(*module.state_tensors([observed_state(), observed_state(1)]))
    assert logits.shape == (2, 6)
    assert values.shape == (2,)


def test_mask_blocks_highest_illegal_action_and_critic_trains_shared_hidden_layer():
    module = ppo_module()
    model = module.ActorCritic()
    with torch.no_grad():
        model.actor[2].weight.zero_()
        model.actor[2].bias.copy_(torch.tensor([1., 100., 2., 90., 3., 4.]))
        model.value_head.weight.fill_(1.)
    logits, values = model(*module.state_tensors([observed_state()]))
    assert torch.isneginf(logits[0, [1, 3]]).all()
    assert model.select(observed_state()) == Action.STOP
    values.sum().backward()
    assert model.actor[0].weight.grad.abs().sum() > 0
    assert model.actor[2].weight.grad is None


def test_checkpoint_roundtrip_restores_actor_and_normalization_without_bc(tmp_path):
    module = ppo_module()
    path, _ = bc_checkpoint(tmp_path)
    source = module.ActorCritic.from_bc(path)
    with torch.no_grad():
        source.value_head.bias.fill_(0.4)
    restored = module.ActorCritic()
    restored.load_state_dict(source.state_dict())
    inputs = module.state_tensors([observed_state()])
    for actual, expected in zip(restored(*inputs), source(*inputs)):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("field,value", [
    ("architecture", "other"), ("variant", "history"), ("hidden_dim", 64),
    ("hidden_dim", 128.0), ("embedding_mean", None), ("embedding_std", None),
    ("action_names", list(reversed(ACTION_NAMES))),
    ("embedding_mean", torch.full((512,), float("nan"))),
    ("embedding_std", torch.zeros(512)), ("embedding_std", torch.ones(511)),
    ("model_state", {"network.0.weight": torch.full((128, 525), float("inf"))}),
])
def test_bc_loading_rejects_incompatible_or_nonfinite_checkpoint(tmp_path, field, value):
    module = ppo_module()
    path, payload = bc_checkpoint(tmp_path)
    payload[field] = value
    torch.save(payload, path)
    with pytest.raises(ValueError):
        module.ActorCritic.from_bc(path)


@pytest.mark.parametrize("replacement", [torch.full((128, 525), float("nan")), torch.zeros(128, 524)])
def test_bc_loading_checks_actual_actor_parameter_values_and_dimensions(tmp_path, replacement):
    module = ppo_module()
    path, payload = bc_checkpoint(tmp_path)
    payload["model_state"]["network.0.weight"] = replacement
    torch.save(payload, path)
    with pytest.raises(ValueError):
        module.ActorCritic.from_bc(path)


@pytest.mark.parametrize("index,value", [
    (0, torch.zeros(1, 511)), (1, torch.tensor([[float("nan")]])),
    (2, torch.full((1, 6), float("inf"))), (3, torch.zeros(2, 6)),
    (4, torch.ones(1, 6)), (4, torch.zeros(1, 6, dtype=torch.bool)),
])
def test_forward_rejects_malformed_or_nonfinite_observation(index, value):
    module = ppo_module()
    inputs = list(module.state_tensors([observed_state()]))
    inputs[index] = value
    with pytest.raises(ValueError):
        module.ActorCritic()(*inputs)


def test_state_tensor_boundary_rejects_empty_nonfinite_and_nonboolean_batches():
    module = ppo_module()
    with pytest.raises(ValueError):
        module.state_tensors([])
    state = observed_state()
    for field, value in (("visual_embedding", np.full(512, np.nan)),
                         ("legal_action_mask", np.ones(6, np.float32))):
        bad = SimpleNamespace(**{**vars(state), field: value})
        with pytest.raises(ValueError):
            module.state_tensors([bad])
