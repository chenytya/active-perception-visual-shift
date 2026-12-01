"""Reward accounting and shared replay protocol without future policy inputs."""

import importlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.bc_report import summarize_episodes
from policy.actions import Action
from policy.offline import EpisodeProtocol, OfflineEpisode, run_episode


def ppo_episode(bank, protocol, cost_weight=0.02):
    assert importlib.util.find_spec("simulation.offline_ppo_environment") is not None, \
        "PPO replay environment is not implemented"
    cls = importlib.import_module("simulation.offline_ppo_environment").PPOEpisode
    return cls(bank, 0, protocol, cost_weight=cost_weight)


def bank_fixture(class_index=0, split="train"):
    probabilities = np.zeros((1, 6, 6), dtype=np.float32)
    probabilities[:, :, :2] = (0.5, 0.5)
    probabilities[0, 1:4, :2] = (1., 0.)
    embeddings = np.zeros((1, 6, 512), dtype=np.float32)
    embeddings[0, :, 0] = np.arange(1, 7)
    group = dict(group_id="g0", instance_id="mug_instance", class_index=class_index,
                 class_name="mug", split=split, condition="iid_normal", start_index=3,
                 seed=20261007, images=[f"{view}.png" for view in
                 ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")], source_root="fixture")
    return SimpleNamespace(groups=[group], probabilities=probabilities,
                           embeddings=embeddings,
                           positions=np.array([[(0, 0, 0), (3, 4, 0), (6, 8, 0),
                                                (0, 0, 10), (0, -10, 0), (1, 0, 0)]], np.float32),
                           radii=np.array([10], np.float32))


class FixedActions:
    def __init__(self, actions):
        self.actions = iter(actions)

    def select(self, state):
        return next(self.actions)


def test_minimum_views_defers_the_initial_confidence_stop_to_the_policy():
    bank = bank_fixture()
    # FRONT is (0.5, 0.5): entropy ln 2 is below 0.7, so min_views=1 stops at once.
    assert ppo_episode(bank, EpisodeProtocol(0.7)).reset()[1]["done"] is True
    from policy.offline import ShiftProtocol
    env = ppo_episode(bank, ShiftProtocol(0.7, min_views=2))
    state, info = env.reset()
    assert state is not None and info["done"] is False and info["reward"] == 0.
    state, reward, done, info = env.step(Action.LEFT)
    assert done is True and info["record"]["termination_reason"] == "confidence_threshold"
    assert info["record"]["num_views"] == 2 and reward == pytest.approx(1. - .02 * .5)
    geo = ppo_episode(bank, ShiftProtocol(0.7, fusion="geo", min_views=2))
    geo.reset()
    assert geo.step(Action.LEFT)[3]["record"]["final_uncertainty"] < info["record"]["final_uncertainty"]


@pytest.mark.parametrize("class_index,reward", [(0, 1.), (1, 0.)])
def test_initial_confidence_stop_has_reward_but_no_policy_decision(class_index, reward):
    bank = bank_fixture(class_index)
    protocol = EpisodeProtocol(0.7)
    env = ppo_episode(bank, protocol)
    state, info = env.reset()
    assert state is None
    assert info["done"] is True
    assert info["reward"] == reward
    assert info["record"] == run_episode(OfflineEpisode(bank, 0, protocol), FixedActions([]))
    assert info["record"]["trace"][0]["action"] is None
    with pytest.raises(RuntimeError):
        env.step(Action.STOP)


def test_fourth_observation_reward_matches_utility_and_original_record_schema():
    bank, protocol = bank_fixture(), EpisodeProtocol(0.4)
    env = ppo_episode(bank, protocol)
    state, info = env.reset()
    assert info == dict(done=False, reward=0., record=None)
    assert state.visual_embedding[0] == 1
    rewards = []
    for action in (Action.LEFT, Action.RIGHT, Action.TOP):
        state, reward, done, info = env.step(action)
        rewards.append(reward)
        assert info["reward"] == reward
        assert info["done"] == done
    assert state is None and done
    assert rewards[0] == pytest.approx(-0.01)
    assert rewards[1] == pytest.approx(-0.01)
    assert rewards[2] == pytest.approx(1 - .02 * math.sqrt(2))
    record = info["record"]
    expected = run_episode(OfflineEpisode(bank, 0, protocol),
                           FixedActions([Action.LEFT, Action.RIGHT, Action.TOP]))
    assert record == expected
    assert record["termination_reason"] == "budget_exhausted"
    assert record["unresolved"] is False
    assert record["trace"][-1]["probabilities"] == [.875, .125, 0., 0., 0., 0.]
    summary = summarize_episodes([{**record, "method": "ppo", "policy_seed": 11}],
                                 protocol.stop_threshold)[0]
    assert sum(rewards) == pytest.approx(summary["accuracy"] - .02 * summary["mean_cost_normalized"])
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("class_index,reward", [(0, 1.), (1, 0.)])
def test_stop_has_no_new_image_and_terminal_reward_is_correctness(class_index, reward):
    bank, protocol = bank_fixture(class_index), EpisodeProtocol(0.)
    env = ppo_episode(bank, protocol)
    env.reset()
    state, actual, done, info = env.step(Action.STOP)
    assert state is None and done
    assert actual == reward
    record = info["record"]
    assert record["num_views"] == 1
    assert record["total_cost_normalized"] == 0
    assert record["trace"][0]["action"] == "STOP"
    assert record == run_episode(OfflineEpisode(bank, 0, protocol), FixedActions([Action.STOP]))
    with pytest.raises(RuntimeError):
        env.step(Action.LEFT)


@pytest.mark.parametrize("max_views,reason", [(2, "budget_exhausted"), (4, "confidence_threshold")])
def test_budget_precedes_confidence_on_same_observation(max_views, reason):
    env = ppo_episode(bank_fixture(split="val"), EpisodeProtocol(.6, max_views=max_views))
    env.reset()
    state, reward, done, info = env.step(Action.LEFT)
    assert state is None and done
    assert reward == pytest.approx(.99)
    assert info["record"]["termination_reason"] == reason
    assert info["record"]["trace"][-1]["probabilities"] == [.75, .25, 0., 0., 0., 0.]


def test_reset_restores_observed_history_and_invalid_actions_do_not_advance():
    env = ppo_episode(bank_fixture(), EpisodeProtocol(0.))
    with pytest.raises(RuntimeError):
        env.step(Action.LEFT)
    first, _ = env.reset()
    after, reward, done, info = env.step(Action.LEFT)
    assert not done and info["record"] is None
    assert after.history_mask.tolist() == [1, 1, 0, 0, 0, 0]
    assert after.visual_embedding[0] == 2
    assert not hasattr(after, "class_index") and not hasattr(after, "probabilities")
    for illegal in (Action.LEFT, "RIGHT"):
        with pytest.raises(ValueError):
            env.step(illegal)
    reset, info = env.reset()
    assert info == dict(done=False, reward=0., record=None)
    np.testing.assert_array_equal(reset.history_mask, first.history_mask)
    np.testing.assert_array_equal(reset.current_view, first.current_view)
    assert reset.visual_embedding[0] == 1
    _, _, _, final = env.step(Action.STOP)
    assert final["record"]["total_cost_normalized"] == 0.


@pytest.mark.parametrize("splits", [["test"], ["train", "test"], ["train", "val"]])
def test_ppo_rejects_test_and_mixed_bank_even_if_selected_group_is_train(splits):
    bank = bank_fixture(split=splits[0])
    bank.groups += [{**bank.groups[0], "split": split} for split in splits[1:]]
    with pytest.raises(ValueError, match="split|train|val"):
        ppo_episode(bank, EpisodeProtocol(0.))


@pytest.mark.parametrize("cost_weight", [-.1, float("nan"), float("inf")])
def test_ppo_rejects_nonfinite_or_negative_cost_weight(cost_weight):
    with pytest.raises(ValueError):
        ppo_episode(bank_fixture(), EpisodeProtocol(0.), cost_weight)
