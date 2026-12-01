"""Behavior checks for the four-view feature replay and privileged oracle."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from policy.actions import ACTIONS, Action
from policy.offline import (
    CoveragePolicy,
    EpisodeProtocol,
    FixedSequencePolicy,
    OfflineEpisode,
    OraclePolicy,
    RandomPolicy,
    generate_demonstrations,
    run_episode,
)


def sample_bank(*, uniform=False, class_index=0):
    """One complete six-view scene with hand-checkable predictions and poses."""
    probabilities = np.zeros((1, 6, 6), dtype=np.float32)
    probabilities[:, :, :2] = (0.5, 0.5)
    if not uniform:
        probabilities[0, 1, :2] = (1.0, 0.0)
        probabilities[0, 2, :2] = (1.0, 0.0)
    embeddings = np.zeros((1, 6, 512), dtype=np.float32)
    embeddings[0, :, 0] = np.arange(1, 7)
    positions = np.array([[
        (0, 0, 0), (3, 4, 0), (6, 8, 0), (0, 0, 10), (0, -10, 0), (1, 0, 0),
    ]], dtype=np.float32)
    names = ("mug", "bottle", "can", "bowl", "camera", "laptop")
    group = dict(group_id="g0", instance_id="mug_instance", class_index=class_index,
                 class_name=names[class_index], split="train", condition="iid_normal",
                 start_index=3, seed=20261007, images=[f"{view}.png" for view in
                 ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")],
                 source_root="fixture")
    return SimpleNamespace(groups=[group], probabilities=probabilities,
                           embeddings=embeddings, positions=positions,
                           radii=np.array([10], dtype=np.float32))


def test_peek_fuses_probabilities_without_changing_observed_state():
    env = OfflineEpisode(sample_bank(), 0, EpisodeProtocol(stop_threshold=0.0))
    first = env.reset()
    assert env.visited == (0,)
    assert first.uncertainty == pytest.approx(math.log(2))
    before = env.state()
    candidate = env.peek(Action.LEFT)
    np.testing.assert_allclose(candidate.class_probabilities, [0.75, 0.25, 0, 0, 0, 0])
    assert candidate.visual_embedding[0] == 2
    assert env.visited == (0,)
    assert env.current_view_id == "FRONT"
    np.testing.assert_array_equal(env.state().history_mask, before.history_mask)
    assert env.output is first
    assert env.action_cost(Action.LEFT, normalized=False) == pytest.approx(5.0)
    assert env.action_cost(Action.LEFT) == pytest.approx(0.5)
    assert env.action_cost(Action.STOP) == 0.0
    second = env.step(Action.LEFT)
    np.testing.assert_allclose(second.class_probabilities, candidate.class_probabilities)
    assert env.visited == (0, 1)
    assert not env.legal_action_mask[ACTIONS.index(Action.LEFT)]
    with pytest.raises(ValueError, match="illegal|visited"):
        env.peek(Action.LEFT)
    with pytest.raises(ValueError, match="illegal|visited"):
        env.step(Action.LEFT)


def test_returned_state_and_peek_cannot_mutate_future_bank_or_history():
    bank = sample_bank()
    env = OfflineEpisode(bank, 0, EpisodeProtocol(0.0))
    env.reset()
    state = env.state()
    candidate = env.peek(Action.LEFT)
    state.visual_embedding[:] = 99
    state.current_view[:] = 0
    state.history_mask[:] = 0
    state.legal_action_mask[:] = False
    candidate.class_probabilities[:] = 0
    candidate.visual_embedding[:] = 99
    assert env.visited == (0,)
    assert env.state().history_mask.tolist() == [1, 0, 0, 0, 0, 0]
    assert env.state().legal_action_mask[ACTIONS.index(Action.LEFT)]
    np.testing.assert_allclose(env.peek(Action.LEFT).class_probabilities,
                               [0.75, 0.25, 0, 0, 0, 0])
    np.testing.assert_allclose(bank.probabilities[0, 1], [1, 0, 0, 0, 0, 0])
    assert bank.embeddings[0, 1, 0] == 2


def test_cost_uses_each_group_recorded_pose_and_radius():
    bank = sample_bank()
    bank.groups.append({**bank.groups[0], "group_id": "g1", "instance_id": "other"})
    bank.probabilities = np.concatenate([bank.probabilities, bank.probabilities])
    bank.embeddings = np.concatenate([bank.embeddings, bank.embeddings])
    extra_positions = bank.positions.copy()
    extra_positions[:, :, 0] += 20
    extra_positions[0, 1] = (20, 7, 0)
    bank.positions = np.concatenate([bank.positions, extra_positions])
    bank.radii = np.array([10, 20], dtype=np.float32)
    first = OfflineEpisode(bank, 0, EpisodeProtocol(0.0))
    second = OfflineEpisode(bank, 1, EpisodeProtocol(0.0))
    first.reset()
    second.reset()
    assert first.action_cost(Action.LEFT, normalized=False) == pytest.approx(5)
    assert first.action_cost(Action.LEFT) == pytest.approx(0.5)
    assert second.action_cost(Action.LEFT, normalized=False) == pytest.approx(7)
    assert second.action_cost(Action.LEFT) == pytest.approx(0.35)


class ChooseLeft:
    def select(self, state):
        assert state.visual_embedding.shape == (512,)
        assert not hasattr(state, "class_index")
        return Action.LEFT


def test_episode_budget_precedes_confidence_and_trace_is_serializable():
    env = OfflineEpisode(sample_bank(), 0, EpisodeProtocol(stop_threshold=0.6, max_views=2))
    result = run_episode(env, ChooseLeft())
    assert result["termination_reason"] == "budget_exhausted"
    assert result["unresolved"] is False
    assert result["num_views"] == 2
    assert result["prediction"] == 0
    assert result["total_cost_m"] == pytest.approx(5)
    assert result["total_cost_normalized"] == pytest.approx(0.5)
    assert result["initial_uncertainty"] == pytest.approx(math.log(2))
    assert result["group_id"] == "g0"
    assert result["seed"] == 20261007
    assert [row["view_id"] for row in result["trace"]] == ["FRONT", "LEFT"]
    assert [row["action"] for row in result["trace"]] == ["LEFT", None]
    assert result["trace"][0]["movement_cost_m"] == pytest.approx(5)
    assert result["trace"][0]["movement_cost_normalized"] == pytest.approx(0.5)
    assert result["trace"][1]["movement_cost_m"] == 0
    assert result["trace"][1]["uncertainty"] == pytest.approx(
        -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)))
    json.dumps(result, allow_nan=False)


def test_stop_records_action_without_adding_an_observation():
    class Stop:
        def select(self, state):
            return Action.STOP

    result = run_episode(OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.0)), Stop())
    assert result["termination_reason"] == "policy_stop"
    assert result["unresolved"] is True
    assert result["num_views"] == 1
    assert result["total_cost_m"] == 0
    assert result["trace"][0]["action"] == "STOP"
    assert result["trace"][0]["movement_cost_m"] == 0


def test_optional_oracle_diagnostics_measure_regret_without_changing_rollout():
    class ChooseRight:
        def select(self, state):
            return Action.RIGHT

    baseline = run_episode(OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.0, max_views=2)),
                           ChooseRight())
    checked_env = OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.0, max_views=2))
    checked = run_episode(checked_env, ChooseRight(), oracle_diagnostics=True)
    diagnostic = checked["trace"][0]
    assert diagnostic["oracle_action"] == "LEFT"
    assert diagnostic["oracle_agreement"] is False
    # Both candidates give the same fused probabilities. The farther RIGHT
    # loses 0.05 * (1.0 - 0.5) in normalized travel cost.
    assert diagnostic["oracle_regret"] == pytest.approx(0.025)
    assert checked_env.visited == (0, 2)
    assert checked["num_views"] == baseline["num_views"] == 2
    assert [row["view_id"] for row in checked["trace"]] == ["FRONT", "RIGHT"]
    assert "oracle_action" not in checked["trace"][1]
    for row in checked["trace"]:
        for key in ("oracle_action", "oracle_agreement", "oracle_regret"):
            row.pop(key, None)
    assert checked == baseline


def test_oracle_diagnostics_score_stop_but_skip_budget_only_observation():
    class Stop:
        def select(self, state):
            return Action.STOP

    stopped = run_episode(OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.0)),
                          Stop(), oracle_diagnostics=True)
    expected = math.log(2) + 0.75 * math.log(0.75) + 0.25 * math.log(0.25) - 0.025
    assert stopped["num_views"] == 1
    assert stopped["trace"][0]["action"] == "STOP"
    assert stopped["trace"][0]["oracle_action"] == "LEFT"
    assert stopped["trace"][0]["oracle_agreement"] is False
    assert stopped["trace"][0]["oracle_regret"] == pytest.approx(expected)
    budget = run_episode(OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.0, max_views=1)),
                         Stop(), oracle_diagnostics=True)
    assert budget["termination_reason"] == "budget_exhausted"
    assert "oracle_action" not in budget["trace"][0]


def test_oracle_uses_next_fused_entropy_and_pose_cost_without_labels():
    env = OfflineEpisode(sample_bank(class_index=5), 0, EpisodeProtocol(0.0))
    env.reset()
    oracle = OraclePolicy(env)
    before = env.visited
    scores = oracle.action_scores()
    assert scores.shape == (len(ACTIONS),)
    assert scores[ACTIONS.index(Action.LEFT)] > scores[ACTIONS.index(Action.RIGHT)] > 0
    assert scores[ACTIONS.index(Action.STOP)] == 0
    assert oracle.select(env.state()) == Action.LEFT
    assert env.visited == before
    other_label = OfflineEpisode(sample_bank(class_index=0), 0, EpisodeProtocol(0.0))
    other_label.reset()
    np.testing.assert_allclose(OraclePolicy(other_label).action_scores(), scores)
    env.step(Action.LEFT)
    assert np.isneginf(oracle.action_scores()[ACTIONS.index(Action.LEFT)])
    env2 = OfflineEpisode(sample_bank(uniform=True), 0, EpisodeProtocol(0.0))
    env2.reset()
    assert OraclePolicy(env2).select(env2.state()) == Action.STOP


def test_coverage_uses_bearings_and_random_never_samples_stop_with_movements():
    env = OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.0))
    env.reset()
    heuristic = CoveragePolicy()
    assert heuristic.select(env.state()) == Action.BACK
    env.step(Action.BACK)
    assert heuristic.select(env.state()) == Action.LEFT
    first, second = RandomPolicy(91), RandomPolicy(91)
    samples1 = [first.select(env.state()) for _ in range(30)]
    samples2 = [second.select(env.state()) for _ in range(30)]
    assert samples1 == samples2
    assert all(action != Action.STOP and env.legal_action_mask[ACTIONS.index(action)]
               for action in samples1)


def test_fixed_sequence_follows_order_skips_visited_and_stops_at_budget():
    env = OfflineEpisode(sample_bank(uniform=True), 0, EpisodeProtocol(0.0))
    env.reset()
    policy = FixedSequencePolicy()
    assert policy.select(env.state()) == Action.CLOSER
    env.step(Action.CLOSER)
    assert policy.select(env.state()) == Action.TOP
    env.step(Action.TOP)
    assert policy.select(env.state()) == Action.BACK
    env.step(Action.BACK)
    # Budget of four observations: only STOP remains legal.
    assert policy.select(env.state()) == Action.STOP
    custom = FixedSequencePolicy((Action.BACK, Action.LEFT))
    env2 = OfflineEpisode(sample_bank(uniform=True), 0, EpisodeProtocol(0.0))
    env2.reset()
    env2.step(Action.BACK)
    assert custom.select(env2.state()) == Action.LEFT
    env2.step(Action.LEFT)
    # Order exhausted while movements remain legal: the policy still ends the episode.
    assert custom.select(env2.state()) == Action.STOP
    record = run_episode(OfflineEpisode(sample_bank(uniform=True), 0, EpisodeProtocol(0.0)), FixedSequencePolicy())
    assert [t["view_id"] for t in record["trace"]] == ["FRONT", "CLOSER", "TOP", "BACK"]
    assert record["termination_reason"] == "budget_exhausted"
    for bad in ((), (Action.STOP,), (Action.TOP, Action.TOP), ("TOP",)):
        with pytest.raises(ValueError):
            FixedSequencePolicy(bad)


def test_protocol_fusion_rule_and_minimum_views_before_confidence_stop():
    from policy.offline import fuse_probabilities
    rows = np.array([[0.5, 0.5, 0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0]])
    assert np.allclose(fuse_probabilities(rows, "mean"), [0.75, 0.25, 0, 0, 0, 0])
    geo = fuse_probabilities(rows, "geo")
    assert geo[0] > 0.999 and geo.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fuse_probabilities(rows, "median")
    from dataclasses import asdict
    from policy.offline import ShiftProtocol
    for bad in (dict(fusion="median"), dict(min_views=0), dict(min_views=5), dict(min_views=2.0)):
        with pytest.raises(ValueError):
            ShiftProtocol(0.1, **bad)
    # Frozen recipes store the three-key form; the subclass defaults behave identically.
    assert asdict(EpisodeProtocol(0.1)) == dict(stop_threshold=0.1, cost_weight=0.05, max_views=4)
    assert asdict(ShiftProtocol(0.1)) == dict(stop_threshold=0.1, cost_weight=0.05, max_views=4, fusion="mean", min_views=1)
    assert EpisodeProtocol(0.1).fusion_rule == "mean" and EpisodeProtocol(0.1).minimum_views == 1
    # Mean fusion of FRONT (0.5, 0.5) and LEFT (1, 0) stays uncertain; the geometric mean is confident.
    mean_env = OfflineEpisode(sample_bank(), 0, EpisodeProtocol(0.1))
    mean_env.reset()
    mean_env.step(Action.LEFT)
    geo_env = OfflineEpisode(sample_bank(), 0, ShiftProtocol(0.1, fusion="geo"))
    geo_env.reset()
    geo_env.step(Action.LEFT)
    assert mean_env.output.uncertainty > 0.1 > geo_env.output.uncertainty
    assert geo_env.state().uncertainty == geo_env.output.uncertainty
    # With a permissive threshold the uniform FRONT view would stop at once; min_views=2 forces a second view.
    protocol = ShiftProtocol(stop_threshold=1.0, min_views=2)
    assert not protocol.may_stop(1, 0.5) and protocol.may_stop(2, 0.5) and not protocol.may_stop(2, 1.5)
    record = run_episode(OfflineEpisode(sample_bank(uniform=True), 0, protocol), FixedSequencePolicy())
    assert [t["view_id"] for t in record["trace"]] == ["FRONT", "CLOSER"]
    assert record["termination_reason"] == "confidence_threshold" and record["num_views"] == 2
    single = run_episode(OfflineEpisode(sample_bank(uniform=True), 0, EpisodeProtocol(1.0)), FixedSequencePolicy())
    assert single["num_views"] == 1 and single["termination_reason"] == "confidence_threshold"
    assert len(generate_demonstrations(sample_bank(uniform=True), EpisodeProtocol(1.0))["actions"]) == 0
    forced = generate_demonstrations(sample_bank(uniform=True), protocol)
    assert len(forced["actions"]) == 1 and forced["history_mask"][0].tolist() == [1, 0, 0, 0, 0, 0]


def test_demonstrations_enumerate_unique_reachable_decisions_with_legal_labels():
    bank = sample_bank(uniform=True)
    demonstrations = generate_demonstrations(bank, EpisodeProtocol(0.0))
    # FRONT; five two-view states; five choices times four distinct third views.
    assert demonstrations["embedding"].shape == (26, 512)
    assert demonstrations["uncertainty"].shape == (26, 1)
    assert demonstrations["current_view"].shape == (26, 6)
    assert demonstrations["history_mask"].shape == (26, 6)
    assert demonstrations["legal_action_mask"].shape == (26, 6)
    assert demonstrations["legal_action_mask"].dtype == np.bool_
    assert demonstrations["actions"].shape == (26,)
    assert demonstrations["actions"].dtype == np.int64
    assert demonstrations["group_indices"].tolist() == [0] * 26
    assert demonstrations["action_scores"].shape == (26, 6)
    assert np.all(demonstrations["actions"] == ACTIONS.index(Action.STOP))
    assert np.all(demonstrations["legal_action_mask"][
        np.arange(26), demonstrations["actions"]])
    keys = {(tuple(history), tuple(current)) for history, current in zip(
        demonstrations["history_mask"], demonstrations["current_view"])}
    assert len(keys) == 26


def test_demonstrations_return_shaped_empty_arrays_when_gate_stops_initial_view():
    rows = generate_demonstrations(sample_bank(), EpisodeProtocol(stop_threshold=1.0))
    assert rows["embedding"].shape == (0, 512)
    assert rows["uncertainty"].shape == (0, 1)
    assert rows["current_view"].shape == (0, 6)
    assert rows["history_mask"].shape == (0, 6)
    assert rows["legal_action_mask"].shape == (0, 6)
    assert rows["actions"].shape == (0,)
    assert rows["group_indices"].shape == (0,)
    assert rows["action_scores"].shape == (0, 6)
