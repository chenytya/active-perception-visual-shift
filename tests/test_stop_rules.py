"""Deployable R3 stopping rules: belief recovery, scene-free costs, rule semantics, risk model."""
import numpy as np
import pytest

from policy.actions import ACTIONS, Action
from policy.feature_bank import FeatureBank
from policy.offline import FixedSequencePolicy, OfflineEpisode, ShiftProtocol, run_episode
from simulation.camera_views import CameraViewPlanner, VIEW_IDS

CLASSES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
FROZEN = ShiftProtocol(stop_threshold=0.7, cost_weight=0.02, max_views=4, fusion="mean", min_views=2)
GATE_FREE = ShiftProtocol(stop_threshold=0.0, cost_weight=0.02, max_views=4, fusion="mean", min_views=2)


def random_bank(count=40, seed=0, split="val"):
    rng = np.random.default_rng(seed)
    groups, probabilities = [], []
    for index in range(count):
        label = index % 6
        alpha = np.ones(6) * 0.6
        alpha[label] = rng.uniform(0.6, 6.0)
        probabilities.append(rng.dirichlet(alpha, size=6))
        instance = f"object_{index % 12}"
        groups.append(dict(group_id=f"scene_{index}", instance_id=instance, class_index=label,
                           class_name=CLASSES[label], split=split, condition="iid_normal", start_index=index // 12, seed=7,
                           images=[f"{split}/{CLASSES[label]}/{instance}/start_{index // 12:03d}/{v}.png" for v in VIEW_IDS], source_root="fixture",
                           view_ids=list(VIEW_IDS)))
    unit = np.array([CameraViewPlanner.view_position(v, (0.1, -0.2, 0.3), 1.0) for v in VIEW_IDS], dtype=np.float32)
    radii = rng.uniform(0.8, 1.6, size=count).astype(np.float32)
    positions = np.stack([(unit - np.array([0.1, -0.2, 0.3], np.float32)) * r + np.array([0.1, -0.2, 0.3], np.float32)
                          for r in radii])
    return FeatureBank(groups, np.asarray(probabilities, np.float32), np.zeros((count, 6, 512), np.float32),
                       positions.astype(np.float32), radii, manifest={"fingerprint": "r3-test"})


def test_belief_tracker_recovers_per_view_posteriors_and_signals():
    from policy.stop_rules import BeliefTracker
    bank = random_bank(3)
    env = OfflineEpisode(bank, 0, GATE_FREE)
    env.reset()
    tracker = BeliefTracker()
    first = tracker.update(env.state())
    assert first["views"] == 1 and first["agreement"] == 1.0 and first["latest_agrees"] is True
    env.step(Action.LEFT)
    second = tracker.update(env.state())
    recovered = 2 * np.asarray(env.state().class_probabilities, float) - np.asarray(tracker.fused[0])
    assert np.allclose(recovered, bank.probabilities[0, VIEW_IDS.index("LEFT")], atol=1e-5)
    assert second["views"] == 2 and 0 <= second["margin"] <= second["confidence"] <= 1
    assert second["agreement"] in (0.5, 1.0)
    # A new episode resets the memory; a skipped state is an error.
    other = OfflineEpisode(bank, 1, GATE_FREE)
    other.reset()
    assert tracker.update(other.state())["views"] == 1
    other.step(Action.LEFT)
    other.step(Action.TOP)
    with pytest.raises(ValueError):
        tracker.update(other.state())


def test_movement_cost_table_matches_the_replay_costs():
    from policy.stop_rules import movement_cost
    bank = random_bank(5)
    for index in range(5):
        env = OfflineEpisode(bank, index, GATE_FREE)
        env.reset()
        for action in ACTIONS[:-1]:
            assert movement_cost(0, action) == pytest.approx(env.action_cost(action), abs=1e-5)
        env.step(Action.TOP)
        assert movement_cost(VIEW_IDS.index("TOP"), Action.BACK) == pytest.approx(env.action_cost(Action.BACK), abs=1e-5)
    assert movement_cost(0, Action.STOP) == 0.0


def test_entropy_rule_at_frozen_threshold_reproduces_the_frozen_protocol():
    from policy.stop_rules import RuledStopPolicy, StopRule
    bank = random_bank(60, seed=3)
    for index in range(len(bank.groups)):
        frozen = run_episode(OfflineEpisode(bank, index, FROZEN), FixedSequencePolicy())
        ruled = run_episode(OfflineEpisode(bank, index, GATE_FREE),
                            RuledStopPolicy(FixedSequencePolicy(), StopRule("entropy", 0.7), min_views=2))
        assert ruled["prediction"] == frozen["prediction"] and ruled["num_views"] == frozen["num_views"]
        assert [s["view_id"] for s in ruled["trace"]] == [s["view_id"] for s in frozen["trace"]]
        assert ruled["total_cost_normalized"] == pytest.approx(frozen["total_cost_normalized"])
        if frozen["termination_reason"] == "confidence_threshold":
            assert ruled["termination_reason"] == "policy_stop"
        else:
            assert ruled["termination_reason"] == frozen["termination_reason"]


def test_rules_have_the_documented_semantics():
    from policy.stop_rules import FEATURES, RiskModel, StopRule, feature_vector
    signals = dict(views=2, entropy=0.5, confidence=0.7, margin=0.5, agreement=0.5, latest_agrees=True, latest_view_entropy=0.9)
    assert StopRule("entropy", 0.5).should_stop(signals) and not StopRule("entropy", 0.4).should_stop(signals)
    assert StopRule("margin", 0.5).should_stop(signals) and not StopRule("margin", 0.6).should_stop(signals)
    assert not StopRule("entropy_agreement", 0.5).should_stop(signals)
    assert StopRule("entropy_agreement", 0.5).should_stop(dict(signals, agreement=1.0))
    with pytest.raises(ValueError):
        StopRule("risk", 0.1)
    with pytest.raises(ValueError):
        StopRule("sometimes", 0.1)
    model = RiskModel(np.zeros(len(FEATURES)), 0.0, np.zeros(len(FEATURES)), np.ones(len(FEATURES)), l2=0.01)
    assert model.predict(signals) == pytest.approx(0.5)
    assert StopRule("risk", 0.5, risk_model=model).should_stop(signals)
    assert not StopRule("risk", 0.4, risk_model=model).should_stop(signals)
    # risk_cost: stop when risk <= lambda * cost_weight * next_cost
    rule = StopRule("risk_cost", 20.0, risk_model=model, cost_weight=0.02)
    assert rule.should_stop(signals, next_cost=1.5) and not rule.should_stop(signals, next_cost=1.0)
    assert feature_vector(signals).shape == (len(FEATURES),)
    restored = RiskModel.from_json(model.to_json())
    assert restored.predict(signals) == pytest.approx(0.5)


def test_risk_model_fit_separates_a_toy_problem_and_is_deterministic():
    from policy.stop_rules import FEATURES, RiskModel
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, len(FEATURES)))
    y = (X[:, 0] - X[:, 2] + 0.3 * rng.normal(size=600)) > 0        # high entropy, low margin -> wrong
    a, b = RiskModel.fit(X, y, l2=0.01), RiskModel.fit(X, y, l2=0.01)
    assert np.allclose(a.weights, b.weights) and a.bias == b.bias
    p = a.predict_matrix(X)
    assert ((p > 0.5) == y).mean() > 0.9 and a.weights[0] > 0 and a.weights[2] < 0
    with pytest.raises(ValueError):
        RiskModel.fit(X, np.zeros(600, bool))


class StopFirst:
    """Logits policy that prefers STOP with a small margin over LEFT."""

    def logits(self, state):
        values = np.array([4.0, 3.0, 2.0, 1.0, 0.5, 5.0])
        values[~state.legal_action_mask] = -np.inf
        return values


def test_gated_policy_accepts_masks_or_defers_the_learned_stop():
    from policy.stop_rules import GatedStopPolicy, StopRule
    bank = random_bank(2)
    env = OfflineEpisode(bank, 0, FROZEN)
    env.reset()
    state = env.state()
    assert GatedStopPolicy(StopFirst(), None).select(state) == Action.STOP
    assert GatedStopPolicy(StopFirst(), "never").select(state) == Action.LEFT
    accepting = GatedStopPolicy(StopFirst(), StopRule("margin", 0.0))
    assert accepting.select(state) == Action.STOP and accepting.decisions[-1]["accepted"] is True
    refusing = GatedStopPolicy(StopFirst(), StopRule("margin", 1.1))
    assert refusing.select(state) == Action.LEFT and refusing.decisions[-1]["accepted"] is False
    with pytest.raises(ValueError):
        GatedStopPolicy(StopFirst(), "sometimes")


def test_ruled_policy_records_decisions_and_respects_min_views():
    from policy.stop_rules import RuledStopPolicy, StopRule
    bank = random_bank(4, seed=5)
    policy = RuledStopPolicy(FixedSequencePolicy(), StopRule("entropy", 10.0), min_views=2)   # would stop anywhere
    record = run_episode(OfflineEpisode(bank, 0, GATE_FREE), policy)
    assert record["num_views"] == 2 and record["termination_reason"] == "policy_stop"
    assert [d["stop"] for d in policy.decisions] == [False, True]
    eager = RuledStopPolicy(FixedSequencePolicy(), StopRule("entropy", 10.0), min_views=1)
    assert run_episode(OfflineEpisode(bank, 0, GATE_FREE), eager)["num_views"] == 1
