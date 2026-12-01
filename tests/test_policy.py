"""Action control-flow and BC logit checks on CPU fixtures."""

import numpy as np
import pytest
import torch

from integration.controller import run_recognition
from policy.actions import ACTIONS, Action
from policy.behavioral_cloning import BehavioralCloningModel
from policy.inference import ActiveViewPolicy
from simulation.environment import ActionFixtureEnvironment
from vision.inference import FixtureRecognizer


class ConstantPolicy:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def select(self, state):
        self.calls += 1
        return self.action


def test_active_action_reaches_visible_defect():
    result = run_recognition(
        ActionFixtureEnvironment(), FixtureRecognizer(), ActiveViewPolicy(), stop_threshold=0.25,
    )
    assert result.view_history == ("fixture_view_0", "fixture_view_2")
    assert result.actions == (Action.BACK,)
    assert result.prediction == 1
    assert result.termination_reason == "confidence_threshold"
    assert result.unresolved is False


def test_initial_view_exhausts_one_view_budget_without_policy_call():
    policy = ConstantPolicy(Action.STOP)
    result = run_recognition(
        ActionFixtureEnvironment(), FixtureRecognizer(), policy, max_views=1, stop_threshold=0.25,
    )
    assert result.num_views == 1
    assert result.termination_reason == "budget_exhausted"
    assert result.unresolved is True
    assert result.actions == ()
    assert policy.calls == 0


def test_resolved_final_view_retains_budget_reason():
    result = run_recognition(
        ActionFixtureEnvironment(), FixtureRecognizer(), ActiveViewPolicy(), max_views=2, stop_threshold=0.25,
    )
    assert result.termination_reason == "budget_exhausted"
    assert result.unresolved is False
    assert result.actions == (Action.BACK,)


def test_policy_stop_can_be_unresolved_and_adds_no_view():
    result = run_recognition(
        ActionFixtureEnvironment(), FixtureRecognizer(), ConstantPolicy(Action.STOP), stop_threshold=0.25,
    )
    assert result.termination_reason == "policy_stop"
    assert result.unresolved is True
    assert result.num_views == 1
    assert result.actions == (Action.STOP,)


def test_no_legal_action_is_distinct_from_budget():
    class EmptyActionEnvironment(ActionFixtureEnvironment):
        @property
        def legal_action_mask(self):
            return np.zeros(len(ACTIONS), dtype=bool)

    policy = ConstantPolicy(Action.STOP)
    result = run_recognition(EmptyActionEnvironment(), FixtureRecognizer(), policy, stop_threshold=0.25)
    assert result.termination_reason == "no_legal_action"
    assert result.unresolved is True
    assert policy.calls == 0


class ConfidentRecognizer:
    """Every view is confidently recognized (entropy far below the threshold)."""

    def predict(self, image):
        from vision.inference import RecognitionOutput
        p = np.array([.999, .001])
        return RecognitionOutput(p, np.zeros(4, np.float32), float(-(p * np.log(p)).sum()))


def test_live_rule_confident_front_and_learned_stop_is_a_one_view_policy_stop():
    result = run_recognition(ActionFixtureEnvironment(), ConfidentRecognizer(), ConstantPolicy(Action.STOP), stop_threshold=0.7)
    assert result.termination_reason == "policy_stop" and result.num_views == 1


def test_live_rule_confident_front_does_not_auto_stop_but_the_second_view_does():
    policy = ConstantPolicy(Action.BACK)
    result = run_recognition(ActionFixtureEnvironment(), ConfidentRecognizer(), policy, stop_threshold=0.7)
    assert result.termination_reason == "confidence_threshold" and result.num_views == 2
    assert policy.calls == 1 and result.actions == (Action.BACK,)


def test_live_rule_budget_precedes_confidence():
    result = run_recognition(ActionFixtureEnvironment(), ConfidentRecognizer(), ConstantPolicy(Action.BACK),
                             stop_threshold=0.7, max_views=2)
    assert result.termination_reason == "budget_exhausted" and result.num_views == 2 and result.unresolved is False
    policy = ConstantPolicy(Action.BACK)
    result = run_recognition(ActionFixtureEnvironment(), ConfidentRecognizer(), policy, stop_threshold=0.7, max_views=1)
    assert result.termination_reason == "budget_exhausted" and policy.calls == 0


def test_live_and_offline_share_one_minimum_view_rule():
    import inspect
    from integration import controller, live_policy
    from policy.offline import CONFIDENCE_STOP_MIN_VIEWS
    assert CONFIDENCE_STOP_MIN_VIEWS == 2
    assert inspect.signature(controller.run_recognition).parameters["min_views"].default == CONFIDENCE_STOP_MIN_VIEWS
    assert inspect.signature(live_policy.ObservedPolicyWorker).parameters["min_views"].default == CONFIDENCE_STOP_MIN_VIEWS


@pytest.mark.parametrize("action", [Action.LEFT, 2])
def test_controller_rejects_illegal_or_numeric_actions(action):
    with pytest.raises(ValueError):
        run_recognition(ActionFixtureEnvironment(), FixtureRecognizer(), ConstantPolicy(action), stop_threshold=0.25)


@pytest.mark.parametrize("use_uncertainty,use_history", [(False, False), (True, False), (False, True), (True, True)])
def test_bc_variants_score_actions_and_mask_illegal_outputs(use_uncertainty, use_history):
    model = BehavioralCloningModel(2, 3, 3, use_uncertainty=use_uncertainty, use_history=use_history)
    mask = torch.tensor([[False, True, False, True, False, True]])
    logits = model(torch.zeros(1, 2), torch.ones(1, 1), torch.zeros(1, 3), torch.zeros(1, 3), mask)
    assert logits.shape == (1, len(ACTIONS))
    assert torch.isneginf(logits[~mask]).all()
    assert torch.isfinite(logits[mask]).all()
    assert mask[0, logits.argmax(dim=-1).item()]
    with pytest.raises(ValueError):
        model(torch.zeros(1, 2), torch.ones(1, 1), torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros_like(mask))
