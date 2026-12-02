"""Counterfactual definitions, conditional grouping and embedding removal."""
import numpy as np
import pytest
import torch

from policy.actions import Action
from policy.offline import OfflineEpisode, ShiftProtocol
from scripts.diagnose_r4 import diagnose_decision, conditional_action_analysis, WithoutEmbedding
from test_oracle_diagnostics import bank_with_probabilities


def environment(split="val"):
    before = [.4, .45, .15, 0, 0, 0]
    bank = bank_with_probabilities([before, [0, 1, 0, 0, 0, 0], [.9, .05, .05, 0, 0, 0],
                                    before, before, before], split=split)
    env = OfflineEpisode(bank,0,ShiftProtocol(0,max_views=4,min_views=4))
    env.reset()
    return env


def test_counterfactual_detects_missed_repair_and_does_not_change_state():
    env = environment()
    row = diagnose_decision(env,Action.LEFT)
    assert row["repairable"] and row["missed_repair"] and row["avoidable_wrong"]
    assert not row["all_moves_wrong"] and not row["after_correct"]
    assert row["gt_action"] == "RIGHT" and row["gt_regret"] > 0
    assert env.visited == (0,)
    repair = diagnose_decision(env,Action.RIGHT)
    assert repair["correction"] and repair["gt_agreement"] and not repair["missed_repair"]
    with pytest.raises(ValueError,match="train/val"):
        diagnose_decision(environment("test"),Action.RIGHT)


def test_conditional_action_variation_controls_current_and_history():
    rows = [dict(method="p",seed=11,current="FRONT",history=["FRONT"],pair=p,selected=a)
            for p,a in (("mug/bowl","TOP"),("can/bottle","LEFT")) for _ in range(5)]
    result = conditional_action_analysis(rows)
    assert len(result)==1 and result[0]["eligible_pairs"]==2
    assert result[0]["conditional_action_total_variation"] == .5
    for r in rows[5:]:r["history"]=["FRONT","RIGHT"]
    assert conditional_action_analysis(rows)==[]


def test_embedding_removal_preserves_observed_probabilities():
    env=environment(); state=env.state()

    class Policy:
        mean=torch.ones(512)
        def select(self, received):
            np.testing.assert_array_equal(received.visual_embedding,np.ones(512))
            np.testing.assert_array_equal(received.class_probabilities,state.class_probabilities)
            return Action.RIGHT

    original=state.visual_embedding.copy()
    assert WithoutEmbedding(Policy()).select(state)==Action.RIGHT
    np.testing.assert_array_equal(state.visual_embedding,original)
