"""Reported scores must reflect real stopping traces and matched conditions."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest


def episode(group, *, condition='iid_normal', correct=True, views=1):
    p = [.8, .04, .04, .04, .04, .04] if correct else [.1, .8, .025, .025, .025, .025]
    trace = [dict(view_id='FRONT', probabilities=p, prediction=int(not correct),
                  confidence=.8, uncertainty=.3)]
    if views == 2:
        trace[0].update(prediction=1, uncertainty=.9)
        trace.append(dict(view_id='TOP', probabilities=[.9, .02, .02, .02, .02, .02],
                          prediction=0, confidence=.9, uncertainty=.2))
    return dict(group_id=f'{group}_{condition}', instance_id=group, start_index=0,
                seed=1, condition=condition, split='test', class_index=0,
                class_name='mug', method='full', policy_seed=11,
                prediction=trace[-1]['prediction'], confidence=trace[-1]['confidence'],
                final_uncertainty=trace[-1]['uncertainty'], initial_uncertainty=trace[0]['uncertainty'],
                unresolved=False, termination_reason='confidence_threshold',
                num_views=views, total_cost_m=views-1, total_cost_normalized=2*(views-1),
                trace=trace)


def test_success_at_k_counts_first_observation_and_shared_confidence():
    from evaluation.bc_report import summarize_episodes
    rows = summarize_episodes([episode('a'), episode('b', views=2)], .5)
    assert len(rows) == 1
    row = rows[0]
    assert row['accuracy'] == 1.0
    assert row['success_at_1'] == .5
    assert row['success_at_2'] == row['success_at_4'] == 1.0
    assert row['mean_views'] == 1.5
    assert row['mean_cost_m'] == .5
    assert row['mean_cost_normalized'] == 1.0
    assert row['ece'] == pytest.approx(.15)


def test_paired_shift_drop_requires_identical_episode_population():
    from evaluation.bc_report import paired_shift_drops
    records = [episode('a'), episode('a', condition='low_light', correct=False),
               episode('a', condition='partial_occlusion')]
    drops = paired_shift_drops(records)
    assert drops[0]['accuracy_drop'] == 1.0
    assert drops[1]['accuracy_drop'] == 0.0
    with pytest.raises(ValueError, match='paired'):
        paired_shift_drops(records[:-1])
    with pytest.raises(ValueError, match='duplicate'):
        paired_shift_drops(records + [copy.deepcopy(records[0])])


def test_threshold_selection_uses_validation_only_and_precision_constraint():
    from evaluation.bc_report import select_stop_threshold
    probabilities = np.tile([.995, .001, .001, .001, .001, .001], (6, 6, 1)).astype('float32')
    bank = SimpleNamespace(groups=[dict(split='val', class_index=0) for _ in range(6)],
                           probabilities=probabilities)
    result = select_stop_threshold(bank)
    assert result['threshold'] >= .1
    assert result['selected_count'] == 36
    bank.groups[-1]['split'] = 'test'
    with pytest.raises(ValueError, match='validation'):
        select_stop_threshold(bank)


def test_threshold_falls_back_without_sufficient_correct_confident_samples():
    from evaluation.bc_report import select_stop_threshold
    probabilities = np.tile([.001, .995, .001, .001, .001, .001], (6, 6, 1)).astype('float32')
    bank = SimpleNamespace(groups=[dict(split='val', class_index=0) for _ in range(6)],
                           probabilities=probabilities)
    assert select_stop_threshold(bank)['threshold'] == 0.0


def test_expert_agreement_uses_decisions_only_not_auto_stopped_observations():
    from evaluation.bc_report import summarize_episodes
    first, second = episode('a'), episode('b', views=2)
    second['trace'][0].update(oracle_agreement=False, oracle_regret=.2)
    result = summarize_episodes([first, second], .5)[0]
    assert result['decision_count'] == 1
    assert result['expert_agreement'] == 0.0
    assert result['mean_oracle_regret'] == .2
