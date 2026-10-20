"""Hand-checked ceilings and fixed-order replays over tiny probability banks."""
import math

import numpy as np
import pytest

from evaluation.view_ceilings import (SUBSETS, best_subset_ceiling, fuse, initial_stop_floor,
                                      simulate_rule, single_view_accuracy)
from policy.actions import Action


def _scene(front, closer, others=None):
    rows = np.full((6, 6), 1 / 6)
    if others is not None:
        rows[:] = others
    rows[0], rows[5] = front, closer
    return rows


CONFIDENT_A = np.array([.97, .01, .005, .005, .005, .005])
CONFIDENT_B = np.array([.01, .97, .005, .005, .005, .005])
UNSURE = np.array([.4, .4, .05, .05, .05, .05])


def test_fusion_rules_are_hand_checkable():
    rows = np.stack([CONFIDENT_A, CONFIDENT_B])
    assert np.allclose(fuse(rows, [0, 1], 'mean'), (CONFIDENT_A + CONFIDENT_B) / 2)
    geo = fuse(rows, [0, 1], 'geo')
    assert geo[0] == pytest.approx(geo[1]) and geo.sum() == pytest.approx(1)
    assert np.allclose(fuse(rows, [0, 1], 'latest'), CONFIDENT_B)
    assert np.allclose(fuse(np.stack([UNSURE, CONFIDENT_B]), [0, 1], 'maxconf'), CONFIDENT_B)
    with pytest.raises(ValueError):
        fuse(rows, [0], 'median')
    assert len(SUBSETS) == 26 and all(s[0] == 0 and len(s) <= 4 for s in SUBSETS)


def test_single_view_and_ceilings_count_scenes():
    # Scene 0: FRONT confidently wrong, CLOSER even more confidently right, other views mildly wrong.
    # Scene 1: every view right.
    sharper_a = np.array([.99, .002, .002, .002, .002, .002])
    mildly_b = np.array([.3, .5, .05, .05, .05, .05])
    bank = np.stack([_scene(CONFIDENT_B, sharper_a, mildly_b), _scene(CONFIDENT_A, CONFIDENT_A, CONFIDENT_A)])
    labels = np.array([0, 0])
    single = single_view_accuracy(bank, labels)
    assert single['FRONT'] == 0.5 and single['CLOSER'] == 1.0 and single['TOP'] == 0.5
    floor = initial_stop_floor(bank, labels, stop_threshold=0.7)
    assert floor['stopped_fraction'] == 1.0 and floor['wrong_stopped_fraction'] == 0.5 and floor['stopped_accuracy'] == 0.5
    mean_ceiling = best_subset_ceiling(bank, labels, rule='mean', stop_threshold=0.7)
    geo_ceiling = best_subset_ceiling(bank, labels, rule='geo', stop_threshold=0.7)
    # FRONT+CLOSER is correct under both rules; the product rule is sharper, so it is at least as often confident.
    assert mean_ceiling['correct'] == 1.0 and geo_ceiling['correct'] == 1.0
    assert 0.5 <= mean_ceiling['correct_confident'] <= geo_ceiling['correct_confident'] <= 1.0
    assert best_subset_ceiling(bank, labels, rule='mean', stop_threshold=math.inf)['correct_confident'] == 1.0


def test_simulate_rule_respects_min_views_budget_and_cost():
    bank = np.stack([_scene(CONFIDENT_B, CONFIDENT_A, UNSURE)])
    labels = np.array([0])
    positions = np.array([[(0, -1, 0), (-1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (0, -.5, 0)]], dtype=float)
    radii = np.array([2.0])
    stop_at_once = simulate_rule(bank, labels, positions, radii, order=(Action.CLOSER,), rule='latest', stop_threshold=0.7)
    assert stop_at_once == dict(accuracy=0.0, mean_views=1.0, mean_cost_normalized=0.0, utility=0.0)
    second = simulate_rule(bank, labels, positions, radii, order=(Action.CLOSER,), rule='latest',
                           stop_threshold=0.7, min_views=2)
    assert second['accuracy'] == 1.0 and second['mean_views'] == 2.0
    assert second['mean_cost_normalized'] == pytest.approx(0.5 / 2.0)
    assert second['utility'] == pytest.approx(1.0 - .02 * 0.25)
    exhausted = simulate_rule(bank, labels, positions, radii, order=(Action.TOP, Action.BACK, Action.LEFT),
                              rule='mean', stop_threshold=0.0)
    assert exhausted['mean_views'] == 4.0
    with pytest.raises(ValueError):
        simulate_rule(bank, labels, positions, radii, order=(Action.TOP, Action.TOP), stop_threshold=0.7)
    with pytest.raises(ValueError):
        simulate_rule(bank, labels, positions, radii, order=(Action.TOP,), stop_threshold=0.7, min_views=5)
