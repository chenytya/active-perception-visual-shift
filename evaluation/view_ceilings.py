"""Privileged diagnostics over cached per-view probabilities: what could any policy reach?

Everything here reads labels and unobserved views, so it bounds and explains
policy results; it is never a policy. ``simulate_rule`` replays full episodes
under the frozen semantics (FRONT first, budget before confidence, STOP adds no
image) for scene-independent fixed orders and alternative shared rules so that
protocol choices can be compared on validation only.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from policy.actions import ACTIONS, Action
from simulation.camera_views import VIEW_IDS
from vision.uncertainty import predictive_entropy

FUSION_RULES = ('mean', 'geo', 'maxconf', 'latest')
# Every subset of at most four views that starts with FRONT.
SUBSETS = tuple((0,) + c for k in range(0, 4) for c in itertools.combinations(range(1, 6), k))


def fuse(probabilities: np.ndarray, visited, rule: str = 'mean') -> np.ndarray:
    """Fuse the observed views' probability rows [6,6] -> [6] under one rule."""
    rows = np.asarray(probabilities, dtype=np.float64)[list(visited)]
    if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows):
        raise ValueError('fusion needs at least one observed six-class row')
    if rule == 'mean':
        return rows.mean(axis=0)
    if rule == 'geo':
        log_mean = np.log(np.clip(rows, 1e-12, 1)).mean(axis=0)
        value = np.exp(log_mean - log_mean.max())
        return value / value.sum()
    if rule == 'maxconf':
        return rows[int(np.argmax(rows.max(axis=1)))]
    if rule == 'latest':
        return rows[-1]
    raise ValueError(f'unknown fusion rule: {rule}')


def single_view_accuracy(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """Accuracy of each named view alone over scenes [G,6,6]."""
    return {view: float((probabilities[:, index].argmax(axis=1) == labels).mean())
            for index, view in enumerate(VIEW_IDS)}


def best_subset_ceiling(probabilities: np.ndarray, labels: np.ndarray, *, rule: str = 'mean',
                        stop_threshold: float) -> dict:
    """Fraction of scenes where some <=4-view subset (with FRONT) is correct, and correct and confident."""
    correct = confident = 0
    for scene, label in zip(probabilities, labels):
        hit = hit_confident = False
        for subset in SUBSETS:
            fused = fuse(scene, subset, rule)
            if int(fused.argmax()) == int(label):
                hit = True
                if predictive_entropy(fused) <= stop_threshold:
                    hit_confident = True
        correct += hit
        confident += hit_confident
    return dict(correct=correct / len(labels), correct_confident=confident / len(labels))


def initial_stop_floor(probabilities: np.ndarray, labels: np.ndarray, stop_threshold: float) -> dict:
    """Scenes the shared rule stops on FRONT before any policy acts, and how many are wrong."""
    front = probabilities[:, 0]
    stopped = np.asarray([predictive_entropy(row) <= stop_threshold for row in front])
    wrong = stopped & (front.argmax(axis=1) != labels)
    return dict(stopped_fraction=float(stopped.mean()), wrong_stopped_fraction=float(wrong.mean()),
                stopped_accuracy=float((front[stopped].argmax(axis=1) == labels[stopped]).mean()) if stopped.any() else None)


def simulate_rule(probabilities: np.ndarray, labels: np.ndarray, positions: np.ndarray, radii: np.ndarray, *,
                  order, rule: str = 'mean', stop_threshold: float, max_views: int = 4,
                  min_views: int = 1, utility_cost_weight: float = .02) -> dict:
    """Replay a fixed movement order under a fusion rule and a minimum view count before confidence stops."""
    order = [ACTIONS.index(a) if isinstance(a, Action) else int(a) for a in order]
    if any(i < 0 or i >= 5 for i in order) or len(set(order)) != len(order):
        raise ValueError('order must list distinct camera movements')
    if type(min_views) is not int or not 1 <= min_views <= max_views:
        raise ValueError('min_views must lie in [1, max_views]')
    hits, views, costs = [], [], []
    for scene, label, pose, radius in zip(probabilities, labels, positions, radii):
        visited, travelled = [0], 0.0
        while len(visited) < max_views:
            if len(visited) >= min_views and predictive_entropy(fuse(scene, visited, rule)) <= stop_threshold:
                break
            target = next((VIEW_IDS.index(ACTIONS[i].value) for i in order
                           if VIEW_IDS.index(ACTIONS[i].value) not in visited), None)
            if target is None:
                break
            travelled += float(np.linalg.norm(pose[target] - pose[visited[-1]])) / float(radius)
            visited.append(target)
        hits.append(int(fuse(scene, visited, rule).argmax()) == int(label))
        views.append(len(visited))
        costs.append(travelled)
    accuracy, cost = float(np.mean(hits)), float(np.mean(costs))
    return dict(accuracy=accuracy, mean_views=float(np.mean(views)), mean_cost_normalized=cost,
                utility=accuracy - utility_cost_weight * cost)


def condition_arrays(bank, split: str, condition: str):
    """Select one split/condition from a feature bank as aligned arrays."""
    index = [i for i, g in enumerate(bank.groups) if g['split'] == split and g['condition'] == condition]
    if not index:
        raise ValueError(f'no scenes for {split}/{condition}')
    labels = np.asarray([bank.groups[i]['class_index'] for i in index])
    return (np.asarray(bank.probabilities[index], dtype=np.float64), labels,
            np.asarray(bank.positions[index], dtype=np.float64), np.asarray(bank.radii[index], dtype=np.float64))


def diagnose(bank, *, stop_threshold: float, conditions=(('val', 'iid_normal'), ('test', 'iid_normal'),
                                                         ('test', 'low_light'), ('test', 'partial_occlusion'))) -> dict:
    """Ceilings per condition plus fixed-order replays under every fusion rule and min_views in (1, 2)."""
    orders = {'CLOSER,TOP,BACK': (Action.CLOSER, Action.TOP, Action.BACK),
              'BACK,CLOSER,TOP': (Action.BACK, Action.CLOSER, Action.TOP),
              'TOP,CLOSER,BACK': (Action.TOP, Action.CLOSER, Action.BACK)}
    result = {}
    for split, condition in conditions:
        probabilities, labels, positions, radii = condition_arrays(bank, split, condition)
        entry = dict(scenes=len(labels), single_view=single_view_accuracy(probabilities, labels),
                     initial_stop=initial_stop_floor(probabilities, labels, stop_threshold),
                     all_six={rule: float(np.mean([int(fuse(p, range(6), rule).argmax()) == int(y)
                                                   for p, y in zip(probabilities, labels)])) for rule in FUSION_RULES},
                     best_subset={rule: best_subset_ceiling(probabilities, labels, rule=rule, stop_threshold=stop_threshold)
                                  for rule in ('mean', 'geo')},
                     fixed_orders={})
        for name, order in orders.items():
            for rule in FUSION_RULES:
                for min_views in (1, 2):
                    entry['fixed_orders'][f'{name}|{rule}|min{min_views}'] = simulate_rule(
                        probabilities, labels, positions, radii, order=order, rule=rule,
                        stop_threshold=stop_threshold, min_views=min_views)
        result[f'{split}/{condition}'] = entry
    return result
