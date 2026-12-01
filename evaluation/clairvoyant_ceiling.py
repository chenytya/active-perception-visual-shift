"""Clairvoyant task-utility ceiling: evaluation-only headroom under the frozen system.

NOT a policy, teacher, reward, or selection tool. It reads ground-truth labels, so nothing in
training, BC demonstrations, PPO rewards, checkpoint, threshold or hyperparameter selection may
import it (tests enforce this). It answers: given the frozen recognizer, action set, fusion rule,
movement costs, STOP rules and view budget, what is the best task utility any legal trajectory
could have reached for a scene, and how far is each policy from it?

For each scene: start from FRONT and enumerate every legal trajectory with the replay semantics of
``policy.offline.run_episode`` — the budget check first, then the automatic confidence stop
(respecting ``min_views``), then a decision point where explicit STOP (always policy-legal there)
or any unvisited view may be chosen; views are never revisited and fusion is the protocol's. Each
trajectory scores U = 1[final prediction == label] - cost_weight * total normalized movement cost.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from policy.actions import ACTIONS, Action
from policy.offline import OfflineEpisode

STOP = ACTIONS.index(Action.STOP)


def scene_trajectories(bank, index: int, protocol, cost_weight: float) -> list[dict]:
    """Every legal trajectory of one scene with its termination, prediction, cost and utility."""
    label = int(bank.groups[index]["class_index"])
    found = []

    def visit(prefix: tuple, cost: float) -> None:
        env = OfflineEpisode(bank, index, protocol)
        env.reset()
        for action in prefix:
            env.step(action)
        observed = len(env.visited)

        def finish(reason):
            prediction = int(np.argmax(env.output.class_probabilities))
            found.append(dict(actions=[a.value for a in prefix], views=observed, termination=reason, prediction=prediction,
                              correct=prediction == label, cost=cost, utility=float(prediction == label) - cost_weight * cost))

        if observed >= protocol.max_views:
            return finish("budget_exhausted")
        if protocol.may_stop(observed, env.output.uncertainty):
            return finish("confidence_threshold")
        legal = env.legal_action_mask
        if not legal.any():
            return finish("no_legal_action")
        if legal[STOP]:
            finish("policy_stop")
        for slot, action in enumerate(ACTIONS[:-1]):
            if legal[slot]:
                visit((*prefix, action), cost + env.action_cost(action))

    visit((), 0.0)
    return found


def scene_ceiling(bank, index: int, protocol, cost_weight: float) -> dict:
    trajectories = scene_trajectories(bank, index, protocol, cost_weight)
    best = max(trajectories, key=lambda t: (t["utility"], t["correct"], -t["views"]))
    group = bank.groups[index]
    return dict(group_id=group["group_id"], instance_id=group["instance_id"], class_index=int(group["class_index"]),
                split=group["split"], condition=group["condition"], trajectories=len(trajectories),
                any_correct=any(t["correct"] for t in trajectories), best_utility=best["utility"],
                best_correct=best["correct"], best_views=best["views"], best_actions=best["actions"],
                best_termination=best["termination"])


def policy_gaps(ceilings: list[dict], episodes: list[dict], cost_weight: float) -> tuple[list[dict], list[dict]]:
    """Per-episode gap to the scene ceiling and a per method/split/condition summary."""
    by_scene = {c["group_id"]: c for c in ceilings}
    rows = []
    for episode in episodes:
        ceiling = by_scene.get(episode["group_id"])
        if ceiling is None:
            continue
        correct = episode["prediction"] == episode["class_index"]
        utility = float(correct) - cost_weight * episode["total_cost_normalized"]
        rows.append(dict(method=episode["method"], policy_seed=episode["policy_seed"], group_id=episode["group_id"],
                         split=episode["split"], condition=episode["condition"], correct=correct, utility=utility,
                         ceiling_utility=ceiling["best_utility"], gap=ceiling["best_utility"] - utility,
                         recoverable_failure=(not correct) and ceiling["any_correct"]))
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["split"], row["condition"]].append(row)
    summary = []
    for (method, split, condition), members in sorted(groups.items()):
        failures = [r for r in members if not r["correct"]]
        summary.append(dict(method=method, split=split, condition=condition, episodes=len(members),
                            policy_utility=float(np.mean([r["utility"] for r in members])),
                            ceiling_utility=float(np.mean([r["ceiling_utility"] for r in members])),
                            mean_gap=float(np.mean([r["gap"] for r in members])),
                            failures=len(failures),
                            recoverable_failure_share=(float(np.mean([r["recoverable_failure"] for r in failures]))
                                                       if failures else math.nan)))
    return rows, summary


def ceiling_summary(ceilings: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for c in ceilings:
        groups[c["split"], c["condition"]].append(c)
    return [dict(split=split, condition=condition, scenes=len(members),
                 achievable_accuracy=float(np.mean([c["any_correct"] for c in members])),
                 ceiling_utility=float(np.mean([c["best_utility"] for c in members])),
                 ceiling_accuracy=float(np.mean([c["best_correct"] for c in members])),
                 ceiling_mean_views=float(np.mean([c["best_views"] for c in members])),
                 mean_trajectories=float(np.mean([c["trajectories"] for c in members])))
            for (split, condition), members in sorted(groups.items())]
