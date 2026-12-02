"""R4: matched movement-only teachers and an observed-class-pair lookup baseline.

Labels and candidate images are privileged training/diagnostic data. Deployed
lookup and BC policies receive PolicyState only. Historical protocols are untouched.
"""
from collections import defaultdict
import itertools

import numpy as np

from policy.actions import ACTIONS, Action
from policy.offline import OfflineEpisode, generate_demonstrations
from simulation.camera_views import VIEW_IDS


OBJECTIVES = ("entropy", "gt_logprob")


class MovementOnlyPolicy:
    """Fix learned STOP off for every R4 method; shared automatic gates still apply."""

    def __init__(self, policy):
        self.policy = policy

    def select(self, state):
        from dataclasses import replace
        mask = state.legal_action_mask.copy()
        mask[-1] = False
        if not mask.any():
            return Action.STOP
        return self.policy.select(replace(state, legal_action_mask=mask))


def reconstruct(bank, data, row, protocol):
    env = OfflineEpisode(bank, int(data["group_indices"][row]), protocol)
    env.reset()
    current = int(data["current_view"][row].argmax())
    visited = np.flatnonzero(data["history_mask"][row])
    # Mean/geometric fusion is order invariant; latest embedding depends on current.
    order = [i for i in visited if i not in (0, current)]
    if current != 0:
        order.append(current)
    for i in order:
        env.step(Action(VIEW_IDS[i]))
    return env


def candidate_scores(env, objective):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown R4 teacher objective: {objective}")
    scores = np.full(len(ACTIONS), -np.inf)
    label = int(env.group["class_index"])
    before = env.output
    for i, action in enumerate(ACTIONS[:-1]):
        if not env.legal_action_mask[i]:
            continue
        after = env.peek(action)
        if objective == "entropy":
            gain = before.uncertainty - after.uncertainty
        else:
            gain = np.log(max(float(after.class_probabilities[label]), 1e-8)) - np.log(
                max(float(before.class_probabilities[label]), 1e-8))
        scores[i] = gain - env.protocol.cost_weight * env.action_cost(action)
    return scores


def matched_demonstrations(bank, protocol):
    """Identical exhaustive observed states; only teacher labels/scores differ."""
    if not bank.groups:
        raise ValueError("R4 needs a nonempty feature-bank split")
    if any(g["split"] not in ("train", "val") or g["condition"] != "iid_normal" for g in bank.groups):
        raise ValueError("R4 demonstrations require Normal train/val only")
    common = generate_demonstrations(bank, protocol, class_probabilities=True)
    if not len(common["actions"]):
        raise ValueError("No R4 decision states under this protocol")
    common["legal_action_mask"][:, -1] = False
    datasets = {name: {k: v.copy() for k, v in common.items()} for name in OBJECTIVES}
    diagnostics = []
    for row in range(len(common["actions"])):
        env = reconstruct(bank, common, row, protocol)
        before = int(np.argmax(env.output.class_probabilities))
        label = int(env.group["class_index"])
        top = np.argsort(-env.output.class_probabilities, kind="stable")[:2]
        pair = "|".join(str(i) for i in sorted(top))
        for objective, data in datasets.items():
            scores = candidate_scores(env, objective)
            choice = int(scores.argmax())
            data["actions"][row] = choice
            data["action_scores"][row] = scores
            after = int(np.argmax(env.peek(ACTIONS[choice]).class_probabilities))
            diagnostics.append(dict(group_id=env.group["group_id"], state_index=row,
                                    class_index=label, pair=pair, objective=objective,
                                    action=ACTIONS[choice].value, score=float(scores[choice]),
                                    before_correct=before == label, after_correct=after == label,
                                    correction=before != label and after == label,
                                    damage=before == label and after != label,
                                    cost=env.action_cost(ACTIONS[choice])))
    return datasets, diagnostics


def pair_key(probabilities, current_view):
    top = np.argsort(-np.asarray(probabilities), kind="stable")[:2]
    return f"{min(top)}:{max(top)}:{int(np.argmax(current_view))}"


class PairLookupPolicy:
    """Train-only average GT gains conditioned on observed top-two classes and view."""

    def __init__(self, table, fallback):
        self.table, self.fallback = table, np.asarray(fallback)

    @classmethod
    def fit(cls, data):
        totals = defaultdict(lambda: np.zeros(6))
        counts = defaultdict(lambda: np.zeros(6))
        for p, v, scores, legal in zip(data["class_probabilities"], data["current_view"],
                                       data["action_scores"], data["legal_action_mask"]):
            key = pair_key(p, v)
            for bucket in (key, "global"):
                totals[bucket][legal] += scores[legal]
                counts[bucket][legal] += 1
        fallback = np.divide(totals["global"], counts["global"],
                             out=np.zeros(6), where=counts["global"] > 0)
        table = {k: np.divide(totals[k], counts[k], out=fallback.copy(), where=counts[k] > 0).tolist()
                 for k in totals if k != "global"}
        return cls(table, fallback)

    def select(self, state):
        key = pair_key(state.class_probabilities, state.current_view)
        scores = np.asarray(self.table.get(key, self.fallback)).copy()
        scores[~state.legal_action_mask] = -np.inf
        return ACTIONS[int(scores.argmax())]


def best_fixed_order(bank, protocol):
    """Choose a strong sequence on Normal validation only; never evaluation scenes."""
    from policy.offline import FixedSequencePolicy, run_episode
    if not bank.groups or any(g["split"] != "val" or g["condition"] != "iid_normal" for g in bank.groups):
        raise ValueError("Fixed-sequence selection requires Normal validation only")
    best, best_value = None, -np.inf
    for order in itertools.permutations(ACTIONS[:-1], protocol.max_views - 1):
        values = []
        for index in range(len(bank.groups)):
            result = run_episode(OfflineEpisode(bank, index, protocol), MovementOnlyPolicy(FixedSequencePolicy(order)))
            values.append(float(result["prediction"] == result["class_index"]) -
                          protocol.cost_weight * result["total_cost_normalized"])
        value = float(np.mean(values))
        if value > best_value:
            best, best_value = order, value
    return best, best_value
