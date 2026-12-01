"""PPO rewards around the existing frozen six-view observation protocol."""

from __future__ import annotations

import math

import numpy as np

from policy.actions import ACTIONS, Action
from policy.offline import EpisodeProtocol, OfflineEpisode, _trace_observation


class PPOEpisode:
    """Reveal observed PolicyState only; labels enter terminal reward and metrics."""

    def __init__(self, bank, index: int, protocol: EpisodeProtocol, cost_weight=0.02):
        splits = {group["split"] for group in bank.groups}
        if len(splits) != 1 or not splits <= {"train", "val"}:
            raise ValueError("PPO requires a single train or val split; test and mixed banks are forbidden")
        if not math.isfinite(cost_weight) or cost_weight < 0:
            raise ValueError("cost_weight must be finite and nonnegative")
        self._episode = OfflineEpisode(bank, index, protocol)
        self.cost_weight = float(cost_weight)
        self._started = False
        self._done = False
        self._trace: list[dict] = []
        self._total_m = self._total_normalized = 0.0

    def _gate(self):
        if len(self._episode.visited) >= self._episode.protocol.max_views:
            return "budget_exhausted"
        if self._episode.protocol.may_stop(len(self._episode.visited), self._episode.output.uncertainty):
            return "confidence_threshold"
        return None

    def _finish(self, reason):
        self._done = True
        env = self._episode
        output, group = env.output, env.group
        prediction = int(np.argmax(output.class_probabilities))
        record = dict(group_id=group["group_id"], instance_id=group["instance_id"],
                      class_index=int(group["class_index"]), class_name=group["class_name"],
                      split=group["split"], condition=group["condition"],
                      start_index=int(group["start_index"]), seed=int(group["seed"]),
                      prediction=prediction, confidence=float(output.class_probabilities[prediction]),
                      final_uncertainty=float(output.uncertainty),
                      unresolved=bool(output.uncertainty > env.protocol.stop_threshold),
                      termination_reason=reason, num_views=len(self._trace),
                      total_cost_m=self._total_m, total_cost_normalized=self._total_normalized,
                      initial_uncertainty=float(self._trace[0]["uncertainty"]), trace=self._trace)
        return float(prediction == int(group["class_index"])), record

    def reset(self):
        """Start at FRONT, recording an automatic stop without inventing an action."""
        self._episode.reset()
        self._started, self._done = True, False
        self._total_m = self._total_normalized = 0.0
        self._trace = [_trace_observation(self._episode)]
        reason = self._gate()
        if reason is not None:
            reward, record = self._finish(reason)
            return None, dict(done=True, reward=reward, record=record)
        return self._episode.state(), dict(done=False, reward=0.0, record=None)

    def step(self, action: Action):
        """Charge real movement costs and add correctness only at termination."""
        if not self._started:
            raise RuntimeError("reset the PPO episode before acting")
        if self._done:
            raise RuntimeError("cannot act after the PPO episode has terminated")
        env = self._episode
        if not isinstance(action, Action) or not env.legal_action_mask[ACTIONS.index(action)]:
            raise ValueError("PPO selected an illegal or previously visited named action")
        reward = 0.0
        if action == Action.STOP:
            self._trace[-1]["action"] = action.value
            reason = "policy_stop"
        else:
            meters = env.action_cost(action, normalized=False)
            normalized = env.action_cost(action, normalized=True)
            self._trace[-1].update(action=action.value, movement_cost_m=meters,
                                   movement_cost_normalized=normalized)
            self._total_m += meters
            self._total_normalized += normalized
            reward = -self.cost_weight * normalized
            env.step(action)
            self._trace.append(_trace_observation(env))
            reason = self._gate()
        record = None
        if reason is not None:
            terminal, record = self._finish(reason)
            reward += terminal
        info = dict(done=self._done, reward=reward, record=record)
        return None if self._done else env.state(), reward, self._done, info
