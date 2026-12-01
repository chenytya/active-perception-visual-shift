"""Deployable stopping rules for the R3 study (docs/r3_stopping.md).

Everything here reads only the fused posterior history of the current episode plus the fixed
camera geometry. No label, no unobserved view, no scene metadata.

- ``BeliefTracker`` recovers the per-view posteriors of an episode from consecutive mean-fused
  posteriors (``p_k = k·f_k − (k−1)·f_{k−1}``) and computes the observed-state signals.
- ``RiskModel`` is a logistic error-risk model (fitted once on training states; frozen afterwards).
- ``StopRule`` decides "stop now?" from the signals: ``entropy``, ``margin``, ``entropy_agreement``,
  ``risk`` or ``risk_cost``.
- ``RuledStopPolicy`` lets a rule own the stopping decision on top of a movement policy (family A).
- ``GatedStopPolicy`` accepts a frozen checkpoint's learned STOP only when a rule agrees (family B).
"""
from __future__ import annotations

import math

import numpy as np

from policy.actions import ACTIONS, Action
from simulation.camera_views import CameraViewPlanner, VIEW_IDS
from vision.uncertainty import predictive_entropy

STOP = ACTIONS.index(Action.STOP)
RULES = ("entropy", "margin", "entropy_agreement", "risk", "risk_cost")
FEATURES = ("entropy", "confidence", "margin", "agreement", "latest_agrees", "latest_view_entropy",
            "views_1", "views_2", "views_3")
_UNIT = np.array([CameraViewPlanner.view_position(view, (0.0, 0.0, 0.0), 1.0) for view in VIEW_IDS])
# Normalized travel between named views is scene independent: every scene places the camera on
# the same unit geometry scaled by its radius (checked against the frozen banks to 3e-7).
COST_TABLE = np.linalg.norm(_UNIT[:, None, :] - _UNIT[None, :, :], axis=-1)


def movement_cost(current_view: int, action: Action) -> float:
    """Normalized travel from the current view to the view an action selects."""
    if action == Action.STOP:
        return 0.0
    return float(COST_TABLE[current_view, VIEW_IDS.index(action.value)])


def signals_from_fused(fused_history: list[np.ndarray]) -> dict:
    """Observed-state signals from the fused posteriors of one episode (mean fusion)."""
    if not fused_history:
        raise ValueError("signals need at least one fused posterior")
    fused = [np.asarray(f, dtype=np.float64) for f in fused_history]
    per_view = [fused[0]]
    for k in range(1, len(fused)):
        row = (k + 1) * fused[k] - k * fused[k - 1]
        per_view.append(np.clip(row, 0.0, 1.0))
    latest = per_view[-1]
    latest = latest / latest.sum() if latest.sum() > 0 else np.full(6, 1 / 6)
    current = fused[-1]
    order = np.sort(current)[::-1]
    fused_argmax = int(np.argmax(current))
    agreement = float(np.mean([int(np.argmax(row)) == fused_argmax for row in per_view]))
    views = len(fused)
    return dict(views=views, entropy=float(predictive_entropy(current)), confidence=float(order[0]),
                margin=float(order[0] - order[1]), agreement=agreement,
                latest_agrees=bool(int(np.argmax(latest)) == fused_argmax),
                latest_view_entropy=float(predictive_entropy(latest)))


def feature_vector(signals: dict) -> np.ndarray:
    views = int(signals["views"])
    return np.array([signals["entropy"], signals["confidence"], signals["margin"], signals["agreement"],
                     float(signals["latest_agrees"]), signals["latest_view_entropy"],
                     float(views == 1), float(views == 2), float(views >= 3)], dtype=np.float64)


class BeliefTracker:
    """Per-episode memory of fused posteriors. A state with one observed view starts a new episode."""

    def __init__(self) -> None:
        self.fused: list[np.ndarray] = []

    def update(self, state) -> dict:
        if state.class_probabilities is None:
            raise ValueError("Stopping rules need the fused class probabilities in the policy state")
        observed = int(np.asarray(state.history_mask).sum())
        if observed == 1:
            self.fused = []
        if len(self.fused) != observed - 1:
            raise ValueError("Belief tracker saw states out of order")
        self.fused.append(np.asarray(state.class_probabilities, dtype=np.float64))
        return signals_from_fused(self.fused)


class RiskModel:
    """L2-regularized logistic regression on standardized ``FEATURES``; P(fused prediction is wrong)."""

    def __init__(self, weights, bias: float, mean, std, *, l2: float, features=FEATURES) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias, self.l2 = float(bias), float(l2)
        self.mean, self.std = np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
        self.features = tuple(features)
        if self.weights.shape != (len(self.features),) or self.mean.shape != self.weights.shape or self.std.shape != self.weights.shape:
            raise ValueError("Risk model shapes do not match its features")
        if not np.isfinite(self.weights).all() or not math.isfinite(self.bias) or (self.std <= 0).any():
            raise ValueError("Risk model parameters must be finite with positive scales")

    @classmethod
    def fit(cls, X, y, *, l2: float = 0.01, iterations: int = 50) -> "RiskModel":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(FEATURES) or len(y) != len(X) or not len(X):
            raise ValueError("fit needs an [n, features] matrix and n labels")
        if not (0 < y.mean() < 1):
            raise ValueError("fit needs both wrong and right states")
        mean, std = X.mean(axis=0), X.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        Z = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
        theta = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], l2 * len(X))
        reg[-1] = 0.0                                   # the bias is not penalized
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-Z @ theta))
            gradient = Z.T @ (p - y) + reg * theta
            hessian = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(len(theta))
            step = np.linalg.solve(hessian, gradient)
            theta -= step
            if np.abs(step).max() < 1e-10:
                break
        return cls(theta[:-1], theta[-1], mean, std, l2=l2)

    def predict(self, signals: dict) -> float:
        z = (feature_vector(signals) - self.mean) / self.std
        return float(1.0 / (1.0 + np.exp(-(z @ self.weights + self.bias))))

    def predict_matrix(self, X) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return 1.0 / (1.0 + np.exp(-(Z @ self.weights + self.bias)))

    def to_json(self) -> dict:
        return dict(kind="r3_logistic_risk_v1", features=list(self.features), weights=self.weights.tolist(),
                    bias=self.bias, mean=self.mean.tolist(), std=self.std.tolist(), l2=self.l2)

    @classmethod
    def from_json(cls, record: dict) -> "RiskModel":
        if record.get("kind") != "r3_logistic_risk_v1" or tuple(record["features"]) != FEATURES:
            raise ValueError("Unknown risk model record")
        return cls(record["weights"], record["bias"], record["mean"], record["std"], l2=record["l2"])


class StopRule:
    """A named stopping criterion with one threshold. ``risk`` rules need a ``RiskModel``."""

    def __init__(self, name: str, threshold: float, *, risk_model: RiskModel | None = None,
                 cost_weight: float = 0.02) -> None:
        if name not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if name.startswith("risk") and risk_model is None:
            raise ValueError(f"{name} needs a risk model")
        self.name, self.threshold, self.risk_model, self.cost_weight = name, float(threshold), risk_model, float(cost_weight)

    def risk(self, signals: dict) -> float:
        return self.risk_model.predict(signals) if self.risk_model is not None else math.nan

    def should_stop(self, signals: dict, next_cost: float = 0.0) -> bool:
        if self.name == "entropy":
            return signals["entropy"] <= self.threshold
        if self.name == "margin":
            return signals["margin"] >= self.threshold
        if self.name == "entropy_agreement":
            return signals["entropy"] <= self.threshold and signals["agreement"] >= 1.0
        if self.name == "risk":
            return self.risk(signals) <= self.threshold
        if self.name == "risk_cost":
            return self.risk(signals) <= self.threshold * self.cost_weight * next_cost
        raise AssertionError(self.name)

    def describe(self) -> dict:
        return dict(rule=self.name, threshold=self.threshold, cost_weight=self.cost_weight,
                    risk_model=None if self.risk_model is None else self.risk_model.to_json())


def _current_view(state) -> int:
    return int(np.argmax(np.asarray(state.current_view)))


class RuledStopPolicy:
    """Family A: a movement policy chooses views; the rule alone decides when to stop (from ``min_views`` on).

    Deploy it under a protocol whose automatic gate is disabled, so that every non-budget stop is
    the rule's. ``decisions`` records each stop decision for diagnostics.
    """

    def __init__(self, mover, rule: StopRule, *, min_views: int = 2) -> None:
        if type(min_views) is not int or min_views < 1:
            raise ValueError("min_views must be a positive integer")
        self.mover, self.rule, self.min_views = mover, rule, min_views
        self.tracker = BeliefTracker()
        self.decisions: list[dict] = []

    def select(self, state) -> Action:
        signals = self.tracker.update(state)
        legal = np.asarray(state.legal_action_mask, dtype=bool)
        if not legal[:-1].any():
            return Action.STOP
        move = self.mover.select(state)
        if move == Action.STOP:
            return Action.STOP
        stop = (signals["views"] >= self.min_views and legal[STOP]
                and self.rule.should_stop(signals, movement_cost(_current_view(state), move)))
        self.decisions.append(dict(signals, stop=bool(stop), risk=self.rule.risk(signals)))
        return Action.STOP if stop else move


class GatedStopPolicy:
    """Family B: a frozen logits policy whose learned STOP is accepted only if the gate agrees.

    ``gate`` None accepts every learned STOP (the benchmark behaviour); ``gate == "never"`` masks it
    (the E1 reference). When the gate refuses, the policy's best legal camera movement is taken.
    """

    def __init__(self, inner, gate: StopRule | str | None) -> None:
        if gate is not None and gate != "never" and not isinstance(gate, StopRule):
            raise ValueError("gate must be None, 'never' or a StopRule")
        self.inner, self.gate = inner, gate
        self.tracker = BeliefTracker()
        self.decisions: list[dict] = []

    def select(self, state) -> Action:
        signals = self.tracker.update(state)
        logits = np.array(self.inner.logits(state), dtype=np.float64)
        legal = np.asarray(state.legal_action_mask, dtype=bool)
        logits[~legal] = -np.inf
        choice = int(np.argmax(logits))
        if choice != STOP or not legal[:-1].any():
            return ACTIONS[choice]
        best_move = int(np.argmax(logits[:-1]))
        if self.gate is None:
            accepted = True
        elif self.gate == "never":
            accepted = False
        else:
            accepted = self.gate.should_stop(signals, movement_cost(_current_view(state), ACTIONS[best_move]))
        risk = self.gate.risk(signals) if isinstance(self.gate, StopRule) else math.nan
        self.decisions.append(dict(signals, learned_stop=True, accepted=bool(accepted), risk=risk))
        return Action.STOP if accepted else ACTIONS[best_move]
