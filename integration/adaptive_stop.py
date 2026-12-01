"""R2 Phase 3 stage 3B: endpoint feasibility mask and adaptive stopping around the frozen view selectors.

Nothing here trains or changes a model. The frozen recognizer, mean fusion, the four-view budget and the
frozen view selectors are used as they are; this module only decides which actions are offered to a
selector and when an episode stops.

* ``feasibility_mask`` removes views without a certified collision-free configuration from the legal
  actions before a selector is asked. STOP is left as the protocol set it.
* ``StopConfig`` names one stopping mechanism: the original entropy stop, a margin stop, the R3 risk-cost
  stop with robot seconds as cost, and for Full BC what happens to its learned STOP (accept, margin gate,
  mask).
* ``decide_before_move`` and ``risk_cost_stop`` are the whole decision logic. The closed-loop worker and
  the offline replay of logged rollouts both call them, so the two cannot drift apart.
* ``AdaptiveStopWorker`` is the closed-loop worker (frozen recognizer in, action or termination out).

Stopping signals and the risk model are R3's (``policy.stop_rules``), unchanged.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from policy.actions import ACTIONS, Action
from policy.inference import PolicyState
from policy.offline import FixedSequencePolicy, RandomPolicy
from policy.stop_rules import RiskModel, StopRule, signals_from_fused
from simulation.camera_views import VIEW_IDS
from vision.uncertainty import predictive_entropy

STOP = ACTIONS.index(Action.STOP)
MOVERS = ("bc_full", "ppo_bc_nostop", "fixed_sequence", "random")
EXTERNAL_RULES = ("none", "entropy", "margin", "risk_cost")
LEARNED_STOP_MODES = ("accept", "gate", "mask")
# Termination reasons. The first three are the stage-2 ones.
BUDGET, ENTROPY_STOP, POLICY_STOP = "budget_exhausted", "confidence_threshold", "policy_stop"
MARGIN_STOP, RISK_COST_STOP, NO_FEASIBLE_VIEW = "margin_stop", "risk_cost_stop", "no_feasible_view"
EXTERNAL_REASONS = {"entropy": ENTROPY_STOP, "margin": MARGIN_STOP, "risk_cost": RISK_COST_STOP}


def feasibility_mask(protocol_legal, feasible_views) -> np.ndarray:
    """Legal actions of the protocol (unvisited, budget left) minus views that cannot be reached.

    ``feasible_views`` is the set of view names with a certified configuration in this scene
    (``ShiftRobotViewEnvironment.q_views``). STOP keeps the protocol's value.
    """
    legal = np.asarray(protocol_legal, dtype=bool).copy()
    if legal.shape != (len(ACTIONS),):
        raise ValueError("legal mask must follow the shared action ordering")
    unknown = set(feasible_views) - set(VIEW_IDS)
    if unknown:
        raise ValueError(f"Unknown views: {sorted(unknown)}")
    for index, action in enumerate(ACTIONS):
        if action != Action.STOP and action.value not in feasible_views:
            legal[index] = False
    return legal


@dataclass(frozen=True)
class StopConfig:
    """One stopping mechanism around one frozen view selector.

    ``external_rule`` stops the episode from outside the selector once ``min_views`` views are fused:
    ``entropy`` (entropy <= threshold, the frozen rule), ``margin`` (top-1 minus top-2 fused probability
    >= threshold) or ``risk_cost`` (R3 risk <= threshold x planned seconds of the proposed move).
    ``learned_stop`` applies to a selector that can output STOP (Full BC): ``accept`` it, ``gate`` it by
    ``gate_margin``, or ``mask`` it (move-only use of the same checkpoint).
    """

    mover: str
    external_rule: str = "entropy"
    threshold: float = 0.7000000000000001
    min_views: int = 2
    learned_stop: str = "accept"
    gate_margin: float | None = None
    max_views: int = 4

    def __post_init__(self) -> None:
        if self.mover not in MOVERS:
            raise ValueError(f"mover must be one of {MOVERS}")
        if self.external_rule not in EXTERNAL_RULES:
            raise ValueError(f"external_rule must be one of {EXTERNAL_RULES}")
        if self.learned_stop not in LEARNED_STOP_MODES:
            raise ValueError(f"learned_stop must be one of {LEARNED_STOP_MODES}")
        if type(self.max_views) is not int or self.max_views < 1:
            raise ValueError("max_views must be a positive integer")
        if type(self.min_views) is not int or not 1 <= self.min_views <= self.max_views:
            raise ValueError("min_views must be an integer from 1 to max_views")
        if self.external_rule != "none" and (not math.isfinite(self.threshold) or self.threshold < 0):
            raise ValueError("threshold must be finite and nonnegative")
        if self.learned_stop == "gate":
            if self.gate_margin is None or not 0 <= self.gate_margin <= 1:
                raise ValueError("a margin gate needs gate_margin in [0, 1]")
        if self.mover != "bc_full" and self.learned_stop != "accept":
            raise ValueError("only bc_full has a learned STOP to gate or mask")

    @classmethod
    def from_dict(cls, record: dict) -> "StopConfig":
        return cls(**{k: v for k, v in record.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


def decide_before_move(config: StopConfig, *, views: int, signals: dict, has_legal_move: bool,
                       learned_stop_proposed: bool) -> tuple[str | None, dict]:
    """Termination reason decided without knowing the cost of the next move, or None to go on.

    Order, as in the frozen worker: budget, external entropy or margin stop, no feasible view, learned
    STOP (accepted, or refused by the gate). ``events`` records what happened for the diagnostics.
    """
    events = {"external_stop": False, "learned_stop_proposed": False, "learned_stop_accepted": None}
    if views >= config.max_views:
        return BUDGET, events
    if views >= config.min_views:
        if config.external_rule == "entropy" and signals["entropy"] <= config.threshold:
            events["external_stop"] = True
            return ENTROPY_STOP, events
        if config.external_rule == "margin" and signals["margin"] >= config.threshold:
            events["external_stop"] = True
            return MARGIN_STOP, events
    if not has_legal_move:
        return NO_FEASIBLE_VIEW, events
    events["learned_stop_proposed"] = bool(learned_stop_proposed)     # what the checkpoint proposed, whatever is done with it
    if learned_stop_proposed and config.learned_stop != "mask":
        accepted = config.learned_stop == "accept" or signals["margin"] >= config.gate_margin
        events["learned_stop_accepted"] = bool(accepted)
        if accepted:
            return POLICY_STOP, events
    return None, events


def risk_cost_stop(config: StopConfig, *, views: int, risk: float, planned_time_s: float | None) -> bool:
    """R3's risk-cost rule with robot seconds as the cost: stop when risk <= threshold x planned time.

    ``StopRule("risk_cost")`` tests ``risk <= threshold * cost_weight * next_cost``; here the cost weight
    is 1 and ``next_cost`` is the planned duration of the proposed move in seconds, so ``threshold`` is
    in error probability per second. Without a plan (the planner found none) the rule cannot price the
    move and does not stop; the move is then attempted and fails under the unchanged protocol.
    """
    if config.external_rule != "risk_cost" or views < config.min_views or planned_time_s is None:
        return False
    if not math.isfinite(risk) or not math.isfinite(planned_time_s) or planned_time_s < 0:
        raise ValueError("risk-cost stop needs a finite risk and a nonnegative planned time")
    return bool(risk <= config.threshold * 1.0 * planned_time_s)


def _json_logits(values) -> list:
    return [None if not math.isfinite(v) else float(v) for v in np.asarray(values, dtype=np.float64)]


class AdaptiveStopWorker:
    """Closed-loop decision worker: frozen recognizer and selectors, configurable stopping.

    ``observe`` fuses one more image and returns either a termination reason, an action, or (risk-cost
    rule only) ``needs_planned_time`` with the proposed view; ``resolve`` then takes the planned
    duration of that move and returns the final decision. Only the observed image, the camera state and
    the legal masks enter; no label and no unobserved view.
    """

    def __init__(self, recognizer, movers: dict, risk_model: RiskModel | None = None) -> None:
        self.recognizer, self.movers, self.risk_model = recognizer, dict(movers), risk_model
        self.config: StopConfig | None = None
        self.mover = None
        self.reset()

    def reset(self) -> None:
        self.single: list[np.ndarray] = []
        self.fused: list[np.ndarray] = []
        self.pending: dict | None = None

    def configure(self, config: StopConfig, random_seed: int | None = None) -> None:
        if config.mover == "random":
            if random_seed is None:
                raise ValueError("the random selector needs its scene seed")
            self.mover = RandomPolicy(int(random_seed))
        else:
            self.mover = self.movers[config.mover]
        if config.external_rule == "risk_cost" and self.risk_model is None:
            raise ValueError("risk_cost needs the risk model")
        self.config = config
        self.reset()

    # ------------------------------------------------------------------ selection under a mask
    def _logits(self, state: PolicyState) -> np.ndarray:
        return np.asarray(self.mover.logits(state), dtype=np.float64)

    def _propose(self, state: PolicyState, protocol_legal: np.ndarray) -> dict:
        """The selector's choice among the feasible legal moves, and what it would have chosen without the mask."""
        legal = np.asarray(state.legal_action_mask, dtype=bool)
        config = self.config
        if config.mover in ("bc_full", "ppo_bc_nostop"):
            logits = self._logits(state)                      # the checkpoint's own masked logits
            if np.isfinite(logits[~legal]).any():
                raise ValueError("the selector returned a finite logit for a masked action")
            choice = int(np.argmax(logits))
            move = int(np.argmax(logits[:-1]))
            if not legal[move]:
                raise ValueError("no legal movement although one was expected")
            unmasked_state = PolicyState(state.visual_embedding, state.uncertainty, state.current_view, state.history_mask,
                                         np.asarray(protocol_legal, dtype=bool), state.class_probabilities)
            unmasked = self._logits(unmasked_state)
            return {"move": ACTIONS[move], "learned_stop_proposed": choice == STOP, "logits": _json_logits(logits),
                    "unmasked_move": ACTIONS[int(np.argmax(unmasked[:-1]))].value}
        if config.mover == "fixed_sequence":
            order = self.mover.order if isinstance(self.mover, FixedSequencePolicy) else FixedSequencePolicy.DEFAULT_ORDER
            unmasked = next((a.value for a in order if protocol_legal[ACTIONS.index(a)]), None)
            move = self.mover.select(state)                   # first feasible legal view of the fixed order
            return {"move": move, "learned_stop_proposed": False, "logits": None, "unmasked_move": unmasked}
        move = self.mover.select(state)                       # random: uniform over the feasible legal moves
        return {"move": move, "learned_stop_proposed": False, "logits": None, "unmasked_move": None}

    # ------------------------------------------------------------------ protocol
    def observe(self, rgb, *, current_view, history_mask, legal_action_mask, protocol_legal_action_mask) -> dict:
        if self.config is None:
            raise ValueError("configure the worker first")
        if self.pending is not None:
            raise ValueError("a risk-cost decision is waiting for its planned time")
        output = self.recognizer.predict(rgb)
        p = np.asarray(output.class_probabilities, dtype=np.float64)
        if p.shape != (6,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
            raise ValueError("Recognizer must return six finite probabilities")
        self.single.append(p.copy())
        fused = np.mean(self.single, axis=0)
        self.fused.append(fused)
        signals = signals_from_fused(self.fused)
        risk = self.risk_model.predict(signals) if self.risk_model is not None else None
        legal = np.asarray(legal_action_mask, dtype=bool)
        protocol_legal = np.asarray(protocol_legal_action_mask, dtype=bool)
        if legal.shape != (len(ACTIONS),) or protocol_legal.shape != legal.shape or (legal & ~protocol_legal).any():
            raise ValueError("the feasible mask must be a subset of the protocol's legal actions")
        views = len(self.single)
        has_move = bool(legal[:-1].any())
        proposal = {"move": None, "learned_stop_proposed": False, "logits": None, "unmasked_move": None}
        # Budget, an external entropy or margin stop and "no feasible view" end the episode before the
        # selector is asked, as in the frozen worker.
        reason, events = decide_before_move(self.config, views=views, signals=signals, has_legal_move=has_move,
                                            learned_stop_proposed=False)
        if reason is None:
            state = PolicyState(np.asarray(output.visual_embedding), float(predictive_entropy(fused)),
                                np.asarray(current_view, dtype=np.float32), np.asarray(history_mask, dtype=np.float32),
                                legal, fused.astype(np.float32))
            proposal = self._propose(state, protocol_legal)
            reason, events = decide_before_move(self.config, views=views, signals=signals, has_legal_move=has_move,
                                                learned_stop_proposed=proposal["learned_stop_proposed"])
        move = proposal["move"]
        masked = [a.value for i, a in enumerate(ACTIONS[:-1]) if protocol_legal[i] and not legal[i]]
        result = {
            "probabilities": fused.tolist(), "single_probabilities": p.tolist(), "prediction": int(np.argmax(fused)),
            "entropy": float(signals["entropy"]), "margin": float(signals["margin"]), "confidence": float(signals["confidence"]),
            "agreement": float(signals["agreement"]), "latest_agrees": bool(signals["latest_agrees"]),
            "latest_view_entropy": float(signals["latest_view_entropy"]), "risk": None if risk is None else float(risk),
            "num_views": views, "legal_action_mask": legal.tolist(), "masked_infeasible_views": masked,
            "proposed_move": None if move is None else move.value, "unmasked_move": proposal["unmasked_move"],
            "mask_changed_choice": bool(move is not None and proposal["unmasked_move"] is not None
                                        and proposal["unmasked_move"] != move.value),
            "policy_logits": proposal["logits"], **events, "planned_time_s": None,
            "action": None, "termination_reason": reason, "needs_planned_time": False}
        if reason is None:
            if self.config.external_rule == "risk_cost" and views >= self.config.min_views:
                result["needs_planned_time"] = True
                self.pending = result
                return dict(result)
            result["action"] = move.value
        return result

    def resolve(self, planned_time_s: float | None) -> dict:
        """Finish a risk-cost decision with the planned duration of the proposed move (None: no plan found)."""
        if self.pending is None:
            raise ValueError("no decision is waiting for a planned time")
        result, self.pending = self.pending, None
        stop = risk_cost_stop(self.config, views=result["num_views"], risk=result["risk"], planned_time_s=planned_time_s)
        result.update(needs_planned_time=False, planned_time_s=planned_time_s, external_stop=bool(stop))
        if stop:
            result["termination_reason"] = RISK_COST_STOP
        else:
            result["action"] = result["proposed_move"]
        return result


# --------------------------------------------------------------------------- offline replay of a logged rollout

def replay_prefix(steps: list[dict], config: StopConfig, risk_model: RiskModel | None = None) -> dict:
    """Where ``config`` would have ended a logged move-only rollout of the same selector, and at what cost.

    ``steps`` are the logged steps of a rollout in which the selector moved until the budget (or until
    no feasible view was left, or a move failed) and nothing stopped it earlier. A stopping mechanism
    that only decides *when* to stop sees exactly the same states up to its stop, so its episode is a
    prefix of that rollout: same images, same fused beliefs, same moves. Each step needs the fused
    ``probabilities``, ``learned_stop_proposed``, the feasible ``legal_action_mask``,
    and the executed ``move`` record with its planned duration.

    Returns the index of the last step, the termination reason, the moves that were executed before it
    and whether the episode ended in the rollout's motion failure.
    """
    fused, events_log = [], []
    for index, step in enumerate(steps):
        fused.append(np.asarray(step["probabilities"], dtype=np.float64))
        signals = signals_from_fused(fused)
        views = index + 1
        has_move = bool(np.asarray(step["legal_action_mask"], dtype=bool)[:-1].any())
        reason, events = decide_before_move(config, views=views, signals=signals, has_legal_move=has_move,
                                            learned_stop_proposed=bool(step.get("learned_stop_proposed")))
        move = step.get("move")
        planned = None if not move or "planned_duration_s" not in move else float(move["planned_duration_s"])
        risk = None
        if reason is None and config.external_rule == "risk_cost":
            if risk_model is None:
                raise ValueError("risk_cost needs the risk model")
            risk = risk_model.predict(signals)
            if risk_cost_stop(config, views=views, risk=risk, planned_time_s=planned):
                reason, events = RISK_COST_STOP, {**events, "external_stop": True}
        events_log.append({**events, "views": views, "entropy": signals["entropy"], "margin": signals["margin"], "risk": risk,
                           "planned_time_s": planned})
        if reason is not None:
            return {"last_step": index, "termination_reason": reason, "motion_failure": False, "events": events_log}
        if move is None:
            raise ValueError("the rollout ends before this stopping mechanism stops; it is not a move-only rollout of the budget")
        if not move.get("success", False):
            return {"last_step": index, "termination_reason": "motion_failure", "motion_failure": True, "events": events_log}
    raise ValueError("the rollout ends before this stopping mechanism stops")
