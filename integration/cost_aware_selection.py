"""R2 Phase 3 stage 3C: robot-time-aware choice of the next view around the frozen selectors.

Nothing here trains or changes a model. A selector proposes where to look; the stage-3B risk-cost rule,
unchanged, decides when to stop. This module adds only:

* ``rerank``: among the feasible unvisited views, the frozen policy logit minus ``weight`` x planned seconds.
* ``cheapest``: the feasible unvisited view with the shortest planned move (a non-learning baseline).
* ``SelectionConfig``: one selector, one reranking weight, the frozen STOP parameters.
* ``CostAwareWorker``: the closed-loop worker. With weight 0 it calls the stage-3B worker and nothing else,
  so a zero-weight method is the stage-3B method.

A policy logit is a preference of the frozen policy, not a calibrated prediction of recognition gain; the
reranked score is a heuristic and is reported as such.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from integration.adaptive_stop import AdaptiveStopWorker, StopConfig, risk_cost_stop
from policy.actions import ACTIONS, Action
from policy.offline import FixedSequencePolicy

MOVES = ACTIONS[:-1]
SELECTORS = ("fixed_sequence", "bc_move_only", "robot_cost_bc", "ppo_bc_nostop", "ppo_robot_cost", "cheapest_feasible")
# The stage-3B selector slot each selector uses. A BC checkpoint runs in the ``bc_full`` slot with its learned
# STOP masked; a PPO checkpoint in the ``ppo_bc_nostop`` slot.
SLOT = {"fixed_sequence": "fixed_sequence", "bc_move_only": "bc_full", "robot_cost_bc": "bc_full",
        "ppo_bc_nostop": "ppo_bc_nostop", "ppo_robot_cost": "ppo_bc_nostop", "cheapest_feasible": "fixed_sequence"}
RERANKABLE = ("bc_move_only", "robot_cost_bc", "ppo_bc_nostop", "ppo_robot_cost")


@dataclass(frozen=True)
class SelectionConfig:
    selector: str
    move_weight: float = 0.0        # lambda_move, per second; 0 = the frozen selector as it is
    stop_rate: float = 0.10         # lambda_stop, per second (frozen in stage 3B)
    min_views: int = 2
    max_views: int = 4

    def __post_init__(self) -> None:
        if self.selector not in SELECTORS:
            raise ValueError(f"selector must be one of {SELECTORS}")
        if not math.isfinite(self.move_weight) or self.move_weight < 0:
            raise ValueError("move_weight must be finite and nonnegative")
        if self.move_weight > 0 and self.selector not in RERANKABLE:
            raise ValueError("only a learned selector has logits to rerank")
        self.stop_config()          # validates the STOP parameters

    @property
    def plans_all_candidates(self) -> bool:
        return self.move_weight > 0 or self.selector == "cheapest_feasible"

    def stop_config(self) -> StopConfig:
        slot = SLOT[self.selector]
        return StopConfig(mover=slot, external_rule="risk_cost", threshold=float(self.stop_rate), min_views=self.min_views,
                          learned_stop="mask" if slot == "bc_full" else "accept", max_views=self.max_views)

    @classmethod
    def from_dict(cls, record: dict) -> "SelectionConfig":
        return cls(**{k: v for k, v in record.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


def _costs_array(legal: np.ndarray, costs: dict) -> np.ndarray | None:
    """Planned seconds per movement action (NaN where not a candidate), or None if a candidate has no estimate."""
    out = np.full(len(MOVES), np.nan)
    for index, action in enumerate(MOVES):
        if not legal[index]:
            continue
        value = costs.get(action.value)
        if value is None or not math.isfinite(float(value)) or float(value) < 0:
            return None
        out[index] = float(value)
    return out


def rerank(logits, legal, costs: dict, weight: float) -> dict:
    """argmax over the feasible unvisited views of ``logit - weight x planned seconds``.

    ``logits`` follow the shared action order (STOP last, ignored); ``legal`` is the feasibility mask;
    ``costs`` maps view name to planned seconds (None: no plan). Ties go to the first action in the shared
    order, as ``numpy.argmax`` does for the frozen selector, so weight 0 returns the frozen choice. If any
    candidate lacks an estimate the frozen choice is returned and ``fallback`` is set.
    """
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    z = np.asarray([-math.inf if v is None else v for v in logits], dtype=np.float64)[: len(MOVES)]
    legal = np.asarray(legal, dtype=bool)[: len(MOVES)]
    if not legal.any():
        raise ValueError("no feasible movement to rank")
    if np.isfinite(z[~legal]).any() or not np.isfinite(z[legal]).all():
        raise ValueError("logits must be finite exactly on the feasible movements")
    original = int(np.argmax(z))
    seconds = _costs_array(legal, costs)
    if seconds is None:
        return {"move": MOVES[original], "original_move": MOVES[original], "scores": None, "fallback": True}
    scores = np.where(legal, z - weight * np.nan_to_num(seconds), -math.inf)
    return {"move": MOVES[int(np.argmax(scores))], "original_move": MOVES[original],
            "scores": [None if not math.isfinite(s) else float(s) for s in scores], "fallback": False}


def cheapest(legal, costs: dict, fallback_move: Action) -> dict:
    """The feasible unvisited view with the shortest planned move; ties go to the first in the shared order."""
    legal = np.asarray(legal, dtype=bool)[: len(MOVES)]
    if not legal.any():
        raise ValueError("no feasible movement to rank")
    seconds = _costs_array(legal, costs)
    if seconds is None:
        return {"move": fallback_move, "original_move": fallback_move, "scores": None, "fallback": True}
    scores = np.where(legal, -np.nan_to_num(seconds), -math.inf)
    return {"move": MOVES[int(np.argmax(scores))], "original_move": fallback_move,
            "scores": [None if not math.isfinite(s) else float(s) for s in scores], "fallback": False}


class CostAwareWorker:
    """Closed-loop worker of stage 3C.

    One stage-3B ``AdaptiveStopWorker`` per selector (they share the recognizer). ``observe`` returns a
    termination, an action, ``needs_planned_time`` (stage-3B protocol: the planned seconds of the proposed
    move) or ``needs_candidate_costs`` (the planned seconds of every feasible candidate); the driver answers
    with ``resolve`` or ``resolve_costs``.
    """

    def __init__(self, recognizer, policies: dict, risk_model) -> None:
        self.engines = {}
        for name in SELECTORS:
            slot = SLOT[name]
            if slot == "fixed_sequence":
                movers = {"fixed_sequence": FixedSequencePolicy()}
            elif name in policies:
                movers = {slot: policies[name]}
            else:
                continue                      # a checkpoint that does not exist is not replaced by another
            self.engines[name] = AdaptiveStopWorker(recognizer, movers, risk_model)
        self.config: SelectionConfig | None = None
        self.engine: AdaptiveStopWorker | None = None
        self.waiting: dict | None = None

    def configure(self, config: SelectionConfig) -> None:
        if config.selector not in self.engines:
            raise ValueError(f"no checkpoint is loaded for {config.selector}")
        self.config, self.engine, self.waiting = config, self.engines[config.selector], None
        self.engine.configure(config.stop_config())

    def observe(self, rgb, **state) -> dict:
        if self.config is None:
            raise ValueError("configure the worker first")
        if self.waiting is not None:
            raise ValueError("a decision is waiting for its candidate costs")
        result = self.engine.observe(rgb, **state)
        extra = {"needs_candidate_costs": False, "candidates": None, "candidate_costs": None, "rerank_scores": None,
                 "original_move": result["proposed_move"], "original_planned_time_s": None, "original_stop": None,
                 "action_changed": False, "stop_changed": None, "cost_fallback": False, "move_weight": self.config.move_weight}
        result.update(extra)
        self.extra = extra
        if result["termination_reason"] is not None or not self.config.plans_all_candidates:
            return result                     # zero weight: the stage-3B decision, untouched
        legal = np.asarray(result["legal_action_mask"], dtype=bool)
        result.update(needs_candidate_costs=True, needs_planned_time=False,
                      candidates=[a.value for i, a in enumerate(MOVES) if legal[i]])
        self.waiting = result
        return dict(result)

    def resolve(self, planned_time_s: float | None) -> dict:
        result = self.engine.resolve(planned_time_s)
        result.update(self.extra)             # the stage-3B decision plus the stage-3C log fields
        result.update(original_planned_time_s=planned_time_s, original_stop=bool(result["external_stop"]))
        return result

    def resolve_costs(self, costs: dict) -> dict:
        """Choose among the candidates with their planned seconds, then apply the frozen STOP rule to the choice."""
        if self.waiting is None:
            raise ValueError("no decision is waiting for candidate costs")
        result, self.waiting = self.waiting, None
        config, legal = self.config, np.asarray(result["legal_action_mask"], dtype=bool)
        if set(costs) != set(result["candidates"]):
            raise ValueError("costs must be given for exactly the candidates")
        original = Action(result["original_move"])
        if config.selector == "cheapest_feasible":
            choice = cheapest(legal, costs, original)
        else:
            choice = rerank(result["policy_logits"], legal, costs, config.move_weight)
            if choice["original_move"] != original:
                raise RuntimeError("the reranker and the frozen selector disagree at zero penalty")
        move = choice["move"]
        stop_config, views, risk = config.stop_config(), result["num_views"], result["risk"]
        planned, planned_original = costs.get(move.value), costs.get(original.value)
        stop = risk_cost_stop(stop_config, views=views, risk=risk, planned_time_s=planned)
        stop_original = risk_cost_stop(stop_config, views=views, risk=risk, planned_time_s=planned_original)
        eligible = views >= config.min_views
        result.update(needs_candidate_costs=False, candidate_costs={k: costs[k] for k in result["candidates"]},
                      rerank_scores=choice["scores"], cost_fallback=bool(choice["fallback"]), proposed_move=move.value,
                      action_changed=bool(move != original), planned_time_s=planned if eligible else None,
                      original_planned_time_s=planned_original,
                      # Before min_views the STOP rule is not eligible: the comparison is not defined.
                      original_stop=bool(stop_original) if eligible and planned_original is not None else None,
                      stop_changed=bool(stop != stop_original) if eligible and planned is not None and planned_original is not None else None,
                      external_stop=bool(stop))
        engine = self.engine
        if engine.pending is not None:        # eligible for STOP: finish the stage-3B decision with the chosen move
            engine.pending = None
        if stop:
            result["termination_reason"] = "risk_cost_stop"
        else:
            result["action"] = move.value
        return result
