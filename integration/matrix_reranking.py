"""R2 Phase 3 stage 3D: the stage-3C reranking with a table lookup as its ranking cost.

Stage 3C ranks the feasible unvisited views by ``logit - weight x planned seconds`` and gets the seconds by
planning the move to every candidate. Here the seconds used for *ranking* come from the stage-3C
training-object matrix (mean planned duration per directed view pair); nothing else changes:

* same frozen logits, same candidate order, same feasibility mask, same ``rerank`` function;
* a matrix entry is an estimate, not a plan: the selected view is planned by the unchanged planner, the
  risk-cost STOP uses that planned duration, and the move is executed with the unchanged checks;
* a candidate without a valid matrix entry makes ``rerank`` fall back to the frozen selector's choice for that
  decision (the stage-3C fallback); no duration is invented.

``FinalConfig`` names one stage-3D method; ``FinalWorker`` is the closed-loop worker. With the online ranking
cost it is the stage-3C worker, and with the entropy STOP it is the stage-3B worker, both untouched.
"""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from integration.adaptive_stop import StopConfig
from integration.cost_aware_selection import MOVES, RERANKABLE, SLOT, CostAwareWorker, SelectionConfig, rerank
from simulation.camera_views import VIEW_IDS

RANK_COSTS = ("online_plan", "matrix")
STOP_RULES = ("risk_cost", "entropy")
MATRIX_COLUMN = "training_objects_mean_planned_s"
MAX_PLAUSIBLE_SECONDS = 60.0        # a unit check: planned moves of this arm take 0.7 to 4.7 s


def load_cost_matrix(path, column: str = MATRIX_COLUMN, require_complete: bool = True) -> dict:
    """``{(source, target): seconds}`` from the stage-3C matrix table.

    Refuses unknown views, self pairs, duplicates and values that are not finite positive seconds. With
    ``require_complete`` all 30 directed pairs must be present; otherwise a missing pair simply has no
    estimate and the reranker falls back to the frozen selector at that decision.
    """
    matrix: dict = {}
    with open(Path(path), encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"source", "target", column} <= set(reader.fieldnames or ()):
            raise ValueError(f"the matrix table needs the columns source, target and {column}")
        for row in reader:
            pair = (row["source"], row["target"])
            if pair[0] not in VIEW_IDS or pair[1] not in VIEW_IDS or pair[0] == pair[1]:
                raise ValueError(f"not a directed pair of distinct views: {pair}")
            if pair in matrix:
                raise ValueError(f"duplicate matrix entry: {pair}")
            try:
                seconds = float(row[column])
            except (TypeError, ValueError):
                raise ValueError(f"matrix entry {pair} is not a number") from None
            if not math.isfinite(seconds) or not 0 < seconds <= MAX_PLAUSIBLE_SECONDS:
                raise ValueError(f"matrix entry {pair} is not a plausible duration in seconds: {seconds}")
            matrix[pair] = seconds
    expected = len(VIEW_IDS) * (len(VIEW_IDS) - 1)
    if require_complete and len(matrix) != expected:
        raise ValueError(f"the matrix has {len(matrix)} of {expected} directed pairs")
    return matrix


def current_view_id(current_view) -> str:
    """The view name from the one-hot ``CameraViewPlanner.current_view`` (shared view order)."""
    one_hot = np.asarray(current_view, dtype=np.float64)
    if one_hot.shape != (len(VIEW_IDS),) or sorted(one_hot.tolist()) != [0.0] * (len(VIEW_IDS) - 1) + [1.0]:
        raise ValueError("current_view must be a one-hot vector over the shared view order")
    return VIEW_IDS[int(np.argmax(one_hot))]


def matrix_costs(matrix: dict, source: str, legal) -> dict:
    """Matrix seconds from ``source`` to every feasible unvisited view (None: no entry)."""
    legal = np.asarray(legal, dtype=bool)[: len(MOVES)]
    return {action.value: matrix.get((source, action.value)) for index, action in enumerate(MOVES) if legal[index]}


@dataclass(frozen=True)
class FinalConfig:
    selector: str
    move_weight: float = 0.0                       # lambda_move, per second
    rank_cost: str = "online_plan"                 # where the seconds used for ranking come from
    stop_rule: str = "risk_cost"
    stop_rate: float = 0.10                        # risk-cost STOP, per planned second (frozen in stage 3B)
    entropy_threshold: float = 0.7000000000000001  # entropy STOP (the frozen stage-2 rule)
    min_views: int = 2
    max_views: int = 4

    def __post_init__(self) -> None:
        if self.rank_cost not in RANK_COSTS:
            raise ValueError(f"rank_cost must be one of {RANK_COSTS}")
        if self.stop_rule not in STOP_RULES:
            raise ValueError(f"stop_rule must be one of {STOP_RULES}")
        if self.stop_rule == "entropy" and self.move_weight != 0:
            raise ValueError("reranking is defined with the risk-cost STOP only")
        if self.rank_cost == "matrix" and (self.move_weight <= 0 or self.selector not in RERANKABLE):
            raise ValueError("the matrix ranks the candidates of a learned selector with a positive weight")
        self.selection_config()                    # validates selector, weight and the STOP parameters
        self.stop_config()

    @property
    def uses_matrix(self) -> bool:
        return self.rank_cost == "matrix"

    def selection_config(self) -> SelectionConfig:
        """The stage-3C configuration the worker runs. Matrix ranking is applied on top of the zero-weight
        (stage-3B) decision, so the stage-3C worker never plans the candidates."""
        weight = 0.0 if self.uses_matrix or self.stop_rule == "entropy" else self.move_weight
        return SelectionConfig(selector=self.selector, move_weight=weight, stop_rate=self.stop_rate,
                               min_views=self.min_views, max_views=self.max_views)

    def stop_config(self) -> StopConfig:
        if self.stop_rule == "risk_cost":
            return self.selection_config().stop_config()
        if SLOT[self.selector] == "bc_full":
            raise ValueError("the entropy control of this stage is defined for selectors without a learned STOP")
        return StopConfig(mover=SLOT[self.selector], external_rule="entropy", threshold=float(self.entropy_threshold),
                          min_views=self.min_views, max_views=self.max_views)

    @classmethod
    def from_dict(cls, record: dict) -> "FinalConfig":
        return cls(**{k: v for k, v in record.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


class FinalWorker(CostAwareWorker):
    """Stage-3C worker plus two things: the entropy STOP control and matrix ranking."""

    def __init__(self, recognizer, policies: dict, risk_model, matrix: dict | None = None) -> None:
        super().__init__(recognizer, policies, risk_model)
        self.matrix = matrix
        self.final: FinalConfig | None = None

    def configure(self, config: FinalConfig) -> None:
        if config.uses_matrix and not self.matrix:
            raise ValueError("no cost matrix is loaded")
        super().configure(config.selection_config())
        if config.stop_rule == "entropy":
            self.engine.configure(config.stop_config())       # the stage-3B worker with its entropy rule
        self.final = config

    def _log_fields(self) -> dict:
        return {"rank_cost": self.final.rank_cost, "stop_rule": self.final.stop_rule, "rank_costs": None}

    def observe(self, rgb, **state) -> dict:
        if self.final is None:
            raise ValueError("configure the worker first")
        result = super().observe(rgb, **state)
        fields = self._log_fields()
        if self.final.uses_matrix and result["termination_reason"] is None:
            legal = np.asarray(result["legal_action_mask"], dtype=bool)
            costs = matrix_costs(self.matrix, current_view_id(state["current_view"]), legal)
            choice = rerank(result["policy_logits"], legal, costs, self.final.move_weight)
            original, move = result["proposed_move"], choice["move"]
            if choice["original_move"].value != original:
                raise RuntimeError("the reranker and the frozen selector disagree at zero penalty")
            fields.update(rank_costs=costs, rerank_scores=choice["scores"], cost_fallback=bool(choice["fallback"]),
                          proposed_move=move.value, original_move=original, action_changed=bool(move.value != original),
                          move_weight=self.final.move_weight)
            if result["needs_planned_time"]:
                # STOP is eligible: the stage-3B decision is finished by ``resolve`` with the planned duration of
                # the view chosen here, which the driver plans with the real planner.
                self.engine.pending["proposed_move"] = move.value
            else:
                result["action"] = move.value
        result.update(fields)
        self.extra.update(fields)
        return result

    def resolve(self, planned_time_s: float | None) -> dict:
        result = super().resolve(planned_time_s)
        if self.final.uses_matrix:
            # The frozen selector's own view was not planned, so what it would have done is not known.
            result.update(original_planned_time_s=None, original_stop=None, stop_changed=None)
        return result

    def resolve_costs(self, costs: dict) -> dict:
        result = super().resolve_costs(costs)
        result.update(self._log_fields())
        return result
