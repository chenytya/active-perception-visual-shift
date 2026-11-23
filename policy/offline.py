"""Four-view replay policies and oracle demonstrations from frozen image features."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from policy.actions import ACTIONS, Action
from policy.inference import PolicyState
from simulation.camera_views import CameraViewPlanner, VIEW_IDS
from vision.inference import RecognitionOutput
from vision.uncertainty import predictive_entropy


@dataclass(frozen=True)
class EpisodeProtocol:
    """Shared rules of the frozen 2026-10 experiments: mean fusion, stop after any view.

    Its ``asdict`` form is written into every frozen recipe, so this class keeps
    exactly these three fields; ``ShiftProtocol`` adds the v3 rules.
    """

    stop_threshold: float
    cost_weight: float = 0.05
    max_views: int = 4

    def __post_init__(self) -> None:
        if not math.isfinite(self.stop_threshold) or self.stop_threshold < 0:
            raise ValueError("stop_threshold must be finite and nonnegative")
        if not math.isfinite(self.cost_weight) or self.cost_weight < 0:
            raise ValueError("cost_weight must be finite and nonnegative")
        if type(self.max_views) is not int or not 1 <= self.max_views <= 4:
            raise ValueError("max_views must be an integer from 1 to 4")

    @property
    def fusion_rule(self) -> str:
        return getattr(self, "fusion", "mean")

    @property
    def minimum_views(self) -> int:
        return getattr(self, "min_views", 1)

    def may_stop(self, observed: int, uncertainty: float) -> bool:
        """The shared confidence rule, honouring the minimum observation count."""
        return observed >= self.minimum_views and uncertainty <= self.stop_threshold


FUSION_RULES = ("mean", "geo")
# The frozen rule of the v4/diversity-v3/methodology-v3 experiments: the automatic confidence stop
# needs two observed views. Learned (explicit) STOP stays legal right after FRONT.
CONFIDENCE_STOP_MIN_VIEWS = 2


@dataclass(frozen=True)
class ShiftProtocol(EpisodeProtocol):
    """v3 rules: a fusion rule and a minimum number of views before the confidence stop.

    ``fusion`` combines the observed views' calibrated probabilities: ``mean``
    (arithmetic) or ``geo`` (normalized geometric mean). ``min_views`` observations
    are required before the shared confidence stop may fire; the budget check
    always comes first. Defaults reproduce ``EpisodeProtocol`` behaviour exactly.
    """

    fusion: str = "mean"
    min_views: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.fusion not in FUSION_RULES:
            raise ValueError(f"fusion must be one of {FUSION_RULES}")
        if type(self.min_views) is not int or not 1 <= self.min_views <= self.max_views:
            raise ValueError("min_views must be an integer from 1 to max_views")


def fuse_probabilities(rows: np.ndarray, rule: str) -> np.ndarray:
    """Fuse [k,6] calibrated rows into one normalized distribution."""
    rows = np.asarray(rows, dtype=np.float64)
    if rule == "mean":
        return rows.mean(axis=0)
    if rule == "geo":
        log_mean = np.log(np.clip(rows, 1e-12, 1.0)).mean(axis=0)
        value = np.exp(log_mean - log_mean.max())
        return value / value.sum()
    raise ValueError(f"unknown fusion rule: {rule}")


class OfflineEpisode:
    """Reveal at most four views of one frozen, six-view scene."""

    def __init__(self, bank, index: int, protocol: EpisodeProtocol, *, fuser=None, features=None) -> None:
        """``fuser`` (policy.r1_fusion) replaces the protocol's fusion rule; ``features`` is an optional
        per-view array aligned with the bank ([G, 6, F]) passed to the fuser, defaulting to the
        embeddings. Without a fuser the frozen v3 path is used unchanged."""
        if type(index) is not int or not 0 <= index < len(bank.groups):
            raise IndexError("group index is outside the feature bank")
        if features is not None and np.shape(features)[:2] != np.shape(bank.probabilities)[:2]:
            raise ValueError("features must be aligned with the bank as [G, 6, F]")
        self.bank = bank
        self.index = index
        self.group = bank.groups[index]
        self.protocol = protocol
        self.fuser = fuser
        self.features = features
        self._visited: list[int] = []
        self._output: RecognitionOutput | None = None
        self.evidence = None

    @property
    def visited(self) -> tuple[int, ...]:
        return tuple(self._visited)

    @property
    def current_view_id(self) -> str:
        self._require_reset()
        return VIEW_IDS[self._visited[-1]]

    @property
    def output(self) -> RecognitionOutput:
        self._require_reset()
        return self._output

    @property
    def legal_action_mask(self) -> np.ndarray:
        self._require_reset()
        budget_left = len(self._visited) < self.protocol.max_views
        return np.asarray([action == Action.STOP or
                           (budget_left and VIEW_IDS.index(action.value) not in self._visited)
                           for action in ACTIONS], dtype=np.bool_)

    def _require_reset(self) -> None:
        if not self._visited:
            raise RuntimeError("reset the episode before observing or acting")

    def _recognize(self, indices: tuple[int, ...]):
        """Fused output of the given observed views, and the fuser's EvidenceState (None without one)."""
        rows = self.bank.probabilities[self.index, list(indices)]
        if self.fuser is None:
            evidence, probabilities = None, fuse_probabilities(rows, self.protocol.fusion_rule)
        else:
            source = self.bank.embeddings if self.features is None else self.features
            evidence = self.fuser.fuse(rows, indices, np.asarray(source[self.index, list(indices)]))
            probabilities = evidence.fused_probs
        embedding = np.array(self.bank.embeddings[self.index, indices[-1]],
                             dtype=np.float32, copy=True)
        return RecognitionOutput(probabilities, embedding, predictive_entropy(probabilities)), evidence

    def _recognition(self, indices: tuple[int, ...]) -> RecognitionOutput:
        return self._recognize(indices)[0]

    def reset(self) -> RecognitionOutput:
        self._visited = [0]
        self._output, self.evidence = self._recognize((0,))
        return self._output

    def _movement_index(self, action: Action) -> int:
        self._require_reset()
        if not isinstance(action, Action) or action == Action.STOP:
            raise ValueError("action must be a camera movement")
        action_index = ACTIONS.index(action)
        if not self.legal_action_mask[action_index]:
            raise ValueError("illegal or previously visited action")
        return VIEW_IDS.index(action.value)

    def peek(self, action: Action) -> RecognitionOutput:
        """Return candidate fused output without changing the observed episode."""
        target = self._movement_index(action)
        return self._recognition((*self._visited, target))

    def step(self, action: Action) -> RecognitionOutput:
        target = self._movement_index(action)
        self._visited.append(target)
        self._output, self.evidence = self._recognize(tuple(self._visited))
        return self._output

    def action_cost(self, action: Action, normalized: bool = True) -> float:
        self._require_reset()
        if not isinstance(action, Action):
            raise ValueError("action must be named")
        if action == Action.STOP:
            return 0.0
        target = self._movement_index(action)
        positions = self.bank.positions[self.index]
        meters = float(np.linalg.norm(positions[target] - positions[self._visited[-1]]))
        return meters / float(self.bank.radii[self.index]) if normalized else meters

    def state(self) -> PolicyState:
        self._require_reset()
        current = np.zeros(6, dtype=np.float32)
        current[self._visited[-1]] = 1.0
        history = np.zeros(6, dtype=np.float32)
        history[self._visited] = 1.0
        return PolicyState(self.output.visual_embedding.copy(), self.output.uncertainty,
                           current, history, self.legal_action_mask,
                           np.asarray(self.output.class_probabilities, dtype=np.float32).copy())


def _trace_observation(env: OfflineEpisode) -> dict:
    output = env.output
    prediction = int(np.argmax(output.class_probabilities))
    return dict(view_id=env.current_view_id,
                probabilities=[float(value) for value in output.class_probabilities],
                uncertainty=float(output.uncertainty), prediction=prediction,
                confidence=float(output.class_probabilities[prediction]),
                action=None, movement_cost_m=0.0, movement_cost_normalized=0.0)


def run_episode(env: OfflineEpisode, policy, *, oracle_diagnostics: bool = False) -> dict:
    """Apply shared budget and confidence gates and retain every observation."""
    env.reset()
    trace: list[dict] = []
    total_m, total_normalized = 0.0, 0.0
    while True:
        trace.append(_trace_observation(env))
        if len(trace) >= env.protocol.max_views:
            reason = "budget_exhausted"
            break
        if env.protocol.may_stop(len(trace), env.output.uncertainty):
            reason = "confidence_threshold"
            break
        state = env.state()
        if not state.legal_action_mask.any():
            reason = "no_legal_action"
            break
        action = policy.select(state)
        if not isinstance(action, Action) or not state.legal_action_mask[ACTIONS.index(action)]:
            raise ValueError("policy selected an illegal named action")
        if oracle_diagnostics:
            # Privileged futures are read only after the deployed policy has
            # chosen its action, and never enter that policy's observation.
            oracle = OraclePolicy(env)
            scores = oracle.action_scores()
            gold = oracle.select(state)
            trace[-1].update(oracle_action=gold.value,
                             oracle_agreement=bool(action == gold),
                             oracle_regret=float(scores.max() - scores[ACTIONS.index(action)]))
        trace[-1]["action"] = action.value
        if action == Action.STOP:
            reason = "policy_stop"
            break
        meters = env.action_cost(action, normalized=False)
        normalized = env.action_cost(action, normalized=True)
        trace[-1]["movement_cost_m"] = meters
        trace[-1]["movement_cost_normalized"] = normalized
        total_m += meters
        total_normalized += normalized
        env.step(action)
    output = env.output
    prediction = int(np.argmax(output.class_probabilities))
    group = env.group
    return dict(group_id=group["group_id"], instance_id=group["instance_id"],
                class_index=int(group["class_index"]), class_name=group["class_name"],
                split=group["split"], condition=group["condition"],
                start_index=int(group["start_index"]), seed=int(group["seed"]),
                prediction=prediction, confidence=float(output.class_probabilities[prediction]),
                final_uncertainty=float(output.uncertainty),
                unresolved=bool(output.uncertainty > env.protocol.stop_threshold),
                termination_reason=reason, num_views=len(trace),
                total_cost_m=total_m, total_cost_normalized=total_normalized,
                initial_uncertainty=float(trace[0]["uncertainty"]), trace=trace)


class RandomPolicy:
    """Uniformly choose legal camera movements until only STOP remains."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def select(self, state: PolicyState) -> Action:
        movements = np.flatnonzero(state.legal_action_mask[:-1])
        if len(movements):
            return ACTIONS[int(self.rng.choice(movements))]
        if state.legal_action_mask[-1]:
            return Action.STOP
        raise ValueError("No legal actions remain")


class CoveragePolicy:
    """Choose the bearing farthest from its closest previously observed bearing."""

    def select(self, state: PolicyState) -> Action:
        seen = np.flatnonzero(state.history_mask)
        if not len(seen):
            raise ValueError("history_mask must include the current view")
        unit = []
        for view in VIEW_IDS:
            vector = np.asarray(CameraViewPlanner.view_position(view, (0, 0, 0), 1.0))
            unit.append(vector / np.linalg.norm(vector))
        best_action, best_distance = None, -math.inf
        for index, action in enumerate(ACTIONS[:-1]):
            if not state.legal_action_mask[index]:
                continue
            nearest = min(math.acos(float(np.clip(np.dot(unit[index + 1], unit[old]), -1, 1)))
                          for old in seen)
            if nearest > best_distance:
                best_action, best_distance = action, nearest
        if best_action is not None:
            return best_action
        if state.legal_action_mask[-1]:
            return Action.STOP
        raise ValueError("No legal actions remain")


class FixedSequencePolicy:
    """Visit a fixed, scene-independent view order; stop only when nothing is legal.

    The default order approaches first (CLOSER shares FRONT's bearing, so the
    coverage heuristic never selects it until last), then takes the elevated and
    rear views. It reads no image, entropy, or label and has no lookahead.
    """

    DEFAULT_ORDER = (Action.CLOSER, Action.TOP, Action.BACK, Action.LEFT, Action.RIGHT)

    def __init__(self, order: tuple[Action, ...] = DEFAULT_ORDER) -> None:
        order = tuple(order)
        if (not order or len(set(order)) != len(order)
                or any(not isinstance(a, Action) or a == Action.STOP for a in order)):
            raise ValueError("order must be distinct camera movements without STOP")
        self.order = order

    def select(self, state: PolicyState) -> Action:
        for action in self.order:
            if state.legal_action_mask[ACTIONS.index(action)]:
                return action
        if state.legal_action_mask[-1]:
            return Action.STOP
        raise ValueError("No legal actions remain")


class OraclePolicy:
    """Privileged one-step entropy-reduction Oracle (the BC teacher); never deployed.

    It inspects the actual candidate next view in the offline bank and scores each legal
    movement by the resulting reduction in fused predictive entropy minus cost_weight times
    the normalized movement cost; STOP scores 0. It never sees the ground-truth class. It is
    one-step greedy: not optimal and not an upper bound.
    """

    def __init__(self, env: OfflineEpisode) -> None:
        self.env = env

    def action_scores(self) -> np.ndarray:
        scores = np.full(len(ACTIONS), -math.inf, dtype=np.float64)
        legal = self.env.legal_action_mask
        if legal[-1]:
            scores[-1] = 0.0
        before = self.env.output.uncertainty
        for index, action in enumerate(ACTIONS[:-1]):
            if legal[index]:
                after = self.env.peek(action).uncertainty
                scores[index] = before - after - self.env.protocol.cost_weight * self.env.action_cost(action)
        return scores

    def select(self, state: PolicyState) -> Action:
        if not np.array_equal(state.legal_action_mask, self.env.legal_action_mask):
            raise ValueError("oracle state does not match its episode")
        scores = self.action_scores()
        best_movement = int(np.argmax(scores[:-1]))
        if scores[best_movement] > 0:
            return ACTIONS[best_movement]
        if np.isfinite(scores[-1]):
            return Action.STOP
        raise ValueError("No legal actions remain")


def generate_demonstrations(bank, protocol: EpisodeProtocol, *, class_probabilities: bool = False) -> dict[str, np.ndarray]:
    """Label every unique reachable decision state in the supplied scene bank.

    ``class_probabilities`` also records each state's fused posterior (the 531-d belief state).
    """
    fields: dict[str, list] = {key: [] for key in (
        "embedding", "uncertainty", "current_view", "history_mask",
        "legal_action_mask", "actions", "group_indices", "action_scores",
    ) + (("class_probabilities",) if class_probabilities else ())}
    for group_index in range(len(bank.groups)):
        seen: set[tuple[frozenset[int], int]] = set()

        def visit(prefix: tuple[Action, ...]) -> None:
            env = OfflineEpisode(bank, group_index, protocol)
            env.reset()
            for action in prefix:
                env.step(action)
            key = (frozenset(env.visited), env.visited[-1])
            if key in seen:
                return
            seen.add(key)
            # These gates mirror run_episode: the final allowed observation may
            # be resolved, but its termination reason remains budget_exhausted.
            if len(env.visited) >= protocol.max_views or protocol.may_stop(len(env.visited), env.output.uncertainty):
                return
            state = env.state()
            if not state.legal_action_mask.any():
                return
            oracle = OraclePolicy(env)
            selected = oracle.select(state)
            fields["embedding"].append(state.visual_embedding)
            fields["uncertainty"].append([state.uncertainty])
            fields["current_view"].append(state.current_view)
            fields["history_mask"].append(state.history_mask)
            fields["legal_action_mask"].append(state.legal_action_mask)
            fields["actions"].append(ACTIONS.index(selected))
            fields["group_indices"].append(group_index)
            fields["action_scores"].append(oracle.action_scores())
            if class_probabilities:
                fields["class_probabilities"].append(state.class_probabilities)
            for action in ACTIONS[:-1]:
                if state.legal_action_mask[ACTIONS.index(action)]:
                    visit((*prefix, action))

        visit(())
    sizes = {"embedding": (512,), "uncertainty": (1,), "current_view": (6,),
             "history_mask": (6,), "legal_action_mask": (6,), "actions": (),
             "group_indices": (), "action_scores": (6,), "class_probabilities": (6,)}
    dtypes = {"legal_action_mask": np.bool_, "actions": np.int64,
              "group_indices": np.int64, "action_scores": np.float64}
    return {key: np.asarray(values, dtype=dtypes.get(key, np.float32)).reshape((-1, *sizes[key]))
            for key, values in fields.items()}
