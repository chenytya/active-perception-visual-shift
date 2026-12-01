"""Action-based observation budgets and explicit recognition termination."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from policy.actions import ACTIONS, Action
from policy.inference import ActionPolicy, PolicyState
from policy.offline import CONFIDENCE_STOP_MIN_VIEWS, ShiftProtocol
from vision.inference import RecognitionOutput

TerminationReason = Literal["policy_stop", "confidence_threshold", "budget_exhausted", "no_legal_action"]


class Environment(Protocol):
    current_view_id: str
    current_view: np.ndarray
    history_mask: np.ndarray
    legal_action_mask: np.ndarray

    def reset(self) -> np.ndarray: ...

    def step(self, action: Action) -> np.ndarray: ...


class Recognizer(Protocol):
    def predict(self, image: np.ndarray) -> RecognitionOutput: ...


@dataclass(frozen=True)
class RecognitionResult:
    prediction: int
    confidence: float
    final_uncertainty: float
    view_history: tuple[str, ...]
    actions: tuple[Action, ...]
    termination_reason: TerminationReason
    unresolved: bool

    @property
    def num_views(self) -> int:
        return len(self.view_history)


def run_recognition(
    env: Environment,
    recognizer: Recognizer,
    policy: ActionPolicy,
    *,
    stop_threshold: float,
    max_views: int = 4,
    min_views: int = CONFIDENCE_STOP_MIN_VIEWS,
) -> RecognitionResult:
    """Count the initial image as one view and keep stop cause separate from outcome.

    Same termination rule as the offline replay (``ShiftProtocol.may_stop``): the budget check
    comes first; the automatic confidence stop needs ``min_views`` observations (2 in the formal
    protocol); a learned policy may still choose STOP right after the initial FRONT view.
    """
    if max_views < 1 or not np.isfinite(stop_threshold) or stop_threshold < 0:
        raise ValueError("Invalid view budget or entropy threshold")
    rule = ShiftProtocol(stop_threshold, max_views=max_views, min_views=min(min_views, max_views))
    image = env.reset()
    history: list[str] = []
    actions: list[Action] = []
    while True:
        history.append(env.current_view_id)
        output = recognizer.predict(image)
        unresolved = output.uncertainty > stop_threshold
        # Budget termination takes precedence over another policy decision.
        if len(history) >= max_views:
            reason: TerminationReason = "budget_exhausted"
            break
        if rule.may_stop(len(history), output.uncertainty):
            reason = "confidence_threshold"
            break
        state = PolicyState(
            output.visual_embedding, output.uncertainty, env.current_view.copy(),
            env.history_mask.copy(), env.legal_action_mask.copy(),
            np.asarray(output.class_probabilities, dtype=np.float32).copy(),
        )
        if not state.legal_action_mask.any():
            reason = "no_legal_action"
            break
        action = policy.select(state)
        if not isinstance(action, Action):
            raise ValueError("Policy must return a named Action")
        if not state.legal_action_mask[ACTIONS.index(action)]:
            raise ValueError("Policy selected an illegal action")
        actions.append(action)
        if action == Action.STOP:
            reason = "policy_stop"
            break
        image = env.step(action)
    prediction = int(np.argmax(output.class_probabilities))
    return RecognitionResult(
        prediction, float(output.class_probabilities[prediction]), output.uncertainty,
        tuple(history), tuple(actions), reason, bool(unresolved),
    )
