"""Action-based policy state and a deterministic integration fixture."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from policy.actions import ACTIONS, Action


@dataclass(frozen=True)
class PolicyState:
    """Observed decision state. ``class_probabilities`` is the fused six-class posterior of the
    views acquired so far (class order mug, bottle, can, bowl, camera, laptop); the 531-d
    belief-state policies read it, the 525-d policies ignore it. The legal mask is an output
    mask, never a network input."""

    visual_embedding: np.ndarray
    uncertainty: float
    current_view: np.ndarray
    history_mask: np.ndarray
    legal_action_mask: np.ndarray
    class_probabilities: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.legal_action_mask.shape != (len(ACTIONS),):
            raise ValueError("legal_action_mask must follow the shared action ordering")
        if self.legal_action_mask.dtype != np.bool_:
            raise ValueError("legal_action_mask must be boolean")
        if self.class_probabilities is not None:
            # Any finite distribution here (the CPU fixture recognizer is binary); the 531-d
            # belief-state policies additionally require exactly the six project classes.
            values = np.asarray(self.class_probabilities)
            if (values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any()
                    or not np.isclose(values.sum(), 1.0, atol=1e-4)):
                raise ValueError("class_probabilities must be a finite probability distribution")


class ActionPolicy(Protocol):
    def select(self, state: PolicyState) -> Action: ...


class ActiveViewPolicy:
    """Integration fixture: prefer BACK, then another legal movement, then STOP."""

    def select(self, state: PolicyState) -> Action:
        order = (Action.BACK, Action.RIGHT, Action.LEFT, Action.TOP, Action.CLOSER, Action.STOP)
        for action in order:
            if state.legal_action_mask[ACTIONS.index(action)]:
                return action
        raise ValueError("No legal actions remain")
