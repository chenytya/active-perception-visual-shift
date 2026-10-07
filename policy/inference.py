"""Action-based policy state and a deterministic integration fixture."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from policy.actions import ACTIONS, Action


@dataclass(frozen=True)
class PolicyState:
    visual_embedding: np.ndarray
    uncertainty: float
    current_view: np.ndarray
    history_mask: np.ndarray
    legal_action_mask: np.ndarray

    def __post_init__(self) -> None:
        if self.legal_action_mask.shape != (len(ACTIONS),):
            raise ValueError("legal_action_mask must follow the shared action ordering")
        if self.legal_action_mask.dtype != np.bool_:
            raise ValueError("legal_action_mask must be boolean")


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
