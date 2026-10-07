"""Simulator-agnostic inspection image interface and synthetic fixture."""

from dataclasses import dataclass

import cv2
import numpy as np

from policy.actions import ACTIONS, Action


@dataclass
class InspectionEnvironment:
    """Return deterministic BGR views for a small integration example."""

    view_ids: tuple[int, ...] = (0, 1, 2)
    defect_present: bool = True

    def get_view(self, view_id: int) -> np.ndarray:
        """Get an image for a valid viewpoint without exposing its label."""
        if view_id not in self.view_ids:
            raise ValueError(f"Unknown view_id: {view_id}")
        image = np.full((64, 64, 3), 200, dtype=np.uint8)
        if self.defect_present and view_id == 2:
            cv2.rectangle(image, (26, 26), (37, 37), (30, 30, 30), -1)
        return image


class ActionFixtureEnvironment:
    """Adapt the three-view binary fixture to named actions for CPU tests."""

    def __init__(self, defect_present: bool = True) -> None:
        self.fixture = InspectionEnvironment(defect_present=defect_present)
        self._view = 0
        self._visited: set[int] = set()

    @property
    def current_view_id(self) -> str:
        return f"fixture_view_{self._view}"

    @property
    def current_view(self) -> np.ndarray:
        return np.eye(3, dtype=np.float32)[self._view]

    @property
    def history_mask(self) -> np.ndarray:
        return np.array([view in self._visited for view in range(3)], dtype=np.float32)

    @property
    def legal_action_mask(self) -> np.ndarray:
        targets = {Action.RIGHT: 1, Action.BACK: 2}
        return np.array([
            action == Action.STOP or (action in targets and targets[action] not in self._visited)
            for action in ACTIONS
        ], dtype=bool)

    def reset(self) -> np.ndarray:
        self._view = 0
        self._visited = {0}
        return self.fixture.get_view(0)

    def step(self, action: Action) -> np.ndarray:
        if not isinstance(action, Action) or not self.legal_action_mask[ACTIONS.index(action)]:
            raise ValueError("Illegal fixture action")
        if action == Action.STOP:
            raise ValueError("STOP is handled by the controller")
        self._view = {Action.RIGHT: 1, Action.BACK: 2}[action]
        self._visited.add(self._view)
        return self.fixture.get_view(self._view)
