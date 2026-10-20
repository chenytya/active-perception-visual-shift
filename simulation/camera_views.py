"""Deterministic, simulator-independent camera view planning."""

import math

from policy.actions import ACTIONS, Action


VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
MAX_VIEWS = 4

# Isaac Sim uses Z-up. Cardinal views sit one radius from the object center;
# CLOSER shares FRONT's bearing at half the radius. Cameras look at the center.
_VIEW_OFFSETS = {
    "FRONT": (0.0, -1.0, 0.0),
    "LEFT": (-1.0, 0.0, 0.0),
    "RIGHT": (1.0, 0.0, 0.0),
    "TOP": (0.0, 0.0, 1.0),
    "BACK": (0.0, 1.0, 0.0),
    "CLOSER": (0.0, -0.5, 0.0),
}


class CameraViewPlanner:
    """Track named camera views and the initial observation."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> str:
        self._current_view_id = "FRONT"
        self._visited = {"FRONT"}
        return self._current_view_id

    @property
    def current_view_id(self) -> str:
        return self._current_view_id

    @staticmethod
    def view_position(
        view_id: str, center: tuple[float, float, float], radius: float
    ) -> tuple[float, float, float]:
        """Absolute camera position for any preset view without changing state."""
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be positive and finite")
        if view_id not in _VIEW_OFFSETS:
            raise ValueError(f"Unknown view: {view_id}")
        if len(center) != 3:
            raise ValueError("center must have three coordinates")
        return tuple(float(c + radius * d) for c, d in zip(center, _VIEW_OFFSETS[view_id]))

    def position(
        self, center: tuple[float, float, float], radius: float
    ) -> tuple[float, float, float]:
        """Absolute camera position at the current view."""
        return self.view_position(self._current_view_id, center, radius)

    def movement_cost(self, action: Action, radius: float) -> float:
        """Euclidean travel distance from the current view to an action's view."""
        if not isinstance(action, Action):
            raise ValueError(f"Unknown action: {action}")
        if action == Action.STOP:
            raise ValueError("STOP has no camera movement cost")
        origin = (0.0, 0.0, 0.0)
        source = self.position(origin, radius)
        target = self.view_position(action.value, origin, radius)
        return math.dist(source, target)

    @property
    def current_view(self) -> tuple[float, ...]:
        return tuple(float(view == self._current_view_id) for view in VIEW_IDS)

    @property
    def history_mask(self) -> tuple[float, ...]:
        return tuple(float(view in self._visited) for view in VIEW_IDS)

    @property
    def legal_action_mask(self) -> tuple[bool, ...]:
        return tuple(
            action == Action.STOP
            or (len(self._visited) < MAX_VIEWS and action.value not in self._visited)
            for action in ACTIONS
        )

    def step(self, action: Action) -> str:
        if not isinstance(action, Action):
            raise ValueError(f"Unknown action: {action}")
        if action == Action.STOP:
            raise ValueError("STOP is handled by the controller")
        if len(self._visited) >= MAX_VIEWS:
            raise ValueError("Camera view budget exhausted")
        if action.value in self._visited:
            raise ValueError(f"View already visited: {action.value}")
        self._current_view_id = action.value
        self._visited.add(self._current_view_id)
        return self._current_view_id
