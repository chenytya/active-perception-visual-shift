"""Observation budget, viewpoint selection, and human fallback control."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Environment(Protocol):
    view_ids: tuple[int, ...]

    def get_view(self, view_id: int) -> np.ndarray: ...


class Vision(Protocol):
    def predict(self, image: np.ndarray) -> tuple[bool, float, float]: ...

    def encode(self, image: np.ndarray) -> np.ndarray: ...


class Policy(Protocol):
    def select(self, visual_embedding: np.ndarray, uncertainty: float, view_history: list[int]) -> int: ...


@dataclass(frozen=True)
class InspectionResult:
    decision: bool | None
    confidence: float
    final_uncertainty: float
    view_history: tuple[int, ...]
    human_fallback: bool


def run_inspection(
    env: Environment,
    vision: Vision,
    policy: Policy,
    *,
    uncertainty_threshold: float = 0.2,
    max_observations: int = 3,
    initial_view: int = 0,
) -> InspectionResult:
    """Observe, decide when confident, or request a human after the budget."""
    if max_observations < 1 or not 0.0 <= uncertainty_threshold <= 1.0:
        raise ValueError("Invalid observation budget or uncertainty threshold")
    if initial_view not in env.view_ids:
        raise ValueError("Initial viewpoint is unavailable")
    history: list[int] = []
    next_view = initial_view
    for _ in range(max_observations):
        image = env.get_view(next_view)
        history.append(next_view)
        prediction, confidence, uncertainty = vision.predict(image)
        if uncertainty <= uncertainty_threshold:
            return InspectionResult(prediction, confidence, uncertainty, tuple(history), False)
        if len(history) == max_observations or len(history) == len(env.view_ids):
            break
        candidate = policy.select(vision.encode(image), uncertainty, history)
        if candidate not in env.view_ids or candidate in history:
            raise ValueError("Policy selected an unavailable or visited viewpoint")
        next_view = candidate
    return InspectionResult(None, confidence, uncertainty, tuple(history), True)
