"""Legacy numeric-view coverage helper for the binary test fixture."""

from collections.abc import Sequence

import numpy as np


class ExpertPolicy:
    """Legacy fixture helper: prefer the most separated unvisited numeric view."""

    def __init__(self, view_ids: Sequence[int] = (0, 1, 2)) -> None:
        self.view_ids = tuple(view_ids)

    def select(
        self, visual_embedding: np.ndarray, uncertainty: float, view_history: Sequence[int]
    ) -> int:
        """Select an unvisited viewpoint; inputs follow the legacy fixture interface."""
        del visual_embedding, uncertainty
        candidates = [view for view in self.view_ids if view not in view_history]
        if not candidates:
            raise ValueError("No unvisited viewpoints remain")
        return max(candidates, key=lambda view: (min(abs(view - old) for old in view_history) if view_history else 0, view))
