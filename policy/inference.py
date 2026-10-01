"""Policy adapter for expert fallback and future trained weights."""

from collections.abc import Sequence

import numpy as np

from policy.expert_policy import ExpertPolicy


class ActiveViewPolicy:
    """Use the explicit expert placeholder until a model is trained."""

    def __init__(self, view_ids: Sequence[int] = (0, 1, 2)) -> None:
        self.view_ids = tuple(view_ids)
        self.expert = ExpertPolicy(self.view_ids)

    def select(
        self, visual_embedding: np.ndarray, uncertainty: float, view_history: Sequence[int]
    ) -> int:
        """Choose the next unvisited view using the placeholder expert."""
        return self.expert.select(visual_embedding, uncertainty, view_history)
