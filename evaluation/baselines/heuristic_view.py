"""Legacy numeric-view coverage helper; the Phase 1 heuristic is CoveragePolicy in policy/offline.py."""

from collections.abc import Sequence

import numpy as np

from policy.expert_policy import ExpertPolicy


def select_heuristic_view(
    view_ids: Sequence[int], embedding: np.ndarray, uncertainty: float, history: Sequence[int]
) -> int:
    """Return a legacy fixture view using current/past numeric view history."""
    return ExpertPolicy(view_ids).select(embedding, uncertainty, history)
