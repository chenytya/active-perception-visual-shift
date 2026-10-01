"""Random unvisited viewpoint baseline."""

import random
from collections.abc import Sequence


def select_random_view(view_ids: Sequence[int], history: Sequence[int], rng: random.Random) -> int:
    """Sample uniformly among unvisited viewpoints."""
    candidates = [view for view in view_ids if view not in history]
    if not candidates:
        raise ValueError("No unvisited viewpoints remain")
    return rng.choice(candidates)
