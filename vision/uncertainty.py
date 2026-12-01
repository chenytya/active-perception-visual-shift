"""Phase 1 predictive entropy and legacy binary fixture uncertainty."""


def uncertainty_from_confidence(confidence: float) -> float:
    """Return a bounded uncertainty score from decision confidence."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between zero and one")
    return 1.0 - confidence


def predictive_entropy(class_probabilities) -> float:
    """Return entropy in nats for a normalized one-dimensional probability vector."""
    import numpy as np

    p = np.asarray(class_probabilities, dtype=float)
    if p.ndim != 1 or p.size < 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected finite nonnegative multiclass probabilities")
    if not np.isclose(p.sum(), 1.0):
        raise ValueError("Class probabilities must sum to one")
    positive = p[p > 0]
    return float(-(positive * np.log(positive)).sum())
