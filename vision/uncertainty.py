"""Uncertainty calculation for the placeholder binary predictor."""


def uncertainty_from_confidence(confidence: float) -> float:
    """Return a bounded uncertainty score from decision confidence."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between zero and one")
    return 1.0 - confidence
