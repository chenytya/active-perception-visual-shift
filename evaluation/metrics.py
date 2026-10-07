"""Multiclass accuracy plus retained legacy binary-fixture helpers."""

from collections.abc import Sequence


def recognition_accuracy(predictions: Sequence, labels: Sequence) -> float:
    """Fraction of correct decisions; require a nonempty matched set."""
    if not predictions or len(predictions) != len(labels):
        raise ValueError("predictions and labels must have equal nonzero lengths")
    return sum(pred == label for pred, label in zip(predictions, labels)) / len(labels)


def defect_recall(predictions: Sequence[bool], labels: Sequence[bool]) -> float:
    """Legacy binary fixture: fraction of positive defect labels identified."""
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must have equal lengths")
    positives = sum(labels)
    return sum(pred and label for pred, label in zip(predictions, labels)) / positives if positives else 0.0


def inspection_accuracy(predictions: Sequence[bool], labels: Sequence[bool]) -> float:
    """Legacy binary fixture alias for recognition_accuracy."""
    return recognition_accuracy(predictions, labels)
