"""Synthetic visual predictor implementing the shared vision interface."""

from dataclasses import dataclass

import cv2
import numpy as np

from vision.uncertainty import predictive_entropy, uncertainty_from_confidence


class InspectionVision:
    """Use a visible dark patch as an illustrative defect signal."""

    def encode(self, image: np.ndarray) -> np.ndarray:
        """Return image statistics as a two-element visual representation."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return np.array([gray.mean(), gray.std()], dtype=np.float32) / 255.0

    def predict(self, image: np.ndarray) -> tuple[bool, float, float]:
        """Return defect prediction, illustrative confidence, and uncertainty."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        defect = bool(np.count_nonzero(gray < 100) >= 16)
        confidence = 0.95 if defect else 0.55
        return defect, confidence, uncertainty_from_confidence(confidence)


@dataclass(frozen=True)
class RecognitionOutput:
    """Planned per-observation recognizer output; embeddings have a fixed dimension."""

    class_probabilities: np.ndarray
    visual_embedding: np.ndarray
    uncertainty: float


class FixtureRecognizer:
    """Expose binary fixture probabilities through the multiclass output contract."""

    def __init__(self) -> None:
        self.fixture = InspectionVision()

    def predict(self, image: np.ndarray) -> RecognitionOutput:
        defect, confidence, _ = self.fixture.predict(image)
        p = np.array([1 - confidence, confidence] if defect else [confidence, 1 - confidence])
        return RecognitionOutput(p, self.fixture.encode(image), predictive_entropy(p))
