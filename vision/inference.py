"""Synthetic visual predictor implementing the shared vision interface."""

import cv2
import numpy as np

from vision.uncertainty import uncertainty_from_confidence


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
