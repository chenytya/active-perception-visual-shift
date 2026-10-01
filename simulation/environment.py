"""Simulator-agnostic inspection image interface and synthetic fixture."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class InspectionEnvironment:
    """Return deterministic BGR views for a small integration example."""

    view_ids: tuple[int, ...] = (0, 1, 2)
    defect_present: bool = True

    def get_view(self, view_id: int) -> np.ndarray:
        """Get an image for a valid viewpoint without exposing its label."""
        if view_id not in self.view_ids:
            raise ValueError(f"Unknown view_id: {view_id}")
        image = np.full((64, 64, 3), 200, dtype=np.uint8)
        if self.defect_present and view_id == 2:
            cv2.rectangle(image, (26, 26), (37, 37), (30, 30, 30), -1)
        return image
