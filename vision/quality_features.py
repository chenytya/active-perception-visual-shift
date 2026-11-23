"""Label-free image-quality features of one rendered view (R1 Step 7, ``quality_img``).

The renders have a fixed plain background, so the background colour is estimated from a thin border
and the foreground is every pixel that differs from it. All features are scale-free (in [0, 1] or a
normalized variance) so they transfer across image sizes.
"""
from __future__ import annotations

import numpy as np

QUALITY_FEATURES = ("brightness", "dark_fraction", "rms_contrast", "laplacian_variance", "edge_density",
                    "saturation", "foreground_contrast", "foreground_fraction")
DARK_LEVEL = 30           # gray level (of 255) below which a pixel counts as dark
FOREGROUND_DELTA = 30     # max channel difference from the background colour that marks foreground
BORDER = 4                # border width (pixels) used to estimate the background colour


def image_quality(rgb) -> np.ndarray:
    """Eight quality features of one uint8 RGB image [H, W, 3], in ``QUALITY_FEATURES`` order."""
    import cv2

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) <= 2 * BORDER:
        raise ValueError("expected a uint8 RGB image larger than its border")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float64) / 255.0
    laplacian = cv2.Laplacian(gray, cv2.CV_64F) / 255.0
    edges = cv2.Canny(gray, 50, 150)
    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float64) / 255.0
    border = np.concatenate([image[:BORDER].reshape(-1, 3), image[-BORDER:].reshape(-1, 3),
                             image[:, :BORDER].reshape(-1, 3), image[:, -BORDER:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    foreground = np.abs(image.astype(np.int16) - background.astype(np.int16)).max(axis=2) > FOREGROUND_DELTA
    contrast = abs(g[foreground].mean() - g[~foreground].mean()) if foreground.any() and (~foreground).any() else 0.0
    return np.array([g.mean(), (gray < DARK_LEVEL).mean(), g.std(), laplacian.var(), (edges > 0).mean(),
                     saturation.mean(), contrast, foreground.mean()], dtype=np.float64)


def read_rgb(path) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
