"""Shared RGB preprocessing for cached training inputs and live inference."""

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (.485, .456, .406)
IMAGENET_STD = (.229, .224, .225)
TRANSFORM_VERSION = 1


def resize_rgb(rgb: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Resize the entire RGB frame; never crop out object features."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 HWC RGB image")
    if min(rgb.shape[:2]) < 1 or not isinstance(image_size, int) or image_size < 1:
        raise ValueError("Image dimensions must be positive integers")
    return np.asarray(Image.fromarray(rgb).resize(
        (image_size, image_size), resample=Image.Resampling.BILINEAR,
    )).copy()


def normalize_chw(image: np.ndarray) -> torch.Tensor:
    """Convert uint8 CHW pixels to ImageNet-normalized float32 CHW."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected uint8 CHW RGB image")
    # NumPy allocates writable float32 storage even for read-only memory maps.
    value = image.astype(np.float32) / np.float32(255)
    value -= np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    value /= np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return torch.from_numpy(np.ascontiguousarray(value))


def preprocess_rgb(rgb: np.ndarray, image_size: int = 224) -> torch.Tensor:
    return normalize_chw(resize_rgb(rgb, image_size).transpose(2, 0, 1))
