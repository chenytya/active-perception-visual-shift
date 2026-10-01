"""Minimal PyTorch visual representation module for future training."""

import torch
from torch import nn


class VisualEncoder(nn.Module):
    """Map two image statistics to a small trainable embedding."""

    def __init__(self, embedding_dim: int = 8) -> None:
        super().__init__()
        self.projection = nn.Linear(2, embedding_dim)

    def forward(self, image_statistics: torch.Tensor) -> torch.Tensor:
        return self.projection(image_statistics)
