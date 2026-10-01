"""Behavioral Cloning model definition; training is a later milestone."""

import torch
from torch import nn


class BehavioralCloningModel(nn.Module):
    """Score discrete viewpoints from embedding, uncertainty, and history."""

    def __init__(self, embedding_dim: int, number_of_views: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim + 1 + number_of_views, 32),
            nn.ReLU(),
            nn.Linear(32, number_of_views),
        )

    def forward(
        self, embedding: torch.Tensor, uncertainty: torch.Tensor, history_mask: torch.Tensor
    ) -> torch.Tensor:
        """Return unnormalized viewpoint scores for a batch."""
        features = torch.cat((embedding, uncertainty, history_mask), dim=-1)
        return self.network(features)
