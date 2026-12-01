"""BC action-logit scaffold with configurable state-input ablations."""

import torch
from torch import nn

from policy.actions import ACTIONS


class BehavioralCloningModel(nn.Module):
    """Score discrete actions from a batched Phase 1 state."""

    def __init__(
        self,
        embedding_dim: int,
        current_view_dim: int,
        history_dim: int,
        num_actions: int = len(ACTIONS),
        *,
        use_uncertainty: bool = True,
        use_history: bool = True,
        hidden_dim: int = 32,
        use_probabilities: bool = False,
        probability_dim: int = 6,
    ) -> None:
        super().__init__()
        if num_actions != len(ACTIONS):
            raise ValueError("num_actions must match the Phase 1 action list")
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        self.use_uncertainty = use_uncertainty
        self.use_history = use_history
        self.use_probabilities = use_probabilities
        self.num_actions = num_actions
        input_dim = embedding_dim + current_view_dim + int(use_uncertainty)
        if use_history:
            input_dim += history_dim
        if use_probabilities:
            input_dim += probability_dim
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_actions))

    def forward(
        self,
        embedding: torch.Tensor,
        uncertainty: torch.Tensor,
        current_view: torch.Tensor,
        history_mask: torch.Tensor,
        legal_action_mask: torch.Tensor,
        class_probabilities: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return action logits with illegal actions masked for every variant.

        The 525-d input is [embedding, current view, entropy, history]. The 531-d belief input
        (``use_probabilities``) is [embedding, fused class probabilities, entropy, current view,
        history], the order the belief-state PPO actor uses too.
        """
        if self.use_probabilities:
            if class_probabilities is None:
                raise ValueError("The belief-state model needs the fused class probabilities")
            features = [embedding, class_probabilities]
            if self.use_uncertainty:
                features.append(uncertainty)
            features.append(current_view)
            if self.use_history:
                features.append(history_mask)
        else:
            features = [embedding, current_view]
            if self.use_uncertainty:
                features.append(uncertainty)
            if self.use_history:
                features.append(history_mask)
        action_logits = self.network(torch.cat(features, dim=-1))
        if legal_action_mask.dtype != torch.bool or legal_action_mask.shape != action_logits.shape:
            raise ValueError("legal_action_mask must be boolean and match action_logits")
        if not legal_action_mask.any(dim=-1).all():
            raise ValueError("Each state must contain a legal action")
        return action_logits.masked_fill(~legal_action_mask, float("-inf"))
