"""Masked actor/critic, initialized exactly from the full frozen BC policy or randomly.

``allow_stop=False`` keeps the six-action output but masks STOP as illegal, so the policy only
chooses camera movements; episodes still end by the shared confidence and budget rules.
``belief_state=True`` (methodology v3) uses the 531-d input [embedding 512, fused class
probabilities 6, fused entropy 1, current view 6, history 6], the same order as belief-state BC.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from policy.actions import ACTIONS, ACTION_NAMES, Action
from policy.inference import PolicyState


_FIELDS = ("visual_embedding", "uncertainty", "current_view", "history_mask", "legal_action_mask")
_WIDTHS = (512, 1, 6, 6, 6)
# Belief-state tensors: the legal mask stays last (an output mask, never a network input).
_BELIEF_FIELDS = ("visual_embedding", "class_probabilities", "uncertainty", "current_view", "history_mask", "legal_action_mask")
_BELIEF_WIDTHS = (512, 6, 1, 6, 6, 6)
STOP_INDEX = ACTIONS.index(Action.STOP)


def state_widths(belief=False) -> tuple[int, ...]:
    return _BELIEF_WIDTHS if belief else _WIDTHS


def state_tensors(states, device="cpu", *, belief=False) -> tuple[torch.Tensor, ...]:
    """Batch observed states without normalization, labels, or future images."""
    states = list(states)
    if not states:
        raise ValueError("PPO requires a nonempty batch of decision states")
    fields, widths = (_BELIEF_FIELDS, _BELIEF_WIDTHS) if belief else (_FIELDS, _WIDTHS)
    legal_index = len(fields) - 1
    columns = [[] for _ in fields]
    for state in states:
        for index, (name, width) in enumerate(zip(fields, widths)):
            if name == "class_probabilities" and state.class_probabilities is None:
                raise ValueError("The belief-state PPO input needs the fused class probabilities")
            value = np.asarray([state.uncertainty] if name == "uncertainty" else getattr(state, name))
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid observed PPO state: {name}")
            if index == legal_index and (value.dtype != np.bool_ or not value.any()):
                raise ValueError("Each state must have a boolean mask with a legal action")
            columns[index].append(value)
    tensors = tuple(torch.tensor(np.stack(column), device=device,
                                 dtype=torch.bool if index == legal_index else torch.float32)
                    for index, column in enumerate(columns))
    if not all(torch.isfinite(value).all() for value in tensors[:-1]):
        raise ValueError("Observed PPO state overflows float32")
    return tensors


class ActorCritic(nn.Module):
    """Share the BC 128-unit hidden representation with a zero-initialized critic."""

    def __init__(self, *, embedding_mean=None, embedding_std=None, allow_stop=True, belief_state=False):
        super().__init__()
        if not isinstance(allow_stop, bool) or not isinstance(belief_state, bool):
            raise ValueError("allow_stop and belief_state must be boolean")
        self.belief_state = belief_state
        # A plain attribute, not a buffer: the state dict stays identical in both modes and
        # checkpoints record the flag next to it.
        self.allow_stop = allow_stop
        mean = torch.zeros(512) if embedding_mean is None else torch.as_tensor(embedding_mean)
        std = torch.ones(512) if embedding_std is None else torch.as_tensor(embedding_std)
        mean, std = mean.detach().to(dtype=torch.float32).clone(), std.detach().to(dtype=torch.float32).clone()
        if (mean.shape != (512,) or std.shape != (512,)
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or not (std > 0).all()):
            raise ValueError("Invalid PPO embedding normalization")
        self.register_buffer("embedding_mean", mean)
        self.register_buffer("embedding_std", std)
        self.actor = nn.Sequential(nn.Linear(531 if belief_state else 525, 128), nn.ReLU(), nn.Linear(128, len(ACTIONS)))
        self.value_head = nn.Linear(128, 1)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    @classmethod
    def from_random(cls, *, embedding_mean, embedding_std, allow_stop=True, belief_state=False) -> "ActorCritic":
        """Default PyTorch initialization of the same actor, drawn from the current torch RNG.

        ``train_ppo`` seeds that RNG with the run seed first, so the weights are deterministic.
        Construction draws exactly what ``from_bc`` draws, so both modes continue from the
        same RNG state. Normalization comes from the caller (the training feature bank).
        """
        return cls(embedding_mean=embedding_mean, embedding_std=embedding_std, allow_stop=allow_stop, belief_state=belief_state)

    @classmethod
    def from_bc(cls, checkpoint_path, *, allow_stop=True, belief_state=False) -> "ActorCritic":
        """Load only the compatible full 525→128→6 (or 531→128→6 belief) BC actor and fixed buffers."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and bool(checkpoint.get("belief_state", False)) != belief_state:
            raise ValueError("BC checkpoint and PPO disagree on the policy state (525-d vs 531-d belief state)")
        if (not isinstance(checkpoint, dict) or checkpoint.get("architecture") != "bc_mlp"
                or checkpoint.get("variant") != "full"
                or type(checkpoint.get("hidden_dim")) is not int or checkpoint.get("hidden_dim") != 128
                or checkpoint.get("action_names") != list(ACTION_NAMES)):
            raise ValueError("PPO requires a full 525→128→6 BC checkpoint with shared action order")
        try:
            for name in ("embedding_mean", "embedding_std"):
                value = checkpoint[name]
                if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
                    raise ValueError(f"Invalid BC normalization buffer: {name}")
            model = cls(embedding_mean=checkpoint["embedding_mean"],
                        embedding_std=checkpoint["embedding_std"], allow_stop=allow_stop, belief_state=belief_state)
            weights = checkpoint["model_state"]
            expected = model.actor.state_dict()
            if not isinstance(weights, dict) or set(weights) != {f"network.{key}" for key in expected}:
                raise ValueError("Invalid BC actor state structure")
            actor_state = {}
            for name, target in expected.items():
                value = weights[f"network.{name}"]
                if (not isinstance(value, torch.Tensor) or value.shape != target.shape
                        or value.dtype != target.dtype or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid BC actor parameter: {name}")
                actor_state[name] = value
            model.actor.load_state_dict(actor_state)
        except (KeyError, TypeError, RuntimeError) as exc:
            raise ValueError("Invalid BC actor checkpoint") from exc
        return model

    def effective_mask(self, legal_action_mask):
        """The protocol's legal actions, minus STOP when learned stopping is disabled."""
        if self.allow_stop:
            return legal_action_mask
        mask = legal_action_mask.clone()
        mask[..., STOP_INDEX] = False
        if not mask.any(dim=-1).all():
            raise ValueError("No legal camera movement remains while learned STOP is disabled")
        return mask

    def forward(self, *inputs):
        """Normalize the observed embedding once and mask illegal action logits.

        Inputs are the ``state_tensors`` of this model's state: (embedding, uncertainty, current
        view, history, legal mask), or with ``belief_state`` (embedding, class probabilities,
        uncertainty, current view, history, legal mask).
        """
        fields, widths = (_BELIEF_FIELDS, _BELIEF_WIDTHS) if self.belief_state else (_FIELDS, _WIDTHS)
        if len(inputs) != len(fields):
            raise ValueError(f"PPO expects {len(fields)} observed tensors for this policy state")
        embedding, legal_action_mask = inputs[0], inputs[-1]
        count = embedding.shape[0] if isinstance(embedding, torch.Tensor) and embedding.ndim == 2 else 0
        if count <= 0:
            raise ValueError("PPO requires batched observations")
        for index, (name, value, width) in enumerate(zip(fields, inputs, widths)):
            if (not isinstance(value, torch.Tensor) or value.shape != (count, width)
                    or value.device != self.embedding_mean.device or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid observed PPO tensor: {name}")
            expected_dtype = torch.bool if index == len(fields) - 1 else self.actor[0].weight.dtype
            if value.dtype != expected_dtype:
                raise ValueError(f"Invalid observed PPO tensor dtype: {name}")
        if not legal_action_mask.any(dim=-1).all():
            raise ValueError("Each state must contain a legal action")
        normalized = (embedding - self.embedding_mean) / self.embedding_std
        if self.belief_state:
            probabilities, uncertainty, current_view, history_mask = inputs[1:5]
            features = torch.cat((normalized, probabilities, uncertainty, current_view, history_mask), dim=-1)
        else:
            uncertainty, current_view, history_mask = inputs[1:4]
            # BC concatenates current_view before uncertainty despite the forward argument order.
            features = torch.cat((normalized, current_view, uncertainty, history_mask), dim=-1)
        hidden = self.actor[1](self.actor[0](features))
        logits, values = self.actor[2](hidden), self.value_head(hidden).squeeze(-1)
        if not torch.isfinite(logits).all() or not torch.isfinite(values).all():
            raise ValueError("Non-finite PPO actor or critic output")
        return logits.masked_fill(~self.effective_mask(legal_action_mask), float("-inf")), values

    def select(self, state: PolicyState) -> Action:
        """Greedy deployment using the same observation and named action contract."""
        with torch.inference_mode():
            logits, _ = self(*state_tensors([state], device=self.embedding_mean.device, belief=self.belief_state))
        return ACTIONS[int(logits[0].argmax())]
