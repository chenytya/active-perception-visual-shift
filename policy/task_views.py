"""Observed-only task actors and frozen keystructure inspection episodes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from policy.actions import ACTIONS, ACTION_NAMES
from policy.ppo import ActorCritic, state_tensors
from simulation.offline_ppo_environment import PPOEpisode
from vision.dataset import CLASS_NAMES, CONDITIONS, VIEW_IDS

TASKS = ("IDENTIFY", "INSPECT_FEATURE")
FEATURE_TARGETS = dict(mug="handle", bottle="mouth/cap region", can="top/lid surface",
                       bowl="opening/interior", camera="lens", laptop="keyboard")


def _task(task):
    if task not in TASKS:
        raise ValueError("Unknown task")
    return TASKS.index(task)


def task_state_tensors(states, tasks, conditioned, device="cpu"):
    """Append known task features while keeping the legal mask last."""
    states, tasks = list(states), list(tasks)
    if type(conditioned) is not bool or len(states) != len(tasks):
        raise ValueError("Task batch and conditioning flag are invalid")
    observed = state_tensors(states, device)
    features = torch.zeros((len(tasks), 2), dtype=torch.float32, device=device)
    for row, task in enumerate(tasks):
        index = _task(task)
        if conditioned:
            features[row, index] = 1.
    return (*observed[:-1], features, observed[-1])


class TaskActorCritic(ActorCritic):
    """Both variants use the same 527→128→6 capacity."""

    def __init__(self, conditioned=True, *, embedding_mean=None, embedding_std=None):
        if type(conditioned) is not bool:
            raise ValueError("conditioned must be boolean")
        super().__init__(embedding_mean=embedding_mean, embedding_std=embedding_std)
        self.conditioned = conditioned
        self.actor[0] = nn.Linear(527, 128)

    @classmethod
    def from_ppo(cls, checkpoint, conditioned):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (not isinstance(saved, dict) or saved.get("architecture") != "bc_initialized_actor_critic"
                or saved.get("hidden_dim") != 128 or saved.get("action_names") != list(ACTION_NAMES)):
            raise ValueError("Task actor requires a compatible selected PPO checkpoint")
        old = ActorCritic()
        try:
            old.load_state_dict(saved["model_state_dict"])
        except (KeyError, TypeError, RuntimeError) as error:
            raise ValueError("Invalid PPO checkpoint state") from error
        if not all(torch.isfinite(value).all() for value in old.state_dict().values()) or not (old.embedding_std > 0).all():
            raise ValueError("Invalid PPO checkpoint parameters")
        model = cls(conditioned, embedding_mean=old.embedding_mean, embedding_std=old.embedding_std)
        with torch.no_grad():
            model.actor[0].weight.zero_()
            model.actor[0].weight[:, :525].copy_(old.actor[0].weight)
            model.actor[0].bias.copy_(old.actor[0].bias)
            model.actor[2].load_state_dict(old.actor[2].state_dict())
        return model

    def forward(self, embedding, uncertainty, current_view, history_mask, task_features, legal_action_mask):
        count = embedding.shape[0] if isinstance(embedding, torch.Tensor) and embedding.ndim == 2 else 0
        inputs = (embedding, uncertainty, current_view, history_mask, task_features, legal_action_mask)
        for index, (value, width) in enumerate(zip(inputs, (512, 1, 6, 6, 2, 6))):
            dtype = torch.bool if index == 5 else self.actor[0].weight.dtype
            if (count <= 0 or not isinstance(value, torch.Tensor) or value.shape != (count, width)
                    or value.dtype != dtype or value.device != self.embedding_mean.device
                    or not torch.isfinite(value).all()):
                raise ValueError("Invalid observed task tensor")
        if not legal_action_mask.any(dim=-1).all():
            raise ValueError("Each state must contain a legal action")
        if self.conditioned:
            if not (((task_features == 0) | (task_features == 1)).all() and (task_features.sum(-1) == 1).all()):
                raise ValueError("Conditioned task features must be one-hot")
        elif torch.count_nonzero(task_features):
            raise ValueError("Agnostic task features must be zero")
        normalized = (embedding - self.embedding_mean) / self.embedding_std
        observed = torch.cat((normalized, current_view, uncertainty, history_mask), -1)
        # Preserve the original 525-column multiplication, including rounding,
        # so adding zero task columns reproduces the selected PPO logits exactly.
        first = self.actor[0]
        shared = torch.nn.functional.linear(observed, first.weight[:, :525], first.bias)
        task_term = torch.nn.functional.linear(task_features, first.weight[:, 525:], None)
        hidden = self.actor[1](shared + task_term)
        logits, values = self.actor[2](hidden), self.value_head(hidden).squeeze(-1)
        if not torch.isfinite(logits).all() or not torch.isfinite(values).all():
            raise ValueError("Non-finite task actor or critic output")
        return logits.masked_fill(~legal_action_mask, -float("inf")), values

    def select(self, state, task):
        with torch.inference_mode():
            logits, _ = self(*task_state_tensors([state], [task], self.conditioned, self.embedding_mean.device))
        return ACTIONS[int(logits[0].argmax())]


def load_feature_labels(path, bank=None, *, expected_groups=84, verify_sources=False):
    """Validate frozen image-level labels; return only reward lookup values."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or type(payload.get("schema_version")) is not int
            or payload["schema_version"] != 1 or payload.get("view_ids") != list(VIEW_IDS)
            or payload.get("targets") != FEATURE_TARGETS
            or not isinstance(payload.get("bank_fingerprint"), str)
            or not payload["bank_fingerprint"]):
        raise ValueError("Invalid frozen feature label contract")
    if bank is not None and payload["bank_fingerprint"] != getattr(bank, "fingerprint", None):
        raise ValueError("Feature labels bank fingerprint mismatch")
    if verify_sources and bank is None:
        raise ValueError("Source verification requires a feature bank")
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or (expected_groups is not None and len(records) != expected_groups):
        raise ValueError("Feature labels require the registered number of records")
    groups = {} if bank is None else {g["group_id"]: g for g in bank.groups}
    labels = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid label record")
        group_id, visible, hashes = record.get("group_id"), record.get("visible"), record.get("source_image_sha256")
        if (not isinstance(group_id, str) or not group_id or group_id in labels
                or not isinstance(visible, list) or len(visible) != 6
                or any(type(v) not in (int, bool) or v not in (0, 1) for v in visible)
                or not isinstance(hashes, list) or len(hashes) != 6
                or any(not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in hashes)
                or record.get("split") not in ("train", "val", "test")
                or record.get("class_name") not in CLASS_NAMES or record.get("condition") not in CONDITIONS
                or (record.get("split") != "test" and record.get("condition") != "iid_normal")):
            raise ValueError("Invalid frozen feature label fields")
        if (not isinstance(record.get("instance_id"), str) or not record["instance_id"]
                or type(record.get("start_index")) is not int or record["start_index"] != 0
                or record.get("target") != FEATURE_TARGETS[record["class_name"]]):
            raise ValueError("Invalid feature label scene or target")
        images = record.get("images")
        if (not isinstance(images, list) or len(images) != 6
                or any(not isinstance(image, dict) or image.get("view_id") != view
                       or image.get("sha256") != digest or not isinstance(image.get("path"), str)
                       or not image["path"] for image, view, digest in zip(images, VIEW_IDS, hashes))):
            raise ValueError("Feature label image mapping mismatch")
        if group_id in groups:
            group = groups[group_id]
            if any(record[key] != group[key] for key in ("class_name", "split", "condition", "instance_id", "start_index")):
                raise ValueError("Feature label source metadata mismatch")
            if verify_sources:
                for image, labelled, expected in zip(group["images"], images, hashes):
                    source = (Path(group["source_root"]) / image).resolve()
                    if source != Path(labelled["path"]).resolve():
                        raise ValueError("Feature label source image path mismatch")
                    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                        raise ValueError("Feature label source image hash mismatch")
        labels[group_id] = tuple(bool(v) for v in visible)
    if bank is not None and not set(groups) <= set(labels):
        raise ValueError("Feature labels do not cover the supplied bank")
    if expected_groups == 84:
        counts = {split: sum(r["split"] == split for r in records) for split in ("train", "val", "test")}
        if counts != {"train": 36, "val": 12, "test": 36}:
            raise ValueError("Feature pilot requires 36 train, 12 val and 36 test scenes")
    return labels


class TaskEpisode(PPOEpisode):
    """GT labels affect terminal rewards only, never decisions or early gates."""

    def __init__(self, bank, index, protocol, labels, task, cost_weight=.02):
        _task(task)
        if any(g["split"] not in ("train", "val", "test") for g in bank.groups):
            raise ValueError("Unknown task episode split")
        if not math.isfinite(cost_weight) or cost_weight < 0:
            raise ValueError("cost_weight must be finite and nonnegative")
        from policy.offline import OfflineEpisode
        self._episode = OfflineEpisode(bank, index, protocol)
        self.cost_weight, self.task = float(cost_weight), task
        visible = labels[self._episode.group["group_id"]]
        if len(visible) != 6 or any(type(v) not in (bool, int) or v not in (0, 1) for v in visible):
            raise ValueError("Feature visibility must have six binary values")
        self._visible = tuple(bool(v) for v in visible)
        self._started = self._done = False
        self._trace = []
        self._total_m = self._total_normalized = 0.

    def _gate(self):
        if len(self._episode.visited) >= self._episode.protocol.max_views:
            return "budget_exhausted"
        if self.task == "IDENTIFY" and self._episode.output.uncertainty <= self._episode.protocol.stop_threshold:
            return "confidence_threshold"
        return None

    def _finish(self, reason):
        _, record = super()._finish(reason)
        correct = record["prediction"] == record["class_index"]
        feature_success = any(self._visible[v] for v in self._episode.visited)
        success = correct if self.task == "IDENTIFY" else feature_success
        record.update(task=self.task, success=bool(success), feature_success=bool(feature_success),
                      class_correct=bool(correct), unreachable=not any(self._visible),
                      feature_unreachable=not any(self._visible),
                      utility=float(success) - self.cost_weight * record["total_cost_normalized"])
        return float(success), record


def run_task_episode(policy, bank, index, protocol, labels, task, cost_weight=.02):
    env = TaskEpisode(bank, index, protocol, labels, task, cost_weight)
    state, info = env.reset()
    total = info["reward"]
    while not info["done"]:
        state, reward, _, info = env.step(policy.select(state, task))
        total += reward
    record = info["record"]
    record["episode_return"] = float(total)
    return record
