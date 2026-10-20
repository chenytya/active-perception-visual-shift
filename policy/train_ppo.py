"""CPU on-policy PPO from a frozen BC actor or a random actor, with complete replay episodes.

``init`` chooses the actor initialization (``bc``: the Full BC checkpoint; ``random``: the same
architecture with default initialization and embedding normalization from the training bank,
no BC dependency). ``allow_stop`` false masks STOP so the policy only moves the camera.
Everything else (state, reward, algorithm, selection) is shared by all four combinations.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import zipfile

import numpy as np
import torch
from torch.distributions import Categorical

from evaluation.bc_report import summarize_episodes
from policy.actions import ACTIONS, ACTION_NAMES
from policy.offline import EpisodeProtocol, OfflineEpisode, run_episode
from policy.ppo import ActorCritic, state_tensors, state_widths
from simulation.offline_ppo_environment import PPOEpisode


DEFAULT_CONFIG = dict(updates=50, episodes_per_update=256, ppo_epochs=4, minibatch_size=128,
                      lr=.0001, gamma=1., gae_lambda=.95, clip_range=.2, value_coef=.5,
                      entropy_coef=.01, max_grad_norm=.5, target_kl=.02, cost_weight=.02,
                      eval_interval=5, cpu_threads=4, init="bc", allow_stop=True, belief_state=False)
INIT_MODES = ("bc", "random")
ARCHITECTURES = {"bc": "bc_initialized_actor_critic", "random": "random_initialized_actor_critic"}
EMBEDDING_STD_FLOOR = 1e-4      # the BC default (policy.train_bc.DEFAULT_CONFIG)
ARTIFACTS = ("initial.pt", "best.pt", "last.pt", "metrics.csv", "training.log",
             "train_rollouts.jsonl", "validation_episodes.jsonl", "run_recipe.json", "status.json")
CODE_DEPENDENCIES = ("policy/train_ppo.py", "policy/ppo.py", "policy/train_bc.py",
                     "policy/behavioral_cloning.py", "simulation/offline_ppo_environment.py",
                     "policy/offline.py", "policy/actions.py", "policy/inference.py",
                     "policy/feature_bank.py", "simulation/camera_views.py", "vision/inference.py",
                     "vision/uncertainty.py", "evaluation/bc_report.py", "vision/calibration.py")


def validate_config(config):
    if not isinstance(config, dict) or set(config) - set(DEFAULT_CONFIG):
        raise ValueError("Unknown or invalid PPO training configuration")
    cfg = DEFAULT_CONFIG | config
    if cfg["init"] not in INIT_MODES:
        raise ValueError(f"init must be one of {INIT_MODES}")
    if not isinstance(cfg["allow_stop"], bool) or not isinstance(cfg["belief_state"], bool):
        raise ValueError("allow_stop and belief_state must be boolean")
    for name in ("updates", "episodes_per_update", "ppo_epochs", "minibatch_size", "eval_interval", "cpu_threads"):
        if type(cfg[name]) is not int or cfg[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name in set(DEFAULT_CONFIG) - {"updates", "episodes_per_update", "ppo_epochs", "minibatch_size", "eval_interval",
                                       "cpu_threads", "init", "allow_stop", "belief_state"}:
        value = cfg[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"{name} must be a finite number")
    for name in ("lr", "clip_range", "max_grad_norm", "target_kl"):
        if cfg[name] <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("value_coef", "entropy_coef", "cost_weight"):
        if cfg[name] < 0:
            raise ValueError(f"{name} must be nonnegative")
    if cfg["gamma"] != 1.:
        raise ValueError("gamma must equal 1 for the registered undiscounted utility")
    if not 0 <= cfg["gae_lambda"] <= 1 or not 0 < cfg["clip_range"] < 1:
        raise ValueError("gae_lambda must lie in [0,1] and clip_range in (0,1)")
    return cfg


def compute_gae(rewards, values, dones, *, gamma=1., gae_lambda=.95):
    """Terminal bootstrap is zero; a done boundary separates adjacent episodes."""
    rewards, values = torch.as_tensor(rewards, dtype=torch.float32), torch.as_tensor(values, dtype=torch.float32)
    dones = torch.as_tensor(dones, dtype=torch.bool)
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError("GAE requires matching one-dimensional rewards, values and done flags")
    if not torch.isfinite(rewards).all() or not torch.isfinite(values).all():
        raise ValueError("GAE rewards and values must be finite")
    if rewards.numel() and not bool(dones[-1]):
        raise ValueError("PPO rollouts must end with a complete terminal episode")
    advantages = torch.zeros_like(values)
    advantage = torch.zeros((), dtype=values.dtype)
    for index in reversed(range(len(rewards))):
        continues = float(not bool(dones[index]))
        next_value = values[index + 1] if index + 1 < len(values) else 0.
        delta = rewards[index] + gamma * continues * next_value - values[index]
        advantage = delta + gamma * gae_lambda * continues * advantage
        advantages[index] = advantage
    return advantages, advantages + values


def ppo_surrogate_loss(log_probs, old_log_probs, advantages, clip_range):
    ratio = (log_probs - old_log_probs.detach()).exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("Non-finite PPO probability ratio")
    return -torch.minimum(ratio * advantages,
                          ratio.clamp(1 - clip_range, 1 + clip_range) * advantages).mean()


def _distribution(model, inputs):
    logits, values = model(*inputs)
    legal = model.effective_mask(inputs[-1])
    if (not torch.isfinite(logits[legal]).all() or not torch.isneginf(logits[~legal]).all()
            or not torch.isfinite(values).all()):
        raise FloatingPointError("Non-finite PPO legal logits or values, or a changed legal mask")
    return Categorical(logits=logits), values


def collect_rollouts(model, bank, protocol, cfg, rng):
    """Uniform scene sampling with replacement; only observed tensors reach the model."""
    if not bank.groups or any(group["split"] != "train" for group in bank.groups):
        raise ValueError("PPO collection requires a nonempty training split")
    model.eval()
    inputs, actions, log_probs, values, rewards, dones = [], [], [], [], [], []
    records, episode_returns, zero_action_episodes = [], [], 0
    with torch.no_grad():
        for index in rng.integers(len(bank.groups), size=cfg["episodes_per_update"]):
            env = PPOEpisode(bank, int(index), protocol, cfg["cost_weight"])
            state, info = env.reset()
            episode_return, decisions = float(info["reward"]), 0
            done = bool(info["done"])
            while not done:
                tensors = state_tensors([state], device="cpu", belief=cfg["belief_state"])
                distribution, value = _distribution(model, tensors)
                selected = distribution.sample()
                action = int(selected.item())
                if not bool(model.effective_mask(tensors[-1])[0, action]):
                    raise RuntimeError("PPO sampled an illegal action")
                inputs.append(tuple(tensor.detach().clone() for tensor in tensors))
                actions.append(action)
                log_probs.append(float(distribution.log_prob(selected).item()))
                values.append(float(value.item()))
                state, reward, done, info = env.step(ACTIONS[action])
                if not math.isfinite(reward):
                    raise FloatingPointError("Non-finite PPO reward")
                rewards.append(float(reward))
                dones.append(bool(done))
                episode_return += float(reward)
                decisions += 1
            if info["record"] is None:
                raise RuntimeError("Terminal PPO episode must retain its complete record")
            records.append(info["record"])
            episode_returns.append(episode_return)
            zero_action_episodes += decisions == 0
    widths = state_widths(cfg["belief_state"])
    batch_inputs = (tuple(torch.cat([item[i] for item in inputs]) for i in range(len(widths))) if inputs
                    else tuple(torch.empty((0, width), dtype=torch.bool if i == len(widths) - 1 else torch.float32)
                               for i, width in enumerate(widths)))
    old_values = torch.tensor(values, dtype=torch.float32)
    advantages, returns = compute_gae(rewards, old_values, dones, gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"])
    return dict(inputs=batch_inputs, actions=torch.tensor(actions, dtype=torch.long),
                old_log_probs=torch.tensor(log_probs, dtype=torch.float32), old_values=old_values,
                advantages=advantages, returns=returns, records=records,
                episode_returns=episode_returns, zero_action_episodes=zero_action_episodes)


def optimize_rollout(model, optimizer, rollout, cfg):
    """Freeze behavior values; normalize advantages across all legal decision states."""
    count = len(rollout["actions"])
    stats = dict(optimizer_steps=0, policy_loss=0., value_loss=0., entropy=0.,
                 gradient_norm=0., post_update_kl=0., kl_stopped=False)
    if not count:
        return stats
    old_log_probs = rollout["old_log_probs"].detach().clone()
    advantages = rollout["advantages"].detach()
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    returns = rollout["returns"].detach()
    model.train()
    totals = {key: 0. for key in ("policy_loss", "value_loss", "entropy", "gradient_norm")}
    for _ in range(cfg["ppo_epochs"]):
        order = torch.randperm(count)
        for start in range(0, count, cfg["minibatch_size"]):
            indices = order[start:start + cfg["minibatch_size"]]
            batch = tuple(tensor[indices] for tensor in rollout["inputs"])
            distribution, values = _distribution(model, batch)
            log_probs = distribution.log_prob(rollout["actions"][indices])
            policy_loss = ppo_surrogate_loss(log_probs, old_log_probs[indices], advantages[indices], cfg["clip_range"])
            value_loss = torch.nn.functional.mse_loss(values, returns[indices])
            entropy = distribution.entropy().mean()
            loss = policy_loss + cfg["value_coef"] * value_loss - cfg["entropy_coef"] * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(tensor).all() for tensor in model.state_dict().values()):
                raise FloatingPointError("Non-finite PPO model parameters")
            stats["optimizer_steps"] += 1
            for key, value in zip(totals, (policy_loss, value_loss, entropy, norm)):
                totals[key] += float(value.detach())
            # The critic shares actor features, so measure actual policy change
            # after every joint step over the entire frozen behavior batch.
            with torch.no_grad():
                current, _ = _distribution(model, rollout["inputs"])
                log_ratio = current.log_prob(rollout["actions"]) - old_log_probs
                kl = (log_ratio.exp() - 1 - log_ratio).mean()
                if not torch.isfinite(kl):
                    raise FloatingPointError("Non-finite post-update PPO KL")
                stats["post_update_kl"] = float(kl)
            if stats["post_update_kl"] > cfg["target_kl"]:
                stats["kl_stopped"] = True
                break
        if stats["kl_stopped"]:
            break
    stats.update({key: value / stats["optimizer_steps"] for key, value in totals.items()})
    model.eval()
    return stats


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _payload_hash(payload):
    """Hash checkpoint tensors and metadata independently of the zip serialization."""
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(b"tensor" + str(array.shape).encode() + array.dtype.str.encode() + array.tobytes())
        elif isinstance(value, dict):
            digest.update(b"dict")
            for key in sorted(value, key=repr):
                visit(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            digest.update(type(value).__name__.encode() + str(len(value)).encode())
            for item in value:
                visit(item)
        elif isinstance(value, bytes):
            digest.update(b"bytes" + str(len(value)).encode() + value)
        else:
            digest.update(type(value).__name__.encode() + json.dumps(value, allow_nan=False).encode())

    visit({key: value for key, value in payload.items() if key != "integrity_sha256"})
    return digest.hexdigest()


def _atomic_bytes(path, content):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch_save(payload, path):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    _atomic_bytes(path, buffer.getvalue())


def _write_json(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _bank_identity(bank, split):
    if not bank.groups or any(group["split"] != split for group in bank.groups):
        raise ValueError(f"PPO requires a nonempty single {split} split")
    fingerprint = getattr(bank, "fingerprint", None)
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("PPO bank requires a source fingerprint")
    digest = hashlib.sha256()
    digest.update(_sha_json(bank.groups).encode())
    for name, width in (("probabilities", (6, 6)), ("embeddings", (6, 512)), ("positions", (6, 3)), ("radii", ())):
        array = np.ascontiguousarray(getattr(bank, name))
        if array.shape != (len(bank.groups), *width) or not np.isfinite(array).all():
            raise ValueError(f"Invalid PPO bank {name}")
        digest.update(name.encode() + str(array.shape).encode() + array.dtype.str.encode() + array.tobytes())
    if (np.any(bank.radii <= 0) or np.any(bank.probabilities < 0)
            or not np.allclose(bank.probabilities.sum(axis=-1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Invalid PPO bank probabilities or radii")
    return dict(fingerprint=fingerprint, content_sha256=digest.hexdigest(), groups=len(bank.groups), split=split)


def embedding_normalization(bank, std_floor=EMBEDDING_STD_FLOOR):
    """Per-dimension mean and floored SD over every view embedding of the training bank.

    Used by ``init=random`` in place of the BC checkpoint's normalization (which BC computes
    over its demonstration states with the same floor).
    """
    values = np.asarray(bank.embeddings, dtype=np.float64).reshape(-1, 512)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Embedding normalization needs finite training embeddings")
    return (torch.from_numpy(values.mean(axis=0).astype(np.float32)),
            torch.from_numpy(np.maximum(values.std(axis=0), std_floor).astype(np.float32)))


def _normalization_sha(normalization):
    mean, std = (torch.as_tensor(v, dtype=torch.float32) for v in normalization)
    return hashlib.sha256(mean.numpy().tobytes() + std.numpy().tobytes()).hexdigest()


def _initialization(cfg, bc, normalization=None):
    """Record how the actor starts, whether a BC checkpoint is a dependency, and the normalization."""
    shared = None if normalization is None else dict(embedding_normalization="shared (fixed by the caller)",
                                                     embedding_normalization_sha256=_normalization_sha(normalization))
    if cfg["init"] == "bc":
        if bc is None:
            raise ValueError("init=bc requires a Full BC checkpoint")
        return dict(init="bc", bc_checkpoint_dependency=True, bc_checkpoint_sha256=_sha_file(bc),
                    embedding_normalization="bc_checkpoint") | (shared or {})
    if bc is not None:
        raise ValueError("init=random must not receive a BC checkpoint")
    return dict(init="random", bc_checkpoint_dependency=False, bc_checkpoint_sha256=None,
                embedding_normalization="training_bank_all_views", embedding_std_floor=EMBEDDING_STD_FLOOR) | (shared or {})


def _recipe(train, val, bc, seed, protocol, cfg, identity, normalization=None):
    train_identity, val_identity = _bank_identity(train, "train"), _bank_identity(val, "val")
    for field in ("instance_id", "source_uid", "source_sha256", "geometry_sha256"):
        a = {group[field] for group in train.groups if group.get(field)}
        b = {group[field] for group in val.groups if group.get(field)}
        if a & b:
            raise ValueError(f"PPO train/val identity overlap via {field}; splits must be disjoint")
    root = Path(__file__).resolve().parents[1]
    initialization = _initialization(cfg, bc, normalization)
    return dict(schema_version=1, seed=seed, config=cfg, identity=identity, protocol=asdict(protocol),
                train=train_identity, val=val_identity, bc_checkpoint_sha256=initialization["bc_checkpoint_sha256"],
                initialization=initialization,
                action_names=list(ACTION_NAMES), code_sha256={name: _sha_file(root / name) for name in CODE_DEPENDENCIES},
                runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                             platform=platform.platform(), device="cpu"))


def _evaluate(model, bank, protocol, cost_weight, seed, update):
    model.eval()
    records = [dict(run_episode(OfflineEpisode(bank, index, protocol), model),
                    method="ppo", policy_seed=seed, update=update) for index in range(len(bank.groups))]
    measured = summarize_episodes(records, protocol.stop_threshold)[0]
    metrics = {key: measured[key] for key in ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized")}
    metrics["wrong_policy_stop_count"] = sum(record["termination_reason"] == "policy_stop"
                                              and record["prediction"] != record["class_index"] for record in records)
    metrics["utility"] = metrics["accuracy"] - cost_weight * metrics["mean_cost_normalized"]
    return metrics, records


def _selection_key(metrics, update):
    return metrics["utility"], metrics["accuracy"], -metrics["mean_views"], -update


def _snapshot(model, *, cfg, seed, identity, recipe_hash, update):
    return dict(architecture=ARCHITECTURES[cfg["init"]], model_state_dict={key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()}, hidden_dim=128, action_names=list(ACTION_NAMES),
                config=cfg, seed=seed, identity=identity, recipe_sha256=recipe_hash, update=update,
                init=cfg["init"], allow_stop=cfg["allow_stop"])


def _snapshot_bytes(snapshot):
    buffer = io.BytesIO()
    torch.save(snapshot, buffer)
    return buffer.getvalue()


def _save_history(output, history, rollout_records, validation_records):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    _atomic_bytes(output / "metrics.csv", buffer.getvalue().encode())
    for name, records in (("train_rollouts.jsonl", rollout_records), ("validation_episodes.jsonl", validation_records)):
        _atomic_bytes(output / name, "".join(json.dumps(record, allow_nan=False) + "\n" for record in records).encode())


def _metric_row(update, stats, metrics=None, rollout=None):
    row = dict(update=update, episodes=0 if rollout is None else len(rollout["records"]),
               decisions=0 if rollout is None else len(rollout["actions"]),
               zero_action_episodes=0 if rollout is None else rollout["zero_action_episodes"],
               mean_episode_return=None if rollout is None else float(np.mean(rollout["episode_returns"])), **stats)
    for key in ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized", "wrong_policy_stop_count", "utility"):
        row["val_" + key] = None if metrics is None else metrics[key]
    return row


def train_ppo(train_bank, val_bank, bc_checkpoint, output_dir, *, seed, protocol, config, identity, normalization=None):
    """Train one registered CPU experiment; resume only durable complete updates.

    ``bc_checkpoint`` is the Full BC checkpoint for ``init=bc`` and must be None for ``init=random``.
    ``normalization`` (mean, std) fixes the embedding standardization for every variant (the shared
    policy normalization); a BC checkpoint must then carry exactly the same statistics.
    """
    cfg = validate_config(config)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    if not isinstance(protocol, EpisodeProtocol) or not isinstance(identity, dict):
        raise ValueError("PPO requires EpisodeProtocol and a JSON source identity dictionary")
    try:
        recipe = _recipe(train_bank, val_bank, bc_checkpoint, seed, protocol, cfg, identity, normalization)
        recipe_hash = _sha_json(recipe)
    except (TypeError, OverflowError) as error:
        raise ValueError("PPO source identity and recipe must contain finite JSON values") from error
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    recipe_path, last_path, summary_path = output / "run_recipe.json", output / "last.pt", output / "summary.json"
    if recipe_path.exists():
        if _read_json(recipe_path) != recipe:
            raise ValueError("PPO training recipe mismatch")
    else:
        if any(output.iterdir()):
            raise FileExistsError("PPO output contains files without a valid run recipe")
        _write_json(recipe_path, recipe)
    if summary_path.exists():
        summary = _read_json(summary_path)
        if summary.get("state") != "COMPLETE" or summary.get("recipe_sha256") != recipe_hash:
            raise ValueError("Invalid PPO completion recipe")
        hashes = summary.get("artifacts_sha256", {})
        if set(hashes) != set(ARTIFACTS):
            raise ValueError("Incomplete PPO completion checksum receipt")
        for name, expected in hashes.items():
            if not (output / name).is_file() or _sha_file(output / name) != expected:
                raise ValueError(f"PPO completed artifact checksum mismatch: {name}")
        if (summary.get("best_checkpoint_sha256") != hashes["best.pt"]
                or summary.get("initial_checkpoint_sha256") != hashes["initial.pt"]):
            raise ValueError("PPO checkpoint checksum receipt mismatch")
        return summary
    if not last_path.exists() and any((output / name).exists() for name in ARTIFACTS if name != "run_recipe.json"):
        raise ValueError("PPO last checkpoint is missing from a partial run; preserve the output")

    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    if cfg["init"] == "bc":
        model = ActorCritic.from_bc(bc_checkpoint, allow_stop=cfg["allow_stop"], belief_state=cfg["belief_state"]).cpu()
        if normalization is not None and (not torch.equal(model.embedding_mean, torch.as_tensor(normalization[0], dtype=torch.float32))
                                          or not torch.equal(model.embedding_std, torch.as_tensor(normalization[1], dtype=torch.float32))):
            raise ValueError("The BC checkpoint was not trained with the shared policy normalization")
    else:
        mean, std = embedding_normalization(train_bank) if normalization is None else normalization
        model = ActorCritic.from_random(embedding_mean=mean, embedding_std=std, allow_stop=cfg["allow_stop"],
                                        belief_state=cfg["belief_state"]).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    initial_mean, initial_std = model.embedding_mean.clone(), model.embedding_std.clone()
    first_update, history, rollout_records, validation_records = 0, [], [], []
    best_update, best_metrics, best_bytes, previous_best_sha = 0, None, None, None
    if last_path.exists():
        try:
            # torch.load accepts appended bytes and can ignore archive CRCs.
            # Our own saves are comment-free zip archives ending at EOCD.
            with last_path.open("rb") as stream:
                stream.seek(-22, os.SEEK_END)
                tail = stream.read()
            if tail[:4] != b"PK\x05\x06" or tail[-2:] != b"\0\0":
                raise ValueError("Invalid checkpoint archive boundary")
            with zipfile.ZipFile(last_path) as archive:
                if archive.testzip() is not None:
                    raise ValueError("Invalid checkpoint archive CRC")
            saved = torch.load(last_path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise ValueError("PPO last checkpoint checksum or serialization mismatch") from error
        if saved.get("recipe_sha256") != recipe_hash or saved.get("integrity_sha256") != _payload_hash(saved):
            raise ValueError("PPO last checkpoint recipe or checksum mismatch")
        if not (output / "initial.pt").is_file() or _sha_file(output / "initial.pt") != saved["initial_checkpoint_sha256"]:
            raise ValueError("PPO initial checkpoint checksum mismatch")
        best_bytes, previous_best_sha = saved["best_checkpoint_bytes"], saved["previous_best_checkpoint_sha256"]
        best_sha = hashlib.sha256(best_bytes).hexdigest()
        if best_sha != saved["best_checkpoint_sha256"]:
            raise ValueError("PPO durable best checkpoint checksum mismatch")
        if not (output / "best.pt").is_file() or _sha_file(output / "best.pt") not in (best_sha, previous_best_sha):
            raise ValueError("PPO best checkpoint checksum mismatch")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        first_update, history = saved["update"], saved["history"]
        rollout_records, validation_records = saved["rollout_records"], saved["validation_records"]
        best_update, best_metrics = saved["best_update"], saved["best_metrics"]
        rng.bit_generator.state = saved["rng_state"]["numpy_generator"]
        torch.set_rng_state(saved["rng_state"]["torch"].cpu())
        random.setstate(saved["rng_state"]["python"])
        if (not torch.equal(initial_mean, model.embedding_mean) or not torch.equal(initial_std, model.embedding_std)
                or type(first_update) is not int or not 0 <= first_update <= cfg["updates"]):
            raise ValueError("PPO checkpoint normalization or progress mismatch")
        # A crash after committing last.pt can leave best/history at their prior
        # committed version. All optimization progress comes solely from last.pt.
        _atomic_bytes(output / "best.pt", best_bytes)
        _save_history(output, history, rollout_records, validation_records)

    logger = logging.getLogger(f"ppo.{output.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    handler = logging.FileHandler(output / "training.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    started = time.monotonic()
    status = dict(state="INITIALIZING", seed=seed, updates=cfg["updates"], updates_completed=first_update)

    def publish(**changes):
        status.update(changes)
        status["elapsed_seconds"] = time.monotonic() - started
        _write_json(output / "status.json", status)

    def durable_save(update):
        payload = _snapshot(model, cfg=cfg, seed=seed, identity=identity, recipe_hash=recipe_hash, update=update)
        payload.update(optimizer_state_dict=optimizer.state_dict(),
                       rng_state=dict(numpy_generator=rng.bit_generator.state, torch=torch.get_rng_state(), python=random.getstate()),
                       history=history, rollout_records=rollout_records, validation_records=validation_records,
                       best_update=best_update, best_metrics=best_metrics, best_checkpoint_bytes=best_bytes,
                       best_checkpoint_sha256=hashlib.sha256(best_bytes).hexdigest(),
                       previous_best_checkpoint_sha256=previous_best_sha,
                       initial_checkpoint_sha256=_sha_file(output / "initial.pt"))
        payload["integrity_sha256"] = _payload_hash(payload)
        atomic_torch_save(payload, last_path)
        _atomic_bytes(output / "best.pt", best_bytes)
        _save_history(output, history, rollout_records, validation_records)

    try:
        publish()
        if not history:
            best_metrics, records = _evaluate(model, val_bank, protocol, cfg["cost_weight"], seed, 0)
            validation_records.extend(records)
            best_bytes = _snapshot_bytes(_snapshot(model, cfg=cfg, seed=seed, identity=identity, recipe_hash=recipe_hash, update=0))
            _atomic_bytes(output / "initial.pt", best_bytes)
            _atomic_bytes(output / "best.pt", best_bytes)
            previous_best_sha = hashlib.sha256(best_bytes).hexdigest()
            history.append(_metric_row(0, dict(optimizer_steps=0, policy_loss=0., value_loss=0., entropy=0.,
                                              gradient_norm=0., post_update_kl=0., kl_stopped=False), best_metrics))
            durable_save(0)
            logger.info("INITIAL seed=%s utility=%.8f accuracy=%.6f", seed, best_metrics["utility"], best_metrics["accuracy"])
        else:
            logger.info("RESUMED seed=%s after completed update=%s", seed, first_update)
        for update in range(first_update + 1, cfg["updates"] + 1):
            publish(state="TRAINING", update=update, updates_completed=update - 1)
            rollout = collect_rollouts(model, train_bank, protocol, cfg, rng)
            stats = optimize_rollout(model, optimizer, rollout, cfg)
            if not torch.equal(initial_mean, model.embedding_mean) or not torch.equal(initial_std, model.embedding_std):
                raise RuntimeError("PPO changed the frozen embedding normalization")
            rollout_records.extend(dict(record, update=update, episode=episode, episode_return=episode_return)
                                   for episode, (record, episode_return) in enumerate(zip(rollout["records"], rollout["episode_returns"])))
            metrics = None
            previous_best_sha = hashlib.sha256(best_bytes).hexdigest()
            if update % cfg["eval_interval"] == 0:
                metrics, records = _evaluate(model, val_bank, protocol, cfg["cost_weight"], seed, update)
                validation_records.extend(records)
                if _selection_key(metrics, update) > _selection_key(best_metrics, best_update):
                    best_update, best_metrics = update, metrics
                    best_bytes = _snapshot_bytes(_snapshot(model, cfg=cfg, seed=seed, identity=identity,
                                                          recipe_hash=recipe_hash, update=update))
            history.append(_metric_row(update, stats, metrics, rollout))
            durable_save(update)
            logger.info("UPDATE seed=%s update=%s/%s episodes=%s decisions=%s zero_action=%s optimizer_steps=%s post_kl=%.8f kl_stopped=%s%s",
                        seed, update, cfg["updates"], len(rollout["records"]), len(rollout["actions"]),
                        rollout["zero_action_episodes"], stats["optimizer_steps"], stats["post_update_kl"], stats["kl_stopped"],
                        " val_utility=%.8f" % metrics["utility"] if metrics is not None else "")
            handler.flush()
            publish(updates_completed=update, best_update=best_update)
        if _recipe(train_bank, val_bank, bc_checkpoint, seed, protocol, cfg, identity, normalization) != recipe:
            raise ValueError("PPO source recipe changed during training")
        logger.info("COMPLETE seed=%s updates=%s best_update=%s utility=%.8f", seed, cfg["updates"], best_update, best_metrics["utility"])
        handler.flush()
        publish(state="COMPLETE", updates_completed=cfg["updates"], best_update=best_update)
        summary = dict(state="COMPLETE", seed=seed, updates_completed=cfg["updates"], best_update=best_update,
                       validation_metrics=best_metrics, recipe_sha256=recipe_hash,
                       best_checkpoint_sha256=_sha_file(output / "best.pt"), initial_checkpoint_sha256=_sha_file(output / "initial.pt"),
                       artifacts_sha256={name: _sha_file(output / name) for name in ARTIFACTS}, source_identity=recipe)
        _write_json(summary_path, summary)
        return summary
    except BaseException as error:
        publish(state="FAILED", error=f"{type(error).__name__}: {error}")
        logger.exception("PPO TRAINING FAILED")
        handler.flush()
        raise
    finally:
        handler.close()
        logger.removeHandler(handler)


class LearnedPPOPolicy:
    """A self-contained frozen checkpoint exposing the same observed-state API."""

    def __init__(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        # Checkpoints written before init/allow_stop existed are BC-initialized with STOP allowed.
        self.init, self.allow_stop = checkpoint.get("init", "bc"), checkpoint.get("allow_stop", True)
        if (self.init not in INIT_MODES or checkpoint.get("architecture") != ARCHITECTURES[self.init]
                or not isinstance(self.allow_stop, bool)
                or checkpoint.get("action_names") != list(ACTION_NAMES) or checkpoint.get("hidden_dim") != 128):
            raise ValueError("Incompatible PPO checkpoint architecture, initialization or action order")
        self.identity = checkpoint["identity"]
        self.belief_state = bool(checkpoint.get("config", {}).get("belief_state", False))
        self.model = ActorCritic(allow_stop=self.allow_stop, belief_state=self.belief_state).cpu()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.requires_grad_(False).eval()
        if (not all(torch.isfinite(value).all() for value in self.model.state_dict().values())
                or not bool((self.model.embedding_std > 0).all())):
            raise ValueError("Invalid PPO checkpoint parameters or normalization")

    def logits(self, state):
        with torch.inference_mode():
            logits, _ = self.model(*state_tensors([state], device="cpu", belief=self.belief_state))
        return logits[0].cpu().numpy()

    def select(self, state):
        return ACTIONS[int(self.logits(state).argmax())]
