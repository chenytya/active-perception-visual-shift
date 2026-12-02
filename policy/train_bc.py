"""Train four masked BC ablations using only observed decision-state features.

``belief_state`` (methodology v3, off by default) adds the fused six-class posterior of the
acquired views to the input: 531 numbers instead of 525. ``normalization`` fixes the embedding
standardization (the shared policy normalization) instead of deriving it from the demonstrations.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from policy.actions import ACTIONS, ACTION_NAMES
from policy.behavioral_cloning import BehavioralCloningModel


VARIANTS = {"vanilla": (False, False), "uncertainty": (True, False),
            "history": (False, True), "full": (True, True)}
DEFAULT_CONFIG = dict(hidden_dim=128, lr=1e-3, weight_decay=1e-4, batch_size=256,
                      epochs=60, patience=10, cpu_threads=4, embedding_std_floor=1e-4, belief_state=False,
                      ambiguity_mode="none", soft_target_temperature=None)
FEATURES = ("embedding", "uncertainty", "current_view", "history_mask", "legal_action_mask")
PROBABILITIES = "class_probabilities"


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_data(data, belief=False):
    labels = np.asarray(data["actions"])
    if labels.ndim != 1 or not labels.size or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("BC requires nonempty integer demonstration actions")
    count = len(labels)
    for name, width in zip(FEATURES, (512, 1, 6, 6, 6)):
        value = np.asarray(data[name])
        if value.shape != (count, width) or not np.isfinite(value).all():
            raise ValueError(f"Invalid decision feature {name}: expected finite [{count},{width}]")
    legal = np.asarray(data["legal_action_mask"])
    if legal.dtype != bool or not legal.any(axis=1).all():
        raise ValueError("Every decision must have a boolean legal action mask")
    if np.any((labels < 0) | (labels >= 6)) or not legal[np.arange(count), labels].all():
        raise ValueError("Demonstration target action is not legal")
    if "action_scores" in data:
        scores = np.asarray(data["action_scores"])
        if scores.shape != (count, 6) or not np.isfinite(scores[legal]).all():
            raise ValueError("Oracle scores must be finite for legal actions")
    if belief:
        probabilities = np.asarray(data.get(PROBABILITIES, np.empty(0)))
        if (probabilities.shape != (count, 6) or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)):
            raise ValueError("Belief-state BC needs the fused six-class probabilities of every decision state")
    return count


def _data_sha(data, belief=False):
    digest = hashlib.sha256()
    names = FEATURES + ("actions",) + (("action_scores",) if "action_scores" in data else ()) + ((PROBABILITIES,) if belief else ())
    for name in names:
        array = np.ascontiguousarray(data[name])
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _model(variant, hidden_dim, belief=False, ambiguity_mode="none"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown BC variant: {variant}")
    uncertainty, history = VARIANTS[variant]
    return BehavioralCloningModel(512, 6, 6, use_uncertainty=uncertainty,
                                 use_history=history, hidden_dim=hidden_dim, use_probabilities=belief,
                                 ambiguity_mode=ambiguity_mode)


def _tensors(data, mean, std, belief=False):
    """[embedding, uncertainty, current view, history, legal mask, (probabilities), actions]."""
    result = []
    for name in FEATURES:
        dtype = torch.bool if name == "legal_action_mask" else torch.float32
        tensor = torch.tensor(np.asarray(data[name]), dtype=dtype)
        result.append((tensor - mean) / std if name == "embedding" else tensor)
    if belief:
        result.append(torch.tensor(np.asarray(data[PROBABILITIES]), dtype=torch.float32))
    result.append(torch.tensor(np.asarray(data["actions"]), dtype=torch.long))
    return result


def _logits(model, inputs):
    """Call the BC model on batched inputs (probabilities, when present, are the sixth tensor)."""
    if len(inputs) == 6:
        return model(*inputs[:5], class_probabilities=inputs[5])
    return model(*inputs)


def soft_action_targets(scores, legal, temperature):
    """Frozen Teacher-score distribution over legal actions; never a model input."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("soft_target_temperature must be positive and finite")
    if (scores.shape != legal.shape or legal.dtype != torch.bool or
            not legal.any(dim=-1).all() or not torch.isfinite(scores[legal]).all()):
        raise ValueError("Soft targets require finite scores for each legal action")
    return torch.softmax((scores / temperature).masked_fill(~legal, -torch.inf), dim=-1)


def soft_action_loss(logits, targets, legal):
    # Mask log probabilities before multiplying: 0 * -inf would otherwise be NaN.
    log_probabilities = nn.functional.log_softmax(logits, dim=-1).masked_fill(~legal, 0.0)
    return -(targets * log_probabilities).sum(dim=-1).mean()


def _epoch(model, tensors, batch_size, *, optimizer=None, generator=None, scores=None,
           soft_temperature=None):
    training = optimizer is not None
    model.train(training)
    count = len(tensors[-1])
    order = torch.randperm(count, generator=generator) if training else torch.arange(count)
    total_loss, correct, regret = 0.0, 0, 0.0
    with torch.set_grad_enabled(training):
        for start in range(0, count, batch_size):
            indices = order[start:start + batch_size]
            batch = [value[indices] for value in tensors]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = _logits(model, batch[:-1])
            if training and soft_temperature is not None:
                if scores is None:
                    raise ValueError("Soft training requires Teacher action scores")
                values = torch.as_tensor(np.asarray(scores)[indices.numpy()], dtype=torch.float32)
                targets = soft_action_targets(values, batch[4], soft_temperature)
                loss = soft_action_loss(logits, targets, batch[4])
            else:
                loss = nn.functional.cross_entropy(logits, batch[-1])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite BC loss")
            if training:
                loss.backward()
                optimizer.step()
            predicted = logits.detach().argmax(dim=1)
            total_loss += float(loss.detach()) * len(indices)
            correct += int((predicted == batch[-1]).sum())
            if scores is not None:
                candidates = np.asarray(scores)[indices.numpy()].copy()
                candidates[~batch[4].numpy()] = -np.inf
                regret += float((candidates.max(axis=1)
                                 - candidates[np.arange(len(indices)), predicted.numpy()]).sum())
    return dict(loss=total_loss / count, agreement=correct / count,
                oracle_regret=regret / count if scores is not None else None)


def _rng_state():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(state[0], state[1].tolist(), *state[2:]),
                torch=torch.get_rng_state())


def _restore_rng(state):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
    torch.set_rng_state(state["torch"].cpu())


def _save_metrics(path, history):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_text(buffer.getvalue(), encoding="utf-8")
    os.replace(temporary, path)


def train_bc(train, val, output_dir, *, variant, seed, config, identity, resume=True, normalization=None):
    """Fit one CPU BC variant, binding all decisions and settings to its output.

    Resume uses the last durable epoch, optimizer, RNG and early-stop counters.
    Completed runs are reused only when their checkpoint and report hashes pass.
    No class labels, future-view probabilities or group indices enter the model.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown BC variant: {variant}")
    cfg = DEFAULT_CONFIG | config
    if set(cfg) - set(DEFAULT_CONFIG):
        raise ValueError("Unknown BC training configuration key")
    for name in ("hidden_dim", "batch_size", "epochs", "patience", "cpu_threads"):
        if type(cfg[name]) is not int or cfg[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("lr", "weight_decay", "embedding_std_floor"):
        if isinstance(cfg[name], bool) or not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not isinstance(cfg["belief_state"], bool):
        raise ValueError("belief_state must be boolean")
    belief = cfg["belief_state"]
    temperature = cfg["soft_target_temperature"]
    if temperature is not None:
        if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("soft_target_temperature must be positive and finite")
        if "action_scores" not in train:
            raise ValueError("Soft training requires Teacher action scores")
    if cfg["ambiguity_mode"] not in ("none", "pair", "constant") or (cfg["ambiguity_mode"] != "none" and not belief):
        raise ValueError("Invalid ambiguity mode for BC belief state")
    if normalization is not None:
        fixed_mean, fixed_std = (torch.as_tensor(v, dtype=torch.float32).detach().clone() for v in normalization)
        if fixed_mean.shape != (512,) or fixed_std.shape != (512,) or not (fixed_std > 0).all() \
                or not torch.isfinite(fixed_mean).all() or not torch.isfinite(fixed_std).all():
            raise ValueError("Invalid fixed BC embedding normalization")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    train_count, val_count = _validate_data(train, belief), _validate_data(val, belief)
    root = Path(__file__).resolve().parents[1]
    recipe = dict(variant=variant, seed=seed, config=cfg, identity=identity,
                  train_sha256=_data_sha(train, belief), val_sha256=_data_sha(val, belief),
                  action_names=list(ACTION_NAMES), torch_version=str(torch.__version__),
                  code_sha256={name: _sha_file(root / name) for name in
                               ("policy/train_bc.py", "policy/behavioral_cloning.py", "policy/actions.py")})
    if normalization is not None:
        recipe["normalization"] = dict(source="fixed (shared policy normalization)",
                                       sha256=hashlib.sha256(fixed_mean.numpy().tobytes() + fixed_std.numpy().tobytes()).hexdigest())
    recipe_hash = _sha_json(recipe)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / "run_recipe.json"
    if recipe_path.exists():
        if not resume:
            raise FileExistsError("Existing BC output: use resume or another directory")
        if _read_json(recipe_path) != recipe:
            raise ValueError("BC training recipe mismatch")
    else:
        if any(output.iterdir()):
            raise FileExistsError("BC output contains files without a valid run recipe")
        _write_json(recipe_path, recipe)
    summary_path = output / "summary.json"
    if summary_path.exists():
        previous = _read_json(summary_path)
        if previous.get("state") != "COMPLETE" or previous.get("recipe_sha256") != recipe_hash:
            raise ValueError("Invalid BC completion recipe")
        hashes = previous.get("artifacts_sha256", {})
        if set(hashes) != {"best.pt", "last.pt", "metrics.csv", "training.log"}:
            raise ValueError("Incomplete BC completion checksum receipt")
        for filename, expected in hashes.items():
            if not (output / filename).is_file() or _sha_file(output / filename) != expected:
                raise ValueError(f"BC completed artifact checksum mismatch: {filename}")
        if previous["best_checkpoint_sha256"] != hashes["best.pt"]:
            raise ValueError("BC best checkpoint checksum receipt mismatch")
        return previous

    metrics_path = output / "metrics.csv"
    if not (output / "last.pt").exists() and (
        (output / "best.pt").exists()
        or (metrics_path.exists() and metrics_path.stat().st_size > 0)
    ):
        raise ValueError("BC last checkpoint is missing from a partial run; use a new output directory")

    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    logger = logging.getLogger(f"bc.{output.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(output / "training.log", encoding="utf-8")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
    started = time.monotonic()
    status = dict(state="INITIALIZING", variant=variant, seed=seed, train_states=train_count,
                  val_states=val_count, epochs=cfg["epochs"], epoch=0)

    def publish(**changes):
        status.update(changes)
        status["elapsed_seconds"] = time.monotonic() - started
        _write_json(output / "status.json", status)

    publish()
    try:
        model = _model(variant, cfg["hidden_dim"], belief, cfg["ambiguity_mode"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        if normalization is not None:
            mean, std = fixed_mean, fixed_std
        else:
            mean = torch.from_numpy(np.asarray(train["embedding"], np.float64).mean(axis=0).astype(np.float32))
            std = torch.from_numpy(np.maximum(np.asarray(train["embedding"], np.float64).std(axis=0),
                                             cfg["embedding_std_floor"]).astype(np.float32))
        history, best_loss, best_epoch, bad_epochs, first_epoch = [], math.inf, 0, 0, 0
        early_stopped = False
        last_path = output / "last.pt"
        if last_path.exists():
            checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
            if checkpoint.get("recipe_sha256") != recipe_hash:
                raise ValueError("BC checkpoint recipe mismatch")
            if _sha_file(output / "best.pt") != checkpoint["best_checkpoint_sha256"]:
                raise ValueError("BC best checkpoint checksum mismatch")
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if not torch.equal(mean, checkpoint["embedding_mean"]) or not torch.equal(std, checkpoint["embedding_std"]):
                raise ValueError("BC training normalization mismatch")
            first_epoch, history = checkpoint["epoch"], checkpoint["history"]
            best_loss, best_epoch, bad_epochs = checkpoint["best_loss"], checkpoint["best_epoch"], checkpoint["bad_epochs"]
            early_stopped = checkpoint["early_stopped"]
            _restore_rng(checkpoint["rng_state"])
            logger.info("RESUMED %s seed=%s after epoch=%s", variant, seed, first_epoch)
        train_tensors, val_tensors = _tensors(train, mean, std, belief), _tensors(val, mean, std, belief)
        generator = torch.Generator()
        for epoch in range(first_epoch, cfg["epochs"]):
            if early_stopped:
                break
            begin = time.monotonic()
            publish(state="TRAINING", epoch=epoch + 1)
            generator.manual_seed(seed + epoch)
            training = _epoch(model, train_tensors, cfg["batch_size"], optimizer=optimizer, generator=generator,
                              scores=train.get("action_scores") if temperature is not None else None,
                              soft_temperature=temperature)
            validation = _epoch(model, val_tensors, cfg["batch_size"], scores=val.get("action_scores"))
            improved = validation["loss"] < best_loss - 1e-8
            bad_epochs = 0 if improved else bad_epochs + 1
            if improved:
                best_loss, best_epoch = validation["loss"], epoch + 1
            early_stopped = bad_epochs >= cfg["patience"]
            history.append(dict(epoch=epoch + 1, train_loss=training["loss"],
                                train_agreement=training["agreement"], val_loss=validation["loss"],
                                val_agreement=validation["agreement"], val_oracle_regret=validation["oracle_regret"],
                                seconds=time.monotonic() - begin))
            payload = dict(architecture="bc_mlp", model_state=model.state_dict(), variant=variant, belief_state=belief,
                           hidden_dim=cfg["hidden_dim"], embedding_mean=mean, embedding_std=std,
                           action_names=list(ACTION_NAMES), identity=identity, recipe_sha256=recipe_hash,
                           config=cfg, seed=seed, epoch=epoch + 1, history=history,
                           optimizer_state=optimizer.state_dict(), rng_state=_rng_state(),
                           best_loss=best_loss, best_epoch=best_epoch, bad_epochs=bad_epochs,
                           early_stopped=early_stopped)
            if improved:
                atomic_torch_save(payload, output / "best.pt")
            payload["best_checkpoint_sha256"] = _sha_file(output / "best.pt")
            atomic_torch_save(payload, last_path)
            _save_metrics(output / "metrics.csv", history)
            logger.info("%s seed=%s epoch=%s/%s train_loss=%.5f val_loss=%.5f agreement=%.4f%s",
                        variant, seed, epoch + 1, cfg["epochs"], training["loss"], validation["loss"],
                        validation["agreement"], " BEST" if improved else "")
        best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best["model_state"])
        validation = _epoch(model, val_tensors, cfg["batch_size"], scores=val.get("action_scores"))
        _save_metrics(output / "metrics.csv", history)
        logger.info("COMPLETE %s seed=%s best_epoch=%s val_agreement=%.4f", variant, seed,
                    best_epoch, validation["agreement"])
        for handler in logger.handlers:
            handler.flush()
        summary = dict(state="COMPLETE", variant=variant, seed=seed, epochs_completed=len(history),
                       completed_epochs=len(history), best_epoch=best_epoch, early_stopped=early_stopped,
                       train_states=train_count, val_states=val_count, val_loss=validation["loss"],
                       val_agreement=validation["agreement"], val_oracle_regret=validation["oracle_regret"],
                       elapsed_seconds=time.monotonic() - started,
                       training_seconds=sum(row["seconds"] for row in history),
                       train_action_counts=np.bincount(train["actions"], minlength=6).tolist(),
                       val_action_counts=np.bincount(val["actions"], minlength=6).tolist(),
                       action_names=list(ACTION_NAMES), identity=identity, recipe_sha256=recipe_hash,
                       best_checkpoint_sha256=_sha_file(output / "best.pt"),
                       artifacts_sha256={name: _sha_file(output / name) for name in
                                         ("best.pt", "last.pt", "metrics.csv", "training.log")})
        publish(state="COMPLETE", epoch=len(history), best_epoch=best_epoch,
                val_agreement=validation["agreement"])
        _write_json(summary_path, summary)
        return summary
    except BaseException as exc:
        publish(state="FAILED", error=f"{type(exc).__name__}: {exc}")
        logger.exception("BC TRAINING FAILED")
        raise
    finally:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)


class LearnedBCPolicy:
    """Frozen policy whose only decision inputs are the observed PolicyState."""

    def __init__(self, checkpoint_path, device="cpu"):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != "bc_mlp" or checkpoint.get("action_names") != list(ACTION_NAMES):
            raise ValueError("Incompatible BC checkpoint architecture or action order")
        self.variant = checkpoint["variant"]
        self.identity = checkpoint["identity"]
        # Checkpoints written before belief states existed are 525-d.
        self.belief_state = bool(checkpoint.get("belief_state", False))
        self.device = torch.device(device)
        self.mean = checkpoint["embedding_mean"].to(self.device)
        self.std = checkpoint["embedding_std"].to(self.device)
        if (self.mean.shape != (512,) or self.std.shape != (512,) or not torch.isfinite(self.mean).all()
                or not torch.isfinite(self.std).all() or not (self.std > 0).all()):
            raise ValueError("Invalid BC embedding normalization")
        self.model = _model(self.variant, checkpoint["hidden_dim"], self.belief_state,
                            checkpoint.get("config", {}).get("ambiguity_mode", "none")).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def logits(self, state):
        values = (state.visual_embedding, np.asarray([state.uncertainty]), state.current_view,
                  state.history_mask, state.legal_action_mask)
        inputs = []
        for index, (name, value, width) in enumerate(zip(FEATURES, values, (512, 1, 6, 6, 6))):
            array = np.asarray(value)
            if array.shape != (width,) or not np.isfinite(array).all():
                raise ValueError(f"Invalid observed BC state: {name}")
            if name == "legal_action_mask" and array.dtype != bool:
                raise ValueError("legal_action_mask must be boolean")
            tensor = torch.tensor(array, dtype=torch.bool if index == 4 else torch.float32, device=self.device)
            inputs.append(((tensor - self.mean) / self.std if index == 0 else tensor).unsqueeze(0))
        if self.belief_state:
            if state.class_probabilities is None:
                raise ValueError("The belief-state BC policy needs the fused class probabilities")
            probabilities = np.asarray(state.class_probabilities)
            if probabilities.shape != (6,) or not np.isfinite(probabilities).all():
                raise ValueError("Invalid observed BC state: class_probabilities")
            inputs.append(torch.tensor(probabilities, dtype=torch.float32, device=self.device).unsqueeze(0))
        with torch.inference_mode():
            return _logits(self.model, inputs)[0].cpu().numpy()

    def select(self, state):
        return ACTIONS[int(self.logits(state).argmax())]
