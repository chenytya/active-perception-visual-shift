"""Task PPO with observed-only inputs and durable, hash-checked CPU training."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import time
import zipfile
import math
import numpy as np
import torch
from evaluation.bc_report import summarize_episodes
from policy.actions import ACTIONS, ACTION_NAMES
from policy.offline import EpisodeProtocol
from policy.task_views import TASKS, TaskActorCritic, TaskEpisode, task_state_tensors, run_task_episode, load_feature_labels
from policy.train_ppo import DEFAULT_CONFIG, ARTIFACTS, validate_config, compute_gae, optimize_rollout, _distribution, _recipe as _ppo_recipe


def collect_rollouts(model, bank, protocol, cfg, rng, labels):
    """Uniform independent group/task sampling; GT reaches terminal rewards only."""
    if not bank.groups or any(g["split"] != "train" for g in bank.groups):
        raise ValueError("Task collection requires training split")
    if any(g.get("start_index") != 0 or g.get("condition") != "iid_normal" for g in bank.groups):
        raise ValueError("Task collection requires normal start_index=0")
    model.eval()
    inputs, actions, logs, values, rewards, dones = [], [], [], [], [], []
    records, episode_returns, zero = [], [], 0
    with torch.no_grad():
        groups = rng.integers(len(bank.groups), size=cfg["episodes_per_update"])
        tasks = rng.integers(len(TASKS), size=cfg["episodes_per_update"])
        for index, task_index in zip(groups, tasks):
            task = TASKS[int(task_index)]
            env = TaskEpisode(bank, int(index), protocol, labels, task, cfg["cost_weight"])
            state, info = env.reset()
            total, decisions = float(info["reward"]), 0
            done = bool(info["done"])
            while not done:
                tensors = task_state_tensors([state], [task], model.conditioned)
                distribution, value = _distribution(model, tensors)
                selected = distribution.sample()
                action = int(selected.item())
                if not bool(tensors[-1][0, action]):
                    raise RuntimeError("Illegal task action")
                inputs.append(tuple(t.detach().clone() for t in tensors))
                actions.append(action); logs.append(float(distribution.log_prob(selected).item())); values.append(float(value.item()))
                state, reward, done, info = env.step(ACTIONS[action])
                if not math.isfinite(reward):
                    raise FloatingPointError("Nonfinite task reward")
                rewards.append(float(reward)); dones.append(bool(done)); total += float(reward); decisions += 1
            if info["record"] is None:
                raise RuntimeError("Missing terminal task record")
            records.append(info["record"]); episode_returns.append(total); zero += decisions == 0
    batch = (tuple(torch.cat([item[i] for item in inputs]) for i in range(6)) if inputs else
             tuple(torch.empty((0, width), dtype=torch.bool if i == 5 else torch.float32)
                   for i, width in enumerate((512, 1, 6, 6, 2, 6))))
    old_values = torch.tensor(values, dtype=torch.float32)
    advantages, returns = compute_gae(rewards, old_values, dones, gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"])
    return dict(inputs=batch, actions=torch.tensor(actions, dtype=torch.long), old_log_probs=torch.tensor(logs),
                old_values=old_values, advantages=advantages, returns=returns, records=records,
                episode_returns=episode_returns, zero_action_episodes=zero)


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


def _recipe(train, val, ppo, seed, protocol, cfg, identity, label_path, labels, conditioned):
    recipe = _ppo_recipe(train, val, ppo, seed, protocol, cfg, identity)
    if type(conditioned) is not bool:
        raise ValueError("conditioned must be boolean")
    if any(g.get("start_index") != 0 or g.get("condition") != "iid_normal" for bank in (train, val) for g in bank.groups):
        raise ValueError("Task training requires normal start_index=0 scenes")
    expected = load_feature_labels(label_path, train, expected_groups=None)
    load_feature_labels(label_path, val, expected_groups=None)
    for group in train.groups + val.groups:
        gid = group["group_id"]
        if gid not in expected or tuple(labels.get(gid, ())) != expected[gid]:
            raise ValueError("Reward labels differ from the frozen label file")
    root = Path(__file__).resolve().parents[1]
    recipe.update(architecture="task_actor_critic", conditioned=conditioned,
                  ppo_checkpoint_sha256=_sha_file(ppo), label_sha256=_sha_file(label_path),
                  tasks=list(TASKS), task_input_width=527,
                  selection="mean validation utility over both tasks; initial checkpoint eligible")
    recipe["code_sha256"].update({name: _sha_file(root / name) for name in
                                 ("policy/task_views.py", "policy/train_task_views.py")})
    return recipe


def _evaluate(model, bank, protocol, cost_weight, labels, seed, update):
    if any(g["split"] != "val" for g in bank.groups):
        raise ValueError("Task checkpoint selection requires validation split")
    model.eval()
    records = [dict(run_task_episode(model, bank, index, protocol, labels, task, cost_weight),
                    method="task_conditioned" if model.conditioned else "task_agnostic", policy_seed=seed, update=update)
               for index in range(len(bank.groups)) for task in TASKS]
    classification = summarize_episodes([r for r in records if r["task"] == "IDENTIFY"], protocol.stop_threshold)[0]
    metrics = {key: classification[key] for key in ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized")}
    metrics["mean_views"] = float(np.mean([r["num_views"] for r in records]))
    metrics["mean_cost_normalized"] = float(np.mean([r["total_cost_normalized"] for r in records]))
    metrics["success"] = float(np.mean([r["success"] for r in records]))
    metrics["wrong_policy_stop_count"] = sum(not r["success"] and r["termination_reason"] == "policy_stop" for r in records)
    metrics["utility"] = float(np.mean([r["utility"] for r in records]))
    metrics["by_task"] = {task: dict(success=float(np.mean([r["success"] for r in records if r["task"] == task])),
                                    utility=float(np.mean([r["utility"] for r in records if r["task"] == task]))) for task in TASKS}
    return metrics, records


def _selection_key(metrics, update):
    # No classification-only tie-break can override the registered task utility.
    return metrics["utility"], -update


def _snapshot(model, *, cfg, seed, identity, recipe_hash, update):
    return dict(architecture="task_actor_critic", conditioned=model.conditioned, model_state_dict={key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()}, hidden_dim=128, action_names=list(ACTION_NAMES),
                config=cfg, seed=seed, identity=identity, recipe_sha256=recipe_hash, update=update)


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
    for key in ("accuracy", "macro_f1", "success", "mean_views", "mean_cost_normalized", "wrong_policy_stop_count", "utility"):
        row["val_" + key] = None if metrics is None else metrics[key]
    return row


def train_task_views(train_bank, val_bank, bc_checkpoint, output_dir, *, seed, protocol, config, identity, labels, label_path, conditioned):
    """Train one registered CPU experiment; resume only durable complete updates."""
    cfg = validate_config(config)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    if not isinstance(protocol, EpisodeProtocol) or not isinstance(identity, dict):
        raise ValueError("PPO requires EpisodeProtocol and a JSON source identity dictionary")
    try:
        recipe = _recipe(train_bank, val_bank, bc_checkpoint, seed, protocol, cfg, identity, label_path, labels, conditioned)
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
    model = TaskActorCritic.from_ppo(bc_checkpoint, conditioned).cpu()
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
            best_metrics, records = _evaluate(model, val_bank, protocol, cfg["cost_weight"], labels, seed, 0)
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
            rollout = collect_rollouts(model, train_bank, protocol, cfg, rng, labels)
            stats = optimize_rollout(model, optimizer, rollout, cfg)
            if not torch.equal(initial_mean, model.embedding_mean) or not torch.equal(initial_std, model.embedding_std):
                raise RuntimeError("PPO changed the frozen BC normalization")
            rollout_records.extend(dict(record, update=update, episode=episode, episode_return=episode_return)
                                   for episode, (record, episode_return) in enumerate(zip(rollout["records"], rollout["episode_returns"])))
            metrics = None
            previous_best_sha = hashlib.sha256(best_bytes).hexdigest()
            if update % cfg["eval_interval"] == 0:
                metrics, records = _evaluate(model, val_bank, protocol, cfg["cost_weight"], labels, seed, update)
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
        if _recipe(train_bank, val_bank, bc_checkpoint, seed, protocol, cfg, identity, label_path, labels, conditioned) != recipe:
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


class LearnedTaskPolicy:
    def __init__(self, checkpoint_path):
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (saved.get("architecture") != "task_actor_critic" or saved.get("hidden_dim") != 128
                or saved.get("action_names") != list(ACTION_NAMES) or type(saved.get("conditioned")) is not bool):
            raise ValueError("Incompatible task checkpoint")
        self.model = TaskActorCritic(saved["conditioned"]).cpu()
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.requires_grad_(False).eval()
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()) or not (self.model.embedding_std > 0).all():
            raise ValueError("Invalid task checkpoint parameters")
        self.identity = saved["identity"]
    def select(self, state, task):
        return self.model.select(state, task)
