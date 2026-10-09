"""Bounded BC candidates on fixed train/validation states; never evaluate test."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from evaluation.bc_report import summarize_episodes
from evaluation.oracle_diagnostics import diagnose_archive
from policy.actions import ACTIONS, ACTION_NAMES, Action
from policy.feature_bank import MANIFEST_NAME, load_feature_bank
from policy.offline import EpisodeProtocol, OfflineEpisode, run_episode
from policy.pipeline import file_sha, json_sha, write_json
from policy.train_bc import DEFAULT_CONFIG, LearnedBCPolicy, train_bc

SEEDS = (11, 23, 37)
CONFIG_KEYS = {"objective", "cost_weight", "sampling", "min_stop_views"}


def _config(config):
    if (not isinstance(config, dict) or set(config) != CONFIG_KEYS
            or config["objective"] not in ("entropy", "true_probability")
            or isinstance(config["cost_weight"], bool) or config["cost_weight"] not in (0., .05)
            or config["sampling"] not in ("archive", "instance_balanced")
            or type(config["min_stop_views"]) is not int or config["min_stop_views"] not in (1, 2)):
        raise ValueError("Invalid or incomplete registered RSI configuration")
    return dict(config)


def relabel_archive(bank, data, protocol, objective, cost_weight):
    """Verify original states/targets, then replace only privileged teacher labels."""
    _config(dict(objective=objective, cost_weight=cost_weight, sampling="archive", min_stop_views=1))
    if not bank.groups or bank.groups[0]["split"] not in ("train", "val"):
        raise ValueError("Relabeling requires train or validation states only")
    rows = diagnose_archive(bank, data, protocol, version="v2", split=bank.groups[0]["split"])
    result = {key: value.copy() for key, value in data.items()}
    for index, row in enumerate(rows):
        scores = np.full(6, -np.inf, np.float64)
        scores[-1] = 0.
        for candidate in row["candidates"]:
            gain = candidate["entropy_gain"] if objective == "entropy" else candidate["true_probability_gain"]
            scores[ACTION_NAMES.index(candidate["action"])] = gain - cost_weight * candidate["cost_normalized"]
        best = int(scores[:-1].argmax())
        result["actions"][index] = best if scores[best] > 0 else 5
        result["action_scores"][index] = scores
    if objective == "entropy" and cost_weight == protocol.cost_weight:
        if not np.array_equal(result["actions"], data["actions"]) or not np.allclose(result["action_scores"], data["action_scores"], atol=1e-12):
            raise ValueError("Control relabeling differs from the original entropy teacher")
    return result, dict(states=len(rows), changed_actions=int(np.count_nonzero(result["actions"] != data["actions"])),
                        action_counts=dict(zip(ACTION_NAMES, np.bincount(result["actions"], minlength=6).tolist())),
                        model_inputs_unchanged=True, privileged_information_use="Teacher targets and scores only")


def sampling_rows(data, groups, sampling, seed):
    """Sample a fixed number of rows, uniformly by active instance when requested."""
    if sampling not in ("archive", "instance_balanced") or any(g["split"] != "train" for g in groups):
        raise ValueError("Sampling requires registered mode and training groups only")
    indices = np.asarray(data["group_indices"])
    if indices.dtype.kind not in "iu" or indices.ndim != 1 or not len(indices) or np.any(indices < 0) or np.any(indices >= len(groups)):
        raise ValueError("Invalid training group indices")
    row_instances = np.asarray([groups[int(i)]["instance_id"] for i in indices])
    active = sorted(set(row_instances.tolist()))
    if sampling == "archive":
        selected = np.arange(len(indices), dtype=np.int64)
    else:
        rng = np.random.default_rng(20261008 + seed)
        buckets = {iid: np.flatnonzero(row_instances == iid) for iid in active}
        drawn = rng.choice(active, size=len(indices), replace=True)
        selected = np.asarray([rng.choice(buckets[iid]) for iid in drawn], np.int64)
    summary = dict(sampling=sampling, random_seed=20261008 + seed, states=len(selected),
                   unique_archive_rows=len(np.unique(selected)), active_instances=len(active),
                   source_states_by_instance={iid: int(np.count_nonzero(row_instances == iid)) for iid in active},
                   sampled_states_by_instance={iid: int(np.count_nonzero(row_instances[selected] == iid)) for iid in active})
    return selected, summary


class MinimumStopViewsPolicy:
    """Optional observed-history action rule; never alter the network's legal mask."""

    def __init__(self, learned, minimum):
        if type(minimum) is not int or minimum not in (1, 2):
            raise ValueError("Minimum STOP observations must be one or two")
        self.learned, self.minimum = learned, minimum
        self.forced_stop_overrides = 0

    def select(self, state):
        logits = np.asarray(self.learned.logits(state)).copy()
        logits[~state.legal_action_mask] = -np.inf
        selected = int(logits.argmax())
        if selected == 5 and state.history_mask.sum() < self.minimum and state.legal_action_mask[:-1].any():
            selected = int(logits[:-1].argmax())
            self.forced_stop_overrides += 1
        return ACTIONS[selected]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verify(root, hashes):
    if not hashes:
        raise ValueError("Missing artifact checksum receipt")
    for name, checksum in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_sha(path) != checksum:
            raise ValueError(f"RSI artifact checksum mismatch: {name}")


def _prepare_output(output, recipe):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run_recipe.json"
    if path.exists():
        if _read(path) != recipe:
            raise ValueError("RSI recipe mismatch; preserve this output and choose a new directory")
    elif any(output.iterdir()):
        raise ValueError("RSI output contains artifacts without a recipe")
    else:
        write_json(path, recipe)
    if (output / "complete.json").exists():
        receipt = _read(output / "complete.json")
        if receipt.get("schema_version") != 1 or receipt.get("recipe_sha256") != json_sha(recipe):
            raise ValueError("RSI completion recipe mismatch")
        hashes = receipt.get("artifacts_sha256", {})
        if not {"run_recipe.json", "summary.json"} <= set(hashes):
            raise ValueError("Incomplete RSI artifact receipt")
        _verify(output, hashes)
        return _read(output / "summary.json")
    return None


def _persist(path, writer):
    temporary = path.with_suffix(path.suffix + ".tmp")
    writer(temporary)
    if path.exists():
        if file_sha(path) != file_sha(temporary):
            raise ValueError(f"Partial RSI artifact mismatch: {path.name}")
        temporary.unlink()
    else:
        os.replace(temporary, path)


def _persist_json(path, value):
    _persist(path, lambda temporary: temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def _persist_numpy(path, value, archive=False):
    def writer(temporary):
        with temporary.open("wb") as stream:
            if archive:
                np.savez_compressed(stream, **value)
            else:
                np.save(stream, value, allow_pickle=False)
    _persist(path, writer)


def _finish_output(output, recipe, summary):
    _persist_json(output / "summary.json", summary)
    hashes = {p.relative_to(output).as_posix(): file_sha(p) for p in output.rglob("*")
              if p.is_file() and p.name != "complete.json" and not p.name.endswith(".tmp")}
    write_json(output / "complete.json", dict(schema_version=1, recipe_sha256=json_sha(recipe), artifacts_sha256=hashes))


def _source(root):
    experiment = root / "experiment"
    completion = _read(experiment / "complete.json")
    names = ("train_demonstrations.npz", "val_demonstrations.npz", "protocol.json", "pipeline_recipe.json")
    _verify(experiment, {name: completion["artifacts_sha256"][name] for name in names})
    pipeline = _read(experiment / "pipeline_recipe.json")
    if completion["recipe_sha256"] != json_sha(pipeline):
        raise ValueError("Source pipeline recipe mismatch")
    bank = load_feature_bank(root / "oof_bank")
    record = _read(experiment / "protocol.json")
    if bank.fingerprint != pipeline["bank_fingerprint"] or bank.fingerprint != record["bank_fingerprint"]:
        raise ValueError("Source bank/protocol identity mismatch")
    protocol = EpisodeProtocol(record["stop_threshold"], record["cost_weight"], record["max_views"])
    if protocol.max_views != 4 or protocol.cost_weight != .05:
        raise ValueError("RSI requires the original four-view, .05-cost episode protocol")
    data, banks = {}, {}
    for split, count in (("train", 6668), ("val", 787)):
        with np.load(experiment / f"{split}_demonstrations.npz", allow_pickle=False) as archive:
            data[split] = {key: archive[key] for key in archive.files}
        if len(data[split]["actions"]) != count:
            raise ValueError("RSI archive state population differs from the registered v2 population")
        banks[split] = bank.for_split(split)
    if len(banks["val"].groups) != 120 or any(g["condition"] != "iid_normal" for g in banks["val"].groups):
        raise ValueError("RSI requires the same 120 normal validation episodes")
    hashes = {"experiment/" + name: file_sha(experiment / name) for name in names}
    hashes["experiment/complete.json"] = file_sha(experiment / "complete.json")
    hashes["oof_bank/" + MANIFEST_NAME] = file_sha(root / "oof_bank" / MANIFEST_NAME)
    return banks, data, protocol, hashes


def _normalization_hashes(mean, std):
    return {name: hashlib.sha256(np.asarray(value, np.float32).tobytes()).hexdigest() for name, value in (("mean", mean), ("std", std))}


def _episode_metrics(records):
    checks = dict(named_actions=True, max4=True, stop_no_image=True, no_test=True)
    for row in records:
        trace = row["trace"]
        checks["named_actions"] &= all(t["action"] is None or t["action"] in ACTION_NAMES for t in trace)
        checks["max4"] &= 1 <= row["num_views"] == len(trace) <= 4
        checks["stop_no_image"] &= all(t["action"] != "STOP" or i == len(trace) - 1 for i, t in enumerate(trace))
        checks["no_test"] &= row["split"] == "val"
    if not all(checks.values()):
        raise ValueError("RSI validation rollout violated a deployment invariant")
    return checks


def run_experiment(v2_root, output_dir, config):
    """Fit three one-epoch candidates and evaluate only the frozen validation bank."""
    config = _config(config)
    root, output = Path(v2_root).resolve(), Path(output_dir).resolve()
    if root == output or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError("RSI input/output directories must be disjoint")
    banks, original, protocol, source_hashes = _source(root)
    training = DEFAULT_CONFIG | dict(epochs=1, patience=1)
    code_root = Path(__file__).resolve().parents[1]
    files = ("policy/rsi_experiments.py", "evaluation/oracle_diagnostics.py", "evaluation/bc_report.py",
             "policy/train_bc.py", "policy/behavioral_cloning.py", "policy/offline.py", "policy/actions.py",
             "policy/inference.py", "policy/feature_bank.py", "vision/uncertainty.py", "policy/pipeline.py")
    recipe = dict(schema_version=1, config=config, seeds=list(SEEDS), training=training, source_root=str(root),
                  source_sha256=source_hashes, bank_fingerprint=banks["train"].fingerprint,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                  code_sha256={name: file_sha(code_root / name) for name in files},
                  protocol=dict(stop_threshold=protocol.stop_threshold, cost_weight=protocol.cost_weight, max_views=protocol.max_views),
                  registered_budget=dict(epochs=1, train_states=6668, val_states=787, batch_size=256, optimizer_updates_per_seed=27))
    completed = _prepare_output(output, recipe)
    if completed is not None:
        return completed
    data, teacher = {}, {}
    for split in ("train", "val"):
        data[split], teacher[split] = relabel_archive(banks[split], original[split], protocol, config["objective"], config["cost_weight"])
        _persist_numpy(output / f"{split}_demonstrations.npz", data[split], archive=True)
    _persist_json(output / "teacher_summary.json", teacher)
    embeddings = np.asarray(original["train"]["embedding"], np.float64)
    archive_normalization = _normalization_hashes(embeddings.mean(0).astype(np.float32),
        np.maximum(embeddings.std(0), training["embedding_std_floor"]).astype(np.float32))
    per_seed, checkpoints, episode_paths = [], {}, {}
    checks = dict(named_actions=True, max4=True, stop_no_image=True, no_test=True)
    for seed in SEEDS:
        destination = output / "seeds" / f"seed_{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        rows, sampling = sampling_rows(data["train"], banks["train"].groups, config["sampling"], seed)
        _persist_numpy(destination / "row_indices.npy", rows)
        _persist_json(destination / "sampling.json", sampling)
        selected_data = {key: value[rows] for key, value in data["train"].items()}
        updates = math.ceil(len(rows) / training["batch_size"])
        if updates != 27:
            raise ValueError("RSI optimizer update budget differs from registration")
        identity = dict(rsi_recipe_sha256=json_sha(recipe), sampling_sha256=json_sha(sampling),
                        row_indices_sha256=file_sha(destination / "row_indices.npy"), selection_split="val")
        fitted = train_bc(selected_data, data["val"], destination / "model", variant="full", seed=seed, config=training, identity=identity)
        checkpoint = destination / "model" / "best.pt"
        _verify(destination / "model", {"best.pt": fitted["best_checkpoint_sha256"]})
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        actual_normalization = _normalization_hashes(payload["embedding_mean"], payload["embedding_std"])
        changed = actual_normalization != archive_normalization
        if config["sampling"] == "archive" and changed:
            raise ValueError("Archive training changed the original embedding normalization")
        learner = LearnedBCPolicy(checkpoint)
        policy = MinimumStopViewsPolicy(learner, config["min_stop_views"])
        records = []
        for index in range(len(banks["val"].groups)):
            overrides_before = policy.forced_stop_overrides
            record = run_episode(OfflineEpisode(banks["val"], index, protocol), policy, oracle_diagnostics=True)
            record.update(method="full", policy_seed=seed, forced_stop_overrides=policy.forced_stop_overrides - overrides_before)
            records.append(record)
        seed_checks = _episode_metrics(records)
        checks = {name: checks[name] and seed_checks[name] for name in checks}
        path = destination / "val_episodes.jsonl"
        text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in records)
        _persist(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
        metrics = summarize_episodes(records, protocol.stop_threshold)[0]
        summary = {name: metrics[name] for name in ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized", "episodes")}
        summary.update(seed=seed, optimizer_updates=updates, normalization_sha256=actual_normalization, normalization_changed=changed,
                       forced_stop_overrides=policy.forced_stop_overrides,
                       wrong_policy_stop_count=sum(r["termination_reason"] == "policy_stop" and r["prediction"] != r["class_index"] for r in records),
                       per_class={name: float(np.mean([r["prediction"] == r["class_index"] for r in records if r["class_name"] == name]))
                                  for name in sorted({r["class_name"] for r in records})},
                       per_instance={iid: float(np.mean([r["prediction"] == r["class_index"] for r in records if r["instance_id"] == iid]))
                                     for iid in sorted({r["instance_id"] for r in records})})
        per_seed.append(summary)
        checkpoints[str(seed)], episode_paths[str(seed)] = str(checkpoint), str(path)
    aggregate = {}
    for metric in ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized", "wrong_policy_stop_count", "episodes", "forced_stop_overrides"):
        values = [row[metric] for row in per_seed]
        aggregate[metric + "_mean"] = float(np.mean(values))
        aggregate[metric + "_sample_sd"] = float(np.std(values, ddof=1))
    summary = dict(schema_version=1, state="COMPLETE", recipe_sha256=json_sha(recipe), config=config, seeds=list(SEEDS),
                   train_states=6668, val_states=787, per_seed=per_seed, aggregate=aggregate, checkpoint_paths=checkpoints,
                   episode_paths=episode_paths, test_evaluated=False, checks=checks, teacher=teacher,
                   archive_normalization_sha256=archive_normalization, training_config=training,
                   limitations=["Validation is reused adaptively; results are descriptive and not untouched-test evidence.",
                                "GT and future predictions enter only offline teacher targets/scores; policy observations retain the original archive fields.",
                                "Instance-balanced sampling changes both sampled training rows and their fitted embedding normalization; it is a coupled training recipe, not a pure sampling-weight ablation.",
                                "Automatic confidence and budget gates remain fixed and precede the minimum-STOP-view policy rule."])
    _finish_output(output, recipe, summary)
    return summary
