"""Validation-only audits and descriptive, paired BC training-size probes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.bc_report import summarize_episodes
from policy.actions import ACTION_NAMES
from policy.feature_bank import load_feature_bank
from policy.offline import EpisodeProtocol, OfflineEpisode, run_episode
from policy.pipeline import file_sha, json_sha, write_json
from policy.train_bc import LearnedBCPolicy, _tensors, train_bc

PAIRS = ((101, 11), (202, 23), (303, 37))
LIMITATIONS = [
    "Descriptive probe of BC training amount; no deployment model is selected or replaced.",
    "The OOF recognizer and its original 36-object fitting population remain fixed for all subsets.",
    "This does not measure newly collected object diversity or prove that more data solves the problem.",
    "States from the same instance and scene are dependent; state counts are not independent sample counts.",
    "Three nested subset draws are paired with three optimizer seeds; sampling and optimizer effects are not separated.",
    "The same validation set selects each run's checkpoint by cross entropy and supplies these descriptive metrics.",
    "No test episodes are evaluated and no threshold, architecture, optimizer or deployment selection is changed.",
]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def nested_instance_subsets(groups, sample_seed):
    """Choose nested 2/4/6 instances per class, independently of state activity."""
    by_class = {label: set() for label in range(6)}
    identities = {}
    for group in groups:
        key, identity = group["instance_id"], (group["split"], group["class_index"])
        if identities.setdefault(key, identity) != identity:
            raise ValueError("Inconsistent or leaking instance identity")
        if group["split"] == "train":
            by_class[group["class_index"]].add(key)
    if any(len(ids) != 6 for ids in by_class.values()):
        raise ValueError("Expected six training instances per class")
    rng = np.random.default_rng(sample_seed)
    ordered = [rng.permutation(sorted(ids)).tolist() for ids in by_class.values()]
    return {size: sorted(i for ids in ordered for i in ids[:size // 6]) for size in (12, 24, 36)}


def subset_demonstrations(data, groups, instance_ids):
    """Select whole instances without changing archive rows or group indices."""
    if any(g["split"] != "train" for g in groups):
        raise ValueError("Subsets require training groups only")
    wanted = set(instance_ids)
    if not wanted or not wanted <= {g["instance_id"] for g in groups}:
        raise ValueError("Unknown training instance in subset")
    selected = [i for i, group in enumerate(groups) if group["instance_id"] in wanted]
    mask = np.isin(data["group_indices"], selected)
    return {key: value[mask].copy() for key, value in data.items()}


def _indices(data, groups):
    indices, actions = np.asarray(data["group_indices"]), np.asarray(data["actions"])
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or actions.shape != indices.shape
            or actions.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(groups))
            or np.any(actions < 0) or np.any(actions >= 6)):
        raise ValueError("Invalid fixed-state group or action indices")
    if any(len(value) != len(indices) for value in data.values()):
        raise ValueError("Fixed-state archive row counts differ")
    return indices, actions


def _counts(actions):
    return dict(zip(ACTION_NAMES, np.bincount(actions, minlength=6).tolist()))


def state_audit(data, groups, selected_ids=None):
    indices, actions = _indices(data, groups)
    selected = set(selected_ids) if selected_ids is not None else {g["instance_id"] for g in groups}
    population = [i for i, g in enumerate(groups) if g["instance_id"] in selected]
    active = set(indices.tolist())
    rows = []
    for iid in sorted(selected):
        ids = [i for i in population if groups[i]["instance_id"] == iid]
        mask = np.isin(indices, ids)
        group = groups[ids[0]]
        rows.append(dict(instance_id=iid, class_name=group["class_name"], class_index=group["class_index"],
                         groups=len(ids), active_groups=len(set(ids) & active), states=int(mask.sum()),
                         action_counts=_counts(actions[mask])))
    classes = []
    for label in sorted({g["class_index"] for g in groups}):
        children = [r for r in rows if r["class_index"] == label]
        if not children:
            continue
        classes.append(dict(class_index=label, class_name=children[0]["class_name"], instances=len(children),
                            active_instances=sum(r["states"] > 0 for r in children),
                            groups=sum(r["groups"] for r in children), active_groups=sum(r["active_groups"] for r in children),
                            states=sum(r["states"] for r in children),
                            action_counts={name: sum(r["action_counts"][name] for r in children) for name in ACTION_NAMES}))
    return dict(states=len(actions), groups=len(population), active_groups=len(active), instances=len(rows),
                active_instances=sum(r["states"] > 0 for r in rows), action_counts=_counts(actions),
                by_class=classes, by_instance=rows,
                largest_instance_state_share=max((r["states"] for r in rows), default=0) / len(actions) if len(actions) else None)


def fixed_state_metrics(data, groups, predictions, losses=None):
    """Score legal actions on identical archived states, including STOP regret."""
    indices, actions = _indices(data, groups)
    predicted, legal, scores = np.asarray(predictions), data["legal_action_mask"], data["action_scores"]
    if (predicted.shape != actions.shape or predicted.dtype.kind not in "iu" or
            np.any(predicted < 0) or np.any(predicted >= 6) or legal.shape != (len(actions), 6)
            or legal.dtype != bool or not np.all(legal[np.arange(len(actions)), predicted])):
        raise ValueError("Policy predicted an illegal fixed-state action")
    if scores.shape != legal.shape or not np.isfinite(scores[legal]).all():
        raise ValueError("Nonfinite legal oracle scores")
    regret = np.where(legal, scores, -np.inf).max(1) - scores[np.arange(len(actions)), predicted]
    correct = predicted == actions

    def summarize(mask):
        matrix = np.zeros((6, 6), np.int64)
        np.add.at(matrix, (actions[mask], predicted[mask]), 1)
        count, errors = int(mask.sum()), int((~correct[mask]).sum())
        return dict(states=count, errors=errors, agreement=float(correct[mask].mean()) if count else None,
                    oracle_regret=float(regret[mask].mean()) if count else None,
                    cross_entropy=float(np.asarray(losses)[mask].mean()) if count and losses is not None else None,
                    action_counts=_counts(actions[mask]), predicted_action_counts=_counts(predicted[mask]),
                    confusion_matrix=matrix.tolist())

    result = summarize(np.ones(len(actions), bool))
    result["confusion_convention"] = "rows=oracle action; columns=policy action; order=action_names"
    result["action_names"] = list(ACTION_NAMES)
    result["by_class"], result["by_instance"] = [], []
    for field, destination in (("class_index", "by_class"), ("instance_id", "by_instance")):
        for value in sorted({g[field] for g in groups}):
            matching = [i for i, group in enumerate(groups) if group[field] == value]
            group = groups[matching[0]]
            row = summarize(np.isin(indices, matching))
            row.update({field: value}, class_name=group["class_name"])
            row["state_share"] = row["states"] / len(actions) if len(actions) else None
            row["error_share"] = row["errors"] / result["errors"] if result["errors"] else None
            result[destination].append(row)
    result["by_instance"].sort(key=lambda r: (-r["errors"], -r["states"], r["instance_id"]))
    return result


def always_stop_metrics(data, groups):
    if not data["legal_action_mask"][:, -1].all():
        raise ValueError("STOP must be legal for every archived state")
    return fixed_state_metrics(data, groups, np.full(len(data["actions"]), 5, np.int64))


def _fixed_policy(policy, data, groups):
    tensors = _tensors(data, policy.mean.cpu(), policy.std.cpu())
    predictions, losses = [], []
    with torch.inference_mode():
        for start in range(0, len(data["actions"]), 512):
            batch = [value[start:start + 512] for value in tensors]
            logits = policy.model(*batch[:-1])
            predictions.append(logits.argmax(1).numpy())
            losses.append(torch.nn.functional.cross_entropy(logits, batch[-1], reduction="none").numpy())
    return fixed_state_metrics(data, groups, np.concatenate(predictions), np.concatenate(losses))


def evaluate_validation_episodes(bank, policy, protocol, seed):
    if not bank.groups or any(g["split"] != "val" or g["condition"] != "iid_normal" for g in bank.groups):
        raise ValueError("Episode data-size probes require normal validation groups only")
    records = []
    for index in range(len(bank.groups)):
        record = run_episode(OfflineEpisode(bank, index, protocol), policy, oracle_diagnostics=True)
        record.update(method="full", policy_seed=seed)
        records.append(record)
    row = summarize_episodes(records, protocol.stop_threshold)[0]
    row["false_confident_count"] = sum(r["final_uncertainty"] <= protocol.stop_threshold and
                                        r["prediction"] != r["class_index"] for r in records)
    row["false_confident_rate_all"] = row["false_confident_count"] / len(records)
    return row, records


def _verify(path, checksum):
    if not Path(path).is_file() or file_sha(path) != checksum:
        raise ValueError(f"Diagnostic source or artifact checksum mismatch: {path}")


def _source(experiment, bank_dir):
    recipe, complete = _read(experiment / "pipeline_recipe.json"), _read(experiment / "complete.json")
    if complete["recipe_sha256"] != json_sha(recipe):
        raise ValueError("Source pipeline recipe mismatch")
    full_bank = load_feature_bank(bank_dir)
    if full_bank.fingerprint != recipe["bank_fingerprint"]:
        raise ValueError("Source bank fingerprint mismatch")
    context = dict(experiment=experiment, recipe=recipe, banks={}, data={}, models={}, source_hashes={})
    for split in ("train", "val"):
        name = f"{split}_demonstrations.npz"
        _verify(experiment / name, complete["artifacts_sha256"][name])
        with np.load(experiment / name, allow_pickle=False) as archive:
            context["data"][split] = {key: archive[key] for key in archive.files}
        context["banks"][split] = full_bank.for_split(split)
        _indices(context["data"][split], context["banks"][split].groups)
        context["source_hashes"][name] = file_sha(experiment / name)
    for name in ("pipeline_recipe.json", "protocol.json", "selection_frozen.json"):
        _verify(experiment / name, complete["artifacts_sha256"][name])
        context["source_hashes"][name] = file_sha(experiment / name)
    context["protocol"] = _read(experiment / "protocol.json")
    frozen = _read(experiment / "selection_frozen.json")
    for _, seed in PAIRS:
        directory = experiment / "models" / "full" / f"seed_{seed}"
        name = directory.relative_to(experiment).as_posix() + "/best.pt"
        summary = _read(directory / "summary.json")
        _verify(directory / "summary.json", complete["artifacts_sha256"][directory.relative_to(experiment).as_posix() + "/summary.json"])
        for filename, checksum in summary["artifacts_sha256"].items():
            _verify(directory / filename, checksum)
        if summary["state"] != "COMPLETE" or frozen["checkpoints"][name] != summary["best_checkpoint_sha256"]:
            raise ValueError("Source selected checkpoint receipt mismatch")
        _verify(directory / "best.pt", frozen["checkpoints"][name])
        policy = LearnedBCPolicy(directory / "best.pt")
        if policy.identity != frozen["identity"]:
            raise ValueError("Checkpoint identity differs from frozen source")
        with (directory / "metrics.csv").open(encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        context["models"][seed] = dict(policy=policy, summary=summary, history=history, checkpoint=directory / "best.pt")
        context["source_hashes"][name] = frozen["checkpoints"][name]
    return context


def _history(model):
    history, summary = model["history"], model["summary"]
    best = next(row for row in history if int(row["epoch"]) == summary["best_epoch"])
    return dict(selected_epoch=summary["best_epoch"], completed_epochs=summary["epochs_completed"],
                selected_epoch_metrics=best, final_epoch_metrics=history[-1],
                note="Epoch training metrics average updates during that epoch; fixed-state fits re-evaluate the selected checkpoint.")


def run_data_diagnostics(v1_dir, v2_root, output_dir):
    """Audit old decisions and run exactly six additional validation-selected fits."""
    v1_dir, v2_root, output = map(lambda p: Path(p).resolve(), (v1_dir, v2_root, output_dir))
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output) for source in (v1_dir, v2_root)):
        raise ValueError("Diagnostics output must be independent of original experiments")
    sources = {"v1": _source(v1_dir, v1_dir / "feature_bank"),
               "v2": _source(v2_root / "experiment", v2_root / "oof_bank")}
    v2 = sources["v2"]
    for field in sources["v1"]["data"]["val"]:
        if not np.array_equal(sources["v1"]["data"]["val"][field], v2["data"]["val"][field]):
            raise ValueError("V1/V2 validation fixed states differ")
    cfg = v2["recipe"]["config"]["training"]
    torch.set_num_threads(cfg["cpu_threads"])
    code_root = Path(__file__).resolve().parents[1]
    recipe = dict(kind="validation_only_bc_data_diagnostics_v1", pairs=[list(pair) for pair in PAIRS],
                  instance_sizes=[12, 24, 36], training=cfg, source_hashes={k: v["source_hashes"] for k, v in sources.items()},
                  bank_fingerprints={k: v["recipe"]["bank_fingerprint"] for k, v in sources.items()},
                  code_sha256={name: file_sha(code_root / name) for name in ("evaluation/data_diagnostics.py", "policy/train_bc.py",
                               "policy/behavioral_cloning.py", "policy/offline.py", "evaluation/bc_report.py")})
    recipe_hash = json_sha(recipe)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run_recipe.json").exists():
        if _read(output / "run_recipe.json") != recipe:
            raise ValueError("Data diagnostics recipe changed; preserve output and use another directory")
    elif any(output.iterdir()):
        raise ValueError("Diagnostics directory is nonempty without a recipe")
    else:
        write_json(output / "run_recipe.json", recipe)
    if (output / "complete.json").exists():
        receipt = _read(output / "complete.json")
        if receipt["recipe_sha256"] != recipe_hash:
            raise ValueError("Diagnostics completion recipe mismatch")
        for name, checksum in receipt["artifacts_sha256"].items():
            _verify(output / name, checksum)
        return _read(output / "summary.json")
    audits, fixed = {}, []
    for version, source in sources.items():
        audits[version] = {split: state_audit(source["data"][split], source["banks"][split].groups) for split in ("train", "val")}
        for split in ("train", "val"):
            fixed.append(dict(version=version, split=split, method="always_stop", seed=None,
                              metrics=always_stop_metrics(source["data"][split], source["banks"][split].groups)))
        for _, seed in PAIRS:
            model = source["models"][seed]
            for split in ("train", "val"):
                fixed.append(dict(version=version, split=split, method="full", seed=seed,
                                  metrics=_fixed_policy(model["policy"], source["data"][split], source["banks"][split].groups),
                                  training_history=_history(model), checkpoint_sha256=file_sha(model["checkpoint"])))
    write_json(output / "state_audit.json", audits)
    write_json(output / "fixed_state.json", fixed)
    record = v2["protocol"]
    protocol = EpisodeProtocol(record["stop_threshold"], record["cost_weight"], record["max_views"])
    learning = []
    for sample_seed, seed in PAIRS:
        subsets = nested_instance_subsets(v2["banks"]["train"].groups, sample_seed)
        for size, ids in subsets.items():
            directory = output / "learning_curve" / f"sample_seed_{sample_seed}" / f"instances_{size}"
            directory.mkdir(parents=True, exist_ok=True)
            data = subset_demonstrations(v2["data"]["train"], v2["banks"]["train"].groups, ids)
            selection = dict(sampling_seed=sample_seed, training_seed=seed, instance_ids=ids,
                             audit=state_audit(data, v2["banks"]["train"].groups, ids),
                             selected_group_ids=[g["group_id"] for g in v2["banks"]["train"].groups if g["instance_id"] in ids])
            if size == 36:
                model = v2["models"][seed]
                policy, selected, checkpoint = model["policy"], model["summary"], model["checkpoint"]
            else:
                identity = dict(diagnostics_recipe_sha256=recipe_hash, selection_sha256=json_sha(selection),
                                bank_fingerprint=v2["recipe"]["bank_fingerprint"], purpose="descriptive_probe", selection_split="val")
                selected = train_bc(data, v2["data"]["val"], directory / "model", variant="full", seed=seed,
                                    config=cfg, identity=identity)
                checkpoint = directory / "model" / "best.pt"
                _verify(checkpoint, selected["best_checkpoint_sha256"])
                policy = LearnedBCPolicy(checkpoint)
            write_json(directory / "selection.json", selection | dict(reference_reused=size == 36, checkpoint=str(checkpoint),
                       checkpoint_sha256=selected["best_checkpoint_sha256"]))
            episode_metrics, episodes = evaluate_validation_episodes(v2["banks"]["val"], policy, protocol, seed)
            (directory / "validation_episodes.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in episodes), encoding="utf-8")
            row = dict(instances=size, sampling_seed=sample_seed, training_seed=seed, reference_reused=size == 36,
                       states=len(data["actions"]), selected_instance_ids=ids, selection_audit=selection["audit"],
                       selected_epoch=selected["best_epoch"], completed_epochs=selected["epochs_completed"],
                       checkpoint_sha256=selected["best_checkpoint_sha256"], validation_episodes=episode_metrics,
                       training_fit=_fixed_policy(policy, data, v2["banks"]["train"].groups),
                       all_training_fit=_fixed_policy(policy, v2["data"]["train"], v2["banks"]["train"].groups),
                       fixed_validation=_fixed_policy(policy, v2["data"]["val"], v2["banks"]["val"].groups))
            learning.append(row)
            print(f"DATA PROBE sampling={sample_seed} optimizer={seed} instances={size} states={len(data['actions'])} val_agreement={row['fixed_validation']['agreement']:.4f}", flush=True)
    write_json(output / "learning_curve_results.json", learning)
    aggregate = []
    for size in (12, 24, 36):
        rows = [r for r in learning if r["instances"] == size]
        metrics = {"fixed_state_agreement": [r["fixed_validation"]["agreement"] for r in rows],
                   "fixed_state_oracle_regret": [r["fixed_validation"]["oracle_regret"] for r in rows],
                   "validation_cross_entropy": [r["fixed_validation"]["cross_entropy"] for r in rows],
                   "training_cross_entropy": [r["training_fit"]["cross_entropy"] for r in rows],
                   "episode_accuracy": [r["validation_episodes"]["accuracy"] for r in rows],
                   "episode_mean_views": [r["validation_episodes"]["mean_views"] for r in rows]}
        aggregate.append(dict(instances=size, pairs=3, **{key: dict(mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)))
                                                        for key, values in metrics.items()}))
    summary = dict(state="COMPLETE", purpose="descriptive_probe", recipe_sha256=recipe_hash,
                   limits=LIMITATIONS, parameter_count=sum(p.numel() for p in v2["models"][11]["policy"].model.parameters()),
                   additional_fits=6, reused_reference_checkpoints=3, validation_episodes_per_run=len(v2["banks"]["val"].groups),
                   validation_states=len(v2["data"]["val"]["actions"]), audits=audits, fixed_state_results=fixed,
                   learning_curve_aggregate=aggregate, learning_curve_results=learning)
    write_json(output / "summary.json", summary)
    artifacts = {p.relative_to(output).as_posix(): file_sha(p) for p in output.rglob("*") if p.is_file() and p.name != "complete.json"}
    write_json(output / "complete.json", dict(recipe_sha256=recipe_hash, artifacts_sha256=artifacts))
    return summary
