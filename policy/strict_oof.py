"""Strict out-of-fold recognizer features for policy training (methodology v2).

The shared-embedding OOF (``policy.oof`` and ``policy.shift_bank.oof_training_probabilities``)
fits instance-disjoint linear heads on embeddings from the production recognizer, whose
backbone has trained on every training instance. Here each outer fold trains its own
recognizer without the fold's held-out training instances, calibrates it on the validation
split only, and runs it on the held-out instances to produce their probabilities and 512-d
embeddings. Concatenated over the folds, every training group gets exactly one prediction
from a recognizer that never trained on (or calibrated with) its instance.

Methodology v3 gives each fold recognizer separate selection objects: early stopping on the
``recognizer_val`` development split and the temperature on the ``calibration`` split, with
Normal-only training data; the fold record then proves all four object sets disjoint.

Fold recognizers only build training features. The production recognizer and its bank stay
the only recognizer for validation, the development benchmark and the final test.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from policy.feature_bank import FeatureBank, _group_prepared_rows, load_feature_bank
from policy.oof import make_instance_folds
from policy.pipeline import file_sha, json_sha, write_json
from vision.dataset import FINAL_TEST_SPLIT, PreparedImageDataset

KIND = "strict_outer_fold_v1"
DEFAULT_SEED = 20261008
CODE_DEPENDENCIES = ("policy/strict_oof.py", "policy/oof.py", "policy/feature_bank.py", "policy/shift_bank.py",
                     "vision/train.py", "vision/dataset.py", "vision/inference.py", "vision/calibration.py")


def training_instances(groups) -> list[str]:
    return sorted({g["instance_id"] for g in groups if g["split"] == "train"})


def strict_folds(groups, seed: int = DEFAULT_SEED) -> list[dict]:
    """Three class-stratified outer folds over the training instances (``make_instance_folds``).

    Each fold names its held-out instances and the instances its recognizer may train on.
    The held-out sets partition the training instances.
    """
    folds = [dict(outer_fold=f["outer_fold"], seed=seed, heldout_instance_ids=f["heldout_instance_ids"],
                  recognizer_training_instance_ids=f["fit_instance_ids"]) for f in make_instance_folds(groups, seed)]
    check_partition(folds, training_instances(groups))
    return folds


def check_partition(folds, train_ids) -> None:
    """Held-out sets are pairwise disjoint, cover every training instance, and never train their fold."""
    train_ids = set(train_ids)
    seen = set()
    for fold in folds:
        held, fit = set(fold["heldout_instance_ids"]), set(fold["recognizer_training_instance_ids"])
        if held & seen:
            raise ValueError("A training instance is held out by more than one outer fold")
        if held & fit:
            raise ValueError(f"Outer fold {fold['outer_fold']}: a held-out instance is in its recognizer training set")
        if held | fit != train_ids:
            raise ValueError(f"Outer fold {fold['outer_fold']}: held-out and training instances must cover the training split")
        seen |= held
    if seen != train_ids:
        raise ValueError("Every training instance must be held out by exactly one outer fold")


def fold_record(fold: dict, directory, summary: dict, recognizer_config: dict) -> dict:
    """Provenance of one fold recognizer, with disjointness checks recomputed from the ID lists."""
    directory = Path(directory)
    record = dict(kind=KIND, outer_fold=fold["outer_fold"], seed=fold["seed"],
                  heldout_instance_ids=list(fold["heldout_instance_ids"]),
                  expected_training_instance_ids=list(fold["recognizer_training_instance_ids"]),
                  recognizer_training_instance_ids=list(summary["training_instance_ids"]),
                  early_stopping_instance_ids=list(summary.get("early_stopping_instance_ids", summary["calibration_instance_ids"])),
                  calibration_instance_ids=list(summary["calibration_instance_ids"]),
                  calibration_split=summary.get("calibration_split", "val"),
                  train_conditions=summary.get("train_conditions"),
                  recognizer_config=recognizer_config, recognizer_dir=str(directory),
                  recognizer_checkpoint_sha256=file_sha(directory / "best.pt"),
                  calibration_sha256=file_sha(directory / "calibration.json"),
                  temperature=float(summary["temperature"]),
                  recognizer_recipe_sha256=json_sha(json.loads((directory / "run_recipe.json").read_text(encoding="utf-8"))))
    record["checks"] = verify_fold_record(record)
    return record


def verify_fold_record(record: dict) -> dict:
    """Raise unless the fold's held-out instances are absent from its training and calibration data."""
    held = set(record["heldout_instance_ids"])
    trained, calibrated = set(record["recognizer_training_instance_ids"]), set(record["calibration_instance_ids"])
    stopped = set(record.get("early_stopping_instance_ids", record["calibration_instance_ids"]))
    checks = dict(heldout_count=len(held), training_count=len(trained), early_stopping_count=len(stopped),
                  calibration_count=len(calibrated),
                  heldout_not_in_training=not held & trained, heldout_not_in_early_stopping=not held & stopped,
                  heldout_not_in_calibration=not held & calibrated,
                  training_matches_fold=trained == set(record["expected_training_instance_ids"]),
                  training_not_in_early_stopping=not trained & stopped,
                  training_not_in_calibration=not trained & calibrated)
    if record.get("calibration_split") == "calibration":
        # A separate calibration set must not share objects with early stopping.
        checks["early_stopping_not_in_calibration"] = not stopped & calibrated
    failed = [name for name, value in checks.items() if value is False]
    if failed:
        raise ValueError(f"Strict OOF fold {record['outer_fold']} leaks: {failed}")
    return checks


def train_fold_recognizers(output_dir, prepared_dir, folds, recognizer_config, *, device, supplement_dir=None,
                           exclude_instance_ids=(), development_dir=None, train_conditions=None) -> list[dict]:
    """Train (or verify and reuse) one recognizer per outer fold; return their fold records."""
    from vision.train import run_training

    output_dir = Path(output_dir)
    records = []
    for fold in folds:
        directory = output_dir / f"fold_{fold['outer_fold']}"
        summary = run_training(prepared_dir, directory, dict(recognizer_config), device=device, resume=True,
                               supplement_dir=supplement_dir, exclude_instance_ids=sorted(exclude_instance_ids),
                               holdout_instance_ids=fold["heldout_instance_ids"], development_dir=development_dir,
                               train_conditions=train_conditions)
        if summary.get("state") != "COMPLETE":
            raise RuntimeError(f"Fold {fold['outer_fold']} recognizer did not complete")
        record = fold_record(fold, directory, summary, dict(recognizer_config))
        write_json(output_dir / f"fold_{fold['outer_fold']}_record.json", record)
        records.append(record)
    return records


def _group_rows(prepared_dirs) -> dict:
    """Map each training group ID to its prepared dataset and the row index of every view."""
    found = {}
    for directory in prepared_dirs:
        dataset = PreparedImageDataset(directory, "train")
        groups, references, _, _ = _group_prepared_rows({"train": dataset}, dataset.manifest["source_root"])
        rows = {}
        for (_, row_index), (group_index, view_index) in references.items():
            rows.setdefault(group_index, [None] * 6)[view_index] = row_index
        for group_index, group in enumerate(groups):
            if group["group_id"] in found:
                raise ValueError(f"Training group appears in two prepared caches: {group['group_id']}")
            found[group["group_id"]] = (dataset, rows[group_index], group.get("image_sha256"))
    return found


def fold_outputs(bank, records, prepared_dirs, *, device="cpu", batch_size=64) -> list[tuple]:
    """Run each fold recognizer on its held-out training groups only.

    Returns, per fold, (bank group indices, probabilities [n,6,6], embeddings [n,6,512]).
    """
    from policy.shift_bank import recognizer_outputs
    from vision.inference import ResNet18Recognizer

    if any(g.get("synthetic_from") for g in bank.groups if g["split"] == "train"):
        raise ValueError("Strict OOF supports real (rendered) training groups only, not synthetic shifts")
    rows = _group_rows(prepared_dirs)
    results = []
    for record in records:
        verify_fold_record(record)
        directory = Path(record["recognizer_dir"])
        if (file_sha(directory / "best.pt") != record["recognizer_checkpoint_sha256"]
                or file_sha(directory / "calibration.json") != record["calibration_sha256"]):
            raise ValueError(f"Fold {record['outer_fold']} recognizer changed after its record")
        held = set(record["heldout_instance_ids"])
        indices = [i for i, g in enumerate(bank.groups) if g["split"] == "train" and g["instance_id"] in held]
        recognizer = ResNet18Recognizer(directory / "best.pt", device=device, calibration_path=directory / "calibration.json")
        images = []
        for index in indices:
            group = bank.groups[index]
            dataset, view_rows, image_sha = rows[group["group_id"]]
            if group.get("image_sha256") and group["image_sha256"] != image_sha:
                raise ValueError(f"Prepared images differ from the bank group {group['group_id']}")
            images.append(np.stack([dataset.images[row] for row in view_rows]))
        stack = np.stack(images)
        probabilities, embeddings = recognizer_outputs(recognizer, stack.reshape(-1, *stack.shape[2:]), batch_size)
        results.append((indices, probabilities.reshape(len(indices), 6, 6), embeddings.reshape(len(indices), 6, 512)))
        print(f"STRICT OOF fold {record['outer_fold']}: {len(indices)} held-out groups", flush=True)
    return results


def assemble_strict_bank(production_bank: FeatureBank, outputs, records) -> tuple[list, dict]:
    """Replace every training group's probabilities and embeddings with its fold's held-out output.

    Validation and test groups are copied unchanged. Raises unless each training group is
    replaced exactly once, by the fold that held its instance out.
    """
    check_partition([dict(outer_fold=r["outer_fold"], heldout_instance_ids=r["heldout_instance_ids"],
                          recognizer_training_instance_ids=r["recognizer_training_instance_ids"]) for r in records],
                    training_instances(production_bank.groups))
    if any(g["split"] == FINAL_TEST_SPLIT for g in production_bank.groups):
        raise ValueError("The strict OOF bank never holds final-test groups")
    groups = copy.deepcopy(production_bank.groups)
    probabilities = np.array(production_bank.probabilities, dtype=np.float32, copy=True)
    embeddings = np.array(production_bank.embeddings, dtype=np.float32, copy=True)
    replaced = np.zeros(len(groups), dtype=np.int64)
    for record, (indices, fold_probabilities, fold_embeddings) in zip(records, outputs, strict=True):
        held = set(record["heldout_instance_ids"])
        for slot, index in enumerate(indices):
            group = groups[index]
            if group["split"] != "train" or group["instance_id"] not in held:
                raise ValueError(f"Fold {record['outer_fold']} produced a prediction for a group it did not hold out")
            probabilities[index], embeddings[index] = fold_probabilities[slot], fold_embeddings[slot]
            replaced[index] += 1
            group["oof"] = dict(kind=KIND, outer_fold=record["outer_fold"], temperature=record["temperature"],
                                recognizer_checkpoint_sha256=record["recognizer_checkpoint_sha256"],
                                calibration_sha256=record["calibration_sha256"])
    train = np.asarray([g["split"] == "train" for g in groups])
    if not (replaced[train] == 1).all() or replaced[~train].any():
        raise ValueError("Every training group must receive exactly one strict out-of-fold prediction")
    if (not np.isfinite(probabilities).all() or not np.isfinite(embeddings).all()
            or not np.allclose(probabilities.sum(axis=-1), 1, atol=1e-4)):
        raise ValueError("Strict OOF outputs must be finite probability rows")
    return groups, dict(probabilities=probabilities, embeddings=embeddings,
                        positions=np.asarray(production_bank.positions), radii=np.asarray(production_bank.radii))


def verify_strict_bank(bank: FeatureBank, records) -> dict:
    """Recheck a saved strict bank against its fold records; return per-instance fold counts."""
    by_fold = {r["outer_fold"]: r for r in records}
    for record in records:
        verify_fold_record(record)
    folds_of = {}
    for group in bank.groups:
        if group["split"] != "train":
            continue
        note = group.get("oof") or {}
        record = by_fold.get(note.get("outer_fold"))
        if note.get("kind") != KIND or record is None or group["instance_id"] not in record["heldout_instance_ids"]:
            raise ValueError(f"Training group {group['group_id']} lacks a strict out-of-fold prediction")
        if note["recognizer_checkpoint_sha256"] != record["recognizer_checkpoint_sha256"]:
            raise ValueError(f"Training group {group['group_id']} came from a different recognizer")
        folds_of.setdefault(group["instance_id"], set()).add(note["outer_fold"])
    if any(len(folds) != 1 for folds in folds_of.values()) or set(folds_of) != set(training_instances(bank.groups)):
        raise ValueError("Each training instance must be predicted by exactly one outer fold")
    return {instance: next(iter(folds)) for instance, folds in sorted(folds_of.items())}


def _diagnostics(probabilities, labels) -> dict:
    """Single-view accuracy, mean entropy and FRONT-view confident share (reporting only)."""
    p = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels)
    entropy = -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)
    return dict(groups=int(len(p)), single_view_accuracy=float((p.argmax(-1) == labels[:, None]).mean()),
                front_accuracy=float((p[:, 0].argmax(-1) == labels).mean()),
                mean_entropy=float(entropy.mean()), front_entropy_below_0_7=float((entropy[:, 0] < .7).mean()),
                nll=float(-np.log(np.clip(p[np.arange(len(p)), :, labels], 1e-12, 1)).mean()))


def build_strict_bank(production_bank_dir, records, prepared_dirs, output_dir, *, device="cpu",
                      batch_size=64) -> FeatureBank:
    """Build (or verify and reuse) the strict OOF bank next to the unchanged production bank."""
    from policy.shift_bank import save_feature_bank

    production = load_feature_bank(production_bank_dir)
    output_dir = Path(output_dir)
    root = Path(__file__).resolve().parents[1]
    recipe = dict(kind="strict_oof_bank_v1", production_bank_fingerprint=production.fingerprint,
                  folds=[dict(outer_fold=r["outer_fold"], record_sha256=json_sha(r),
                              recognizer_checkpoint_sha256=r["recognizer_checkpoint_sha256"],
                              calibration_sha256=r["calibration_sha256"]) for r in records],
                  prepared_dirs=[str(Path(d).resolve()) for d in prepared_dirs],
                  code_sha256={name: file_sha(root / name) for name in CODE_DEPENDENCIES})
    if (output_dir / "feature_bank_manifest.json").exists():
        bank = load_feature_bank(output_dir)
        if bank.manifest["recipe"] != recipe:
            raise ValueError("Strict OOF bank recipe changed; use a new output directory")
        verify_strict_bank(bank, records)
        print(f"REUSED checked strict OOF bank: {len(bank)} groups", flush=True)
        return bank
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Strict OOF bank output is incomplete; use an empty directory")
    outputs = fold_outputs(production, records, prepared_dirs, device=device, batch_size=batch_size)
    groups, arrays = assemble_strict_bank(production, outputs, records)
    labels = {i: g["class_index"] for i, g in enumerate(groups)}
    report = dict(used_for_selection=False,
                  label_use="Held-out labels are read only for this report, after every fold recognizer and temperature is fixed.",
                  folds=[])
    for record, (indices, _, _) in zip(records, outputs):
        y = [labels[i] for i in indices]
        report["folds"].append(dict(outer_fold=record["outer_fold"], checks=record["checks"],
                                    strict=_diagnostics(arrays["probabilities"][indices], y),
                                    shared_embedding_oof=_diagnostics(production.probabilities[indices], y)))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "strict_oof_report.json", report)
    write_json(output_dir / "fold_records.json", records)
    bank = save_feature_bank(groups, arrays, dict(recipe=recipe, source_paths=dict(
        production_bank=str(Path(production_bank_dir).resolve()), fold_recognizers=[r["recognizer_dir"] for r in records])),
        output_dir)
    verify_strict_bank(bank, records)
    return bank
