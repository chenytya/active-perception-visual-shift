"""Instance-disjoint linear recognizer heads in the frozen ImageNet coordinates.

Only training probabilities change. Nested calibration uses the outer fitting
instances exclusively; outer held-out labels are read only for final diagnostics.
Completed head directories are atomic resume units (an interrupted head restarts).
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from policy.feature_bank import (ARRAY_SHAPES, MANIFEST_NAME, SCHEMA_VERSION,
                                 FeatureBank, _canonical_hash, load_feature_bank)
from vision.calibration import classification_metrics, fit_temperature
from vision.dataset import CLASS_NAMES, SPLITS, VIEW_IDS, file_sha256

DEFAULT_CONFIG = dict(seed=20261008, head_seed=42, epochs=5, lr=.001,
                      weight_decay=.0001, batch_size=64, cpu_threads=4)
IMAGENET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
HEAD_FILES = {"checkpoint.pt", "metrics.json", "training.log"}


def _config(config):
    cfg = DEFAULT_CONFIG | (config or {})
    if set(cfg) != set(DEFAULT_CONFIG):
        raise ValueError("Unknown OOF configuration key")
    for name in ("seed", "head_seed", "epochs", "batch_size", "cpu_threads"):
        if type(cfg[name]) is not int or cfg[name] < (0 if "seed" in name else 1):
            raise ValueError(f"Invalid OOF {name}")
    if cfg["seed"] >= 2**32 or cfg["head_seed"] >= 2**32:
        raise ValueError("OOF seeds must be in [0,2**32)")
    for name in ("lr", "weight_decay"):
        if isinstance(cfg[name], bool) or not isinstance(cfg[name], (int, float)) or not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"Invalid OOF {name}")
    return cfg


def make_instance_folds(groups, seed=20261008):
    """Return three stratified outer folds, each with two nested fitting folds."""
    _config({"seed": seed})
    identities, train = {}, {k: set() for k in range(6)}
    for group in groups:
        iid, label, split = group["instance_id"], group["class_index"], group["split"]
        if identities.setdefault(iid, (label, split)) != (label, split):
            raise ValueError("Inconsistent instance class or cross-split leakage")
        if split == "train":
            if type(label) is not int or label not in train:
                raise ValueError("Invalid training class")
            train[label].add(iid)
    # Equal class sizes that split into three outer folds with an even fitting remainder
    # (6 per class gives the original 2-held / 4-fit / 2+2 inner folds; 12 gives 4 / 8 / 4+4).
    sizes = {len(ids) for ids in train.values()}
    per_class = sizes.pop() if len(sizes) == 1 else None
    if per_class is None or per_class < 3 or per_class % 3 or (per_class - per_class // 3) % 2:
        raise ValueError("OOF requires an equal number of training instances per class, a multiple of three")
    held_size = per_class // 3
    inner_size = (per_class - held_size) // 2
    rng = np.random.default_rng(seed)
    shuffled = {k: rng.permutation(sorted(ids)).tolist() for k, ids in train.items()}
    folds = []
    for outer in range(3):
        held = sorted(iid for ids in shuffled.values() for iid in ids[held_size * outer:held_size * (outer + 1)])
        fit_by_class = {k: sorted(set(ids) - set(held)) for k, ids in shuffled.items()}
        fit = sorted(iid for ids in fit_by_class.values() for iid in ids)
        inner_rng = np.random.default_rng(seed + outer + 1)
        inner_ids = {k: inner_rng.permutation(ids).tolist() for k, ids in fit_by_class.items()}
        nested = []
        for inner in range(2):
            cal = sorted(iid for ids in inner_ids.values() for iid in ids[inner_size * inner:inner_size * (inner + 1)])
            nested.append(dict(inner_fold=inner, fit_instance_ids=sorted(set(fit) - set(cal)),
                               calibration_instance_ids=cal))
        folds.append(dict(outer_fold=outer, fit_instance_ids=fit, heldout_instance_ids=held, inner_folds=nested))
    return folds


def verify_frozen_backbone(checkpoint_path, imagenet_path):
    """Prove equality to official ResNet18 V1, including untouched BN counters."""
    from torchvision.models import resnet18

    checkpoint_path, imagenet_path = Path(checkpoint_path), Path(imagenet_path)
    reference_hash = file_sha256(imagenet_path)
    if reference_hash != IMAGENET_SHA256:
        raise ValueError("ImageNet reference is not the official ResNet18 V1 checksum")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "resnet18" or checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Unsupported backbone checkpoint architecture or classes")
    reference = torch.load(imagenet_path, map_location="cpu", weights_only=True)
    # Old official checkpoints omit num_batches_tracked; PyTorch inserts zeros.
    with torch.random.fork_rng():
        expected = resnet18(weights=None)
    expected.load_state_dict(reference, strict=True)
    state, official = checkpoint.get("model_state", {}), expected.state_dict()
    wanted = {"backbone." + key for key in official if not key.startswith("fc.")}
    observed = {key for key in state if not key.startswith("backbone.fc.")}
    if observed != wanted or set(state) != wanted | {"backbone.fc.weight", "backbone.fc.bias"}:
        raise ValueError("Incomplete or unexpected backbone tensor set")
    if state["backbone.fc.weight"].shape != (6, 512) or state["backbone.fc.bias"].shape != (6,):
        raise ValueError("Invalid recognizer head dimensions")
    for name in sorted(wanted):
        actual, target = state[name], official[name.removeprefix("backbone.")]
        if actual.dtype != target.dtype or not torch.equal(actual, target):
            raise ValueError(f"Frozen backbone mismatch: {name}")
    return dict(checkpoint_sha256=file_sha256(checkpoint_path), imagenet_sha256=reference_hash,
                matched_backbone_tensors=len(wanted) - 20, zero_batchnorm_counters=20,
                tensor_names=sorted(wanted), all_equal=True)


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Missing or invalid OOF artifact: {path}") from exc


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _retain_json(path, value):
    if path.exists():
        if _read(path) != value:
            raise ValueError(f"OOF artifact recipe mismatch: {path.name}")
    else:
        _write(path, value)


def _verify_files(root, hashes, expected):
    if set(hashes) != set(expected):
        raise ValueError("Incomplete OOF artifact checksum receipt")
    for name, checksum in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_sha256(path) != checksum:
            raise ValueError(f"OOF artifact missing or checksum mismatch: {name}")


def _rows(bank, ids, *, labels=True):
    wanted = set(ids)
    indices = [i for i, g in enumerate(bank.groups) if g["split"] == "train" and g["instance_id"] in wanted]
    if {bank.groups[i]["instance_id"] for i in indices} != wanted or not indices:
        raise ValueError("Head references missing training instances")
    x = torch.from_numpy(bank.embeddings[indices].reshape(-1, 512).copy())
    y = torch.tensor([bank.groups[i]["class_index"] for i in indices], dtype=torch.long).repeat_interleave(6) if labels else None
    return x, y, indices


def _fit_head(bank, fit_ids, cfg):
    """The fitting boundary receives only its declared instances; no selection."""
    x, y, _ = _rows(bank, fit_ids)
    history = []
    with torch.random.fork_rng():
        torch.manual_seed(cfg["head_seed"])
        model = torch.nn.Linear(512, 6)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        for epoch in range(cfg["epochs"]):
            generator = torch.Generator().manual_seed(cfg["head_seed"] + epoch)
            order = torch.randperm(len(x), generator=generator)
            total, correct = 0., 0
            for start in range(0, len(x), cfg["batch_size"]):
                batch = order[start:start + cfg["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[batch])
                loss = torch.nn.functional.cross_entropy(logits, y[batch])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite OOF head loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
                correct += int((logits.detach().argmax(1) == y[batch]).sum())
            history.append(dict(epoch=epoch + 1, train_loss=total / len(x), train_accuracy=correct / len(x)))
    return model.state_dict(), history


def _head(bank, spec, cfg, root, recipe_hash):
    directory = root / "heads" / spec["name"]
    head_recipe = dict(**spec, config=cfg, run_recipe_sha256=recipe_hash, normalization="identity")
    head_hash = _canonical_hash(head_recipe)
    if directory.exists():
        summary = _read(directory / "summary.json")
        if summary.get("state") != "COMPLETE" or summary.get("recipe_sha256") != head_hash:
            raise ValueError("OOF completed head recipe mismatch")
        _verify_files(directory, summary.get("artifacts_sha256", {}), HEAD_FILES)
        payload = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
        if payload.get("recipe") != head_recipe or payload.get("epoch") != cfg["epochs"]:
            raise ValueError("OOF head checkpoint recipe mismatch")
        state = payload["model_state"]
    else:
        state, history = _fit_head(bank, spec["fit_instance_ids"], cfg)
        directory.parent.mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".pending_" + spec["name"] + "_", dir=directory.parent))
        payload = dict(model_state=state, recipe=head_recipe, recipe_sha256=head_hash,
                       epoch=cfg["epochs"], **spec, normalization="identity", config=cfg)
        torch.save(payload, stage / "checkpoint.pt")
        _write(stage / "metrics.json", dict(history=history, selected_epoch=cfg["epochs"], selection="fixed_final_epoch"))
        (stage / "training.log").write_text("\n".join(json.dumps(row) for row in history) + "\n", encoding="utf-8")
        _write(stage / "summary.json", dict(state="COMPLETE", recipe_sha256=head_hash,
               artifacts_sha256={name: file_sha256(stage / name) for name in sorted(HEAD_FILES)}))
        os.rename(stage, directory)
        print(f"OOF fitted {spec['name']}: {len(spec['fit_instance_ids'])} instances, {cfg['epochs']} epochs", flush=True)
    ledger_path = root / "head_receipts.json"
    ledger = _read(ledger_path)
    if spec["name"] not in ledger["heads"]:
        ledger["heads"][spec["name"]] = file_sha256(directory / "summary.json")
        _write(ledger_path, ledger)
    with torch.random.fork_rng():
        model = torch.nn.Linear(512, 6)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    return model


def _artifact_names(folds):
    names = {"run_recipe.json", "folds.json", "fold_report.json", "head_receipts.json"}
    for fold in folds:
        outer = fold["outer_fold"]
        names.add(f"fold_{outer}_calibration.json")
        for head in (f"outer_{outer}", f"outer_{outer}_inner_0", f"outer_{outer}_inner_1"):
            names.update(f"heads/{head}/{filename}" for filename in HEAD_FILES | {"summary.json"})
    return names


def _diagnostics(logits, labels, temperature):
    result = classification_metrics(logits, labels, temperature)
    probabilities = torch.softmax(logits.double() / temperature, dim=1).numpy()
    wrong = probabilities.argmax(1) != labels.numpy()
    entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-300))).sum(1)
    confident = entropy <= .7
    result.update(mean_entropy=float(entropy.mean()),
                  confident_error_rate=float((wrong & confident).mean()),
                  error_rate_among_confident=float(wrong[confident].mean()) if confident.any() else None,
                  confident_count=int(confident.sum()), confident_coverage=float(confident.mean()),
                  diagnostic_metric="predictive_entropy_nats", diagnostic_threshold=.7)
    return result


def _save_bank(bank, output):
    manifest = copy.deepcopy(bank.manifest)
    stage = Path(tempfile.mkdtemp(prefix=".bank_pending_", dir=output))
    for name in ARRAY_SHAPES:
        path = stage / (name + ".npy")
        array = getattr(bank, name)
        np.save(path, array, allow_pickle=False)
        manifest["files"][name] = dict(path=path.name, sha256=file_sha256(path), shape=list(array.shape), dtype="float32")
    path = stage / "groups.json"
    _write(path, bank.groups)
    manifest["files"]["groups"] = dict(path=path.name, sha256=file_sha256(path))
    _write(stage / MANIFEST_NAME, manifest)
    load_feature_bank(stage)
    for name in [*(record["path"] for record in manifest["files"].values()), MANIFEST_NAME]:
        existing = output / name
        if existing.exists():
            if file_sha256(existing) != file_sha256(stage / name):
                raise ValueError(f"OOF partial bank artifact mismatch: {name}")
            (stage / name).unlink()
        else:
            os.rename(stage / name, existing)
    stage.rmdir()
    return load_feature_bank(output)


def build_oof_bank(source_bank_dir, checkpoint_path, imagenet_path, output_dir, config=None) -> FeatureBank:
    """Build or validate/reuse a complete bank; preserve incompatible evidence."""
    cfg = _config(config)
    source, output = Path(source_bank_dir).resolve(), Path(output_dir).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("OOF output and source bank must be separate directories")
    bank = load_feature_bank(source)
    proof = verify_frozen_backbone(checkpoint_path, imagenet_path)
    if bank.manifest["recipe"].get("checkpoint_sha256") != proof["checkpoint_sha256"]:
        raise ValueError("Source bank checkpoint hash differs from verified checkpoint")
    folds = make_instance_folds(bank.groups, cfg["seed"])
    code_root = Path(__file__).resolve().parents[1]
    recipe = dict(kind="instance_disjoint_nested_oof_v1", config=cfg, source_fingerprint=bank.fingerprint,
                  source_manifest_sha256=file_sha256(source / MANIFEST_NAME),
                  source_files_sha256={k: v["sha256"] for k, v in bank.manifest["files"].items()},
                  backbone_proof=proof, folds=folds, normalization="identity",
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                  code_sha256={name: file_sha256(code_root / name) for name in
                               ("policy/oof.py", "policy/feature_bank.py", "vision/calibration.py", "vision/model.py", "vision/dataset.py")})
    recipe_hash = _canonical_hash(recipe)
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / "run_recipe.json"
    if recipe_path.exists():
        if _read(recipe_path) != recipe:
            raise ValueError("OOF recipe changed; use an independent output directory")
    elif any(output.iterdir()):
        raise ValueError("OOF output is incomplete without a run recipe")
    else:
        _write(recipe_path, recipe)
    if (output / MANIFEST_NAME).exists():
        cached = load_feature_bank(output)
        if cached.manifest["recipe"].get("run_recipe") != recipe:
            raise ValueError("OOF bank recipe mismatch")
        _verify_files(output, cached.manifest["recipe"].get("artifacts_sha256", {}), _artifact_names(folds))
        return cached
    _retain_json(output / "folds.json", folds)
    ledger_path = output / "head_receipts.json"
    if ledger_path.exists():
        ledger = _read(ledger_path)
        if ledger.get("run_recipe_sha256") != recipe_hash or not isinstance(ledger.get("heads"), dict):
            raise ValueError("OOF head receipt recipe mismatch")
        allowed = {f"outer_{o}{suffix}" for o in range(3) for suffix in ("", "_inner_0", "_inner_1")}
        if set(ledger["heads"]) - allowed:
            raise ValueError("Unexpected OOF head receipt")
        for name, checksum in ledger["heads"].items():
            directory = output / "heads" / name
            _verify_files(directory, {"summary.json": checksum}, {"summary.json"})
            _verify_files(directory, _read(directory / "summary.json").get("artifacts_sha256", {}), HEAD_FILES)
    else:
        if (output / "heads").exists() and any((output / "heads").iterdir()):
            raise ValueError("Missing OOF completed head receipts")
        _write(ledger_path, dict(run_recipe_sha256=recipe_hash, heads={}))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(cfg["cpu_threads"])
    groups, probabilities = copy.deepcopy(bank.groups), bank.probabilities.copy()
    frozen = []
    try:
        for fold in folds:
            outer = fold["outer_fold"]
            pooled_logits, pooled_labels = [], []
            for inner in fold["inner_folds"]:
                cal_ids = inner["calibration_instance_ids"]
                spec = dict(name=f"outer_{outer}_inner_{inner['inner_fold']}", outer_fold=outer,
                            fit_instance_ids=inner["fit_instance_ids"], heldout_instance_ids=fold["heldout_instance_ids"],
                            calibration_instance_ids=cal_ids, logits_source_instance_ids=cal_ids, temperature=1.)
                model = _head(bank, spec, cfg, output, recipe_hash)
                x, y, _ = _rows(bank, cal_ids)
                with torch.inference_mode():
                    pooled_logits.append(model(x))
                pooled_labels.append(y)
            logits, labels = torch.cat(pooled_logits), torch.cat(pooled_labels)
            temperature = float(fit_temperature(logits, labels))
            calibration = dict(outer_fold=outer, temperature=temperature, fit_instance_ids=fold["fit_instance_ids"],
                               calibration_instance_ids=fold["fit_instance_ids"], heldout_instance_ids=fold["heldout_instance_ids"],
                               inner_folds=fold["inner_folds"], logits_source="disjoint_inner_heads",
                               raw=classification_metrics(logits, labels), calibrated=classification_metrics(logits, labels, temperature),
                               distribution_mismatch="Inner heads fit 12 instances; outer heads fit 24.", run_recipe_sha256=recipe_hash)
            _retain_json(output / f"fold_{outer}_calibration.json", calibration)
            spec = dict(name=f"outer_{outer}", outer_fold=outer, fit_instance_ids=fold["fit_instance_ids"],
                        heldout_instance_ids=fold["heldout_instance_ids"], calibration_instance_ids=fold["fit_instance_ids"],
                        logits_source_instance_ids=fold["heldout_instance_ids"], temperature=temperature)
            model = _head(bank, spec, cfg, output, recipe_hash)
            x, _, indices = _rows(bank, fold["heldout_instance_ids"], labels=False)
            with torch.inference_mode():
                held_logits = model(x)
                probabilities[indices] = torch.softmax(held_logits / temperature, dim=1).numpy().reshape(-1, 6, 6)
            for index in indices:
                groups[index]["oof"] = dict(outer_fold=outer, head=f"heads/outer_{outer}/checkpoint.pt",
                                           temperature=temperature, fit_instance_ids=fold["fit_instance_ids"],
                                           calibration_instance_ids=fold["fit_instance_ids"])
            frozen.append((fold, held_logits, temperature))
        # All nine heads and all three temperatures are fixed before outer labels.
        reports = []
        for fold, logits, temperature in frozen:
            _, labels, _ = _rows(bank, fold["heldout_instance_ids"])
            reports.append(dict(outer_fold=fold["outer_fold"], temperature=temperature,
                                raw=_diagnostics(logits, labels, 1.), calibrated=_diagnostics(logits, labels, temperature)))
        _retain_json(output / "fold_report.json", dict(used_for_selection=False, folds=reports,
                     calibration_transfer="Inner heads fit 12 instances; outer heads fit 24.",
                     label_use="Each fold diagnostic uses its outer-held labels only after all heads and temperatures are frozen; no head/calibrator fits its own outer-held instances."))
        artifacts = {name: file_sha256(output / name) for name in sorted(_artifact_names(folds))}
        final_recipe = dict(run_recipe=recipe, artifacts_sha256=artifacts)
        manifest = dict(schema_version=SCHEMA_VERSION, state="COMPLETE", recipe=final_recipe,
                        fingerprint=_canonical_hash(final_recipe), class_names=list(CLASS_NAMES), view_ids=list(VIEW_IDS),
                        group_count=len(groups), counts=bank.manifest["counts"], files={},
                        source_paths=dict(source_bank=str(source), checkpoint=str(Path(checkpoint_path).resolve()),
                                          imagenet=str(Path(imagenet_path).resolve())))
        result = FeatureBank(groups, probabilities, bank.embeddings.copy(), bank.positions.copy(), bank.radii.copy(), manifest)
        return _save_bank(result, output)
    finally:
        torch.set_num_threads(previous_threads)
