"""Synthetic shifted conditions, recognizer features, and instance-disjoint training probabilities.

The real low-light and occlusion renders exist only for test instances. This
module derives two image-space approximations from the normal-light renders of
training and validation instances, so that stopping and fusion rules can be
selected and policies trained on shifted observations without touching the
test set. Synthetic groups copy their parent's camera poses and radius; only the
pixels change. Training probabilities are replaced by nested out-of-fold linear
heads in the same instance-disjoint scheme as ``policy.oof``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from policy.feature_bank import (ARRAY_SHAPES, CODE_DEPENDENCIES as BANK_CODE, MANIFEST_NAME, SCHEMA_VERSION,
                                 FeatureBank, _canonical_hash, _group_prepared_rows, load_feature_bank)
from policy.oof import _config as _oof_config, _fit_head, _rows, make_instance_folds
from vision.calibration import classification_metrics, fit_temperature
from vision.dataset import (CLASS_NAMES, FINAL_TEST_SPLIT, SPLITS, SYNTHETIC_CONDITIONS, VIEW_IDS, FinalTestAccessError,
                            PreparedImageDataset, file_sha256)
from vision.inference import ResNet18Recognizer
from vision.preprocessing import normalize_chw

# 0.1 radiance scale under a 2.2 display gamma: 0.1 ** (1 / 2.2). The paired real
# renders measure 0.399; the registered value is kept and the measurement reported.
SYNTHETIC_LOW_LIGHT_SCALE = 0.35
OCCLUDER_GREY = 110
# Per-view flat slab as fractions of the frame: (width, height, centre_x, centre_y).
# The real occluder (0.35 x 0.7 of the object, 0.75 forward, 0.22 lateral) sits
# between the FRONT camera and the object; CLOSER sees it twice as large, the
# side views see its thin edge, TOP sees a thin bar, BACK sees nothing.
OCCLUDER_RULES = {
    "FRONT": (0.12, 0.25, 0.44, 0.55),
    "CLOSER": (0.24, 0.50, 0.38, 0.55),
    "LEFT": (0.04, 0.25, 0.30, 0.55),
    "RIGHT": (0.04, 0.25, 0.70, 0.55),
    "TOP": (0.12, 0.03, 0.44, 0.65),
    "BACK": None,
}
CODE_DEPENDENCIES = tuple(sorted(set(BANK_CODE) | {"policy/shift_bank.py", "policy/oof.py", "vision/calibration.py"}))


def synthesize_views(images: np.ndarray, condition: str, *, low_light_scale: float = SYNTHETIC_LOW_LIGHT_SCALE) -> np.ndarray:
    """Return the six views [6,3,H,W] uint8 under one synthetic condition, deterministically."""
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[:2] != (len(VIEW_IDS), 3):
        raise ValueError("synthesize_views expects uint8 [6,3,H,W] views in the fixed view order")
    if condition == "synthetic_low_light":
        if not 0 < low_light_scale < 1:
            raise ValueError("low_light_scale must lie in (0, 1)")
        return np.clip(np.round(images.astype(np.float64) * low_light_scale), 0, 255).astype(np.uint8)
    if condition == "synthetic_occlusion":
        result = images.copy()
        height, width = images.shape[2:]
        for index, view in enumerate(VIEW_IDS):
            rule = OCCLUDER_RULES[view]
            if rule is None:
                continue
            box_w, box_h, centre_x, centre_y = rule
            w, h = max(1, int(round(box_w * width))), max(1, int(round(box_h * height)))
            left = int(round(centre_x * width - w / 2))
            top = int(round(centre_y * height - h / 2))
            left, top = max(0, min(width - w, left)), max(0, min(height - h, top))
            result[index, :, top:top + h, left:left + w] = OCCLUDER_GREY
        return result
    raise ValueError(f"unknown synthetic condition: {condition}")


def synthetic_group(parent: dict, condition: str, source_root: str, images: list[str]) -> dict:
    """Copy a parent group's metadata and camera data under a synthetic condition."""
    if condition not in SYNTHETIC_CONDITIONS or parent["condition"] != "iid_normal" or parent["split"] == "test":
        raise ValueError("Synthetic groups derive from normal-light train/val groups only")
    group = copy.deepcopy(parent)
    for key in ("image_sha256", "pixel_sha256", "oof"):
        group.pop(key, None)
    group.update(condition=condition, group_id=f"{parent['group_id']}__{condition}", source_root=source_root,
                 images=list(images), synthetic_from=parent["group_id"])
    parameters = group.setdefault("scene_parameters", {})
    if isinstance(parameters, dict):
        parameters = copy.deepcopy(parameters)
        parameters["synthetic_condition"] = condition
        group["scene_parameters"] = parameters
    return group


def recognizer_outputs(recognizer: ResNet18Recognizer, images: np.ndarray, batch_size: int = 64):
    """Calibrated probabilities [N,6] and embeddings [N,512] for uint8 [N,3,H,W] images."""
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("recognizer_outputs expects uint8 [N,3,H,W] images")
    model = recognizer.model
    model.requires_grad_(False).float().eval()
    probabilities = np.empty((len(images), 6), dtype=np.float32)
    embeddings = np.empty((len(images), 512), dtype=np.float32)
    with torch.inference_mode(), torch.autocast(device_type=recognizer.device.type, enabled=False):
        for start in range(0, len(images), batch_size):
            batch = torch.stack([normalize_chw(image) for image in images[start:start + batch_size]])
            logits, vectors = model.forward_with_embedding(batch.to(recognizer.device, dtype=torch.float32))
            probabilities[start:start + len(batch)] = torch.softmax(logits / recognizer.temperature, dim=1).float().cpu().numpy()
            embeddings[start:start + len(batch)] = vectors.float().cpu().numpy()
    return probabilities, embeddings


def oof_training_probabilities(groups: list, embeddings: np.ndarray, probabilities: np.ndarray, config=None):
    """Replace every training row (all conditions) with nested instance-disjoint head outputs."""
    cfg = _oof_config(config)
    folds = make_instance_folds(groups, cfg["seed"])
    bank = SimpleNamespace(groups=groups, embeddings=embeddings)
    result, annotations, calibrations = probabilities.copy(), {}, []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(cfg["cpu_threads"])
    try:
        for fold in folds:
            pooled_logits, pooled_labels = [], []
            for inner in fold["inner_folds"]:
                state, _ = _fit_head(bank, inner["fit_instance_ids"], cfg)
                head = torch.nn.Linear(512, 6)
                head.load_state_dict(state)
                x, y, _ = _rows(bank, inner["calibration_instance_ids"])
                with torch.inference_mode():
                    pooled_logits.append(head(x))
                pooled_labels.append(y)
            logits, labels = torch.cat(pooled_logits), torch.cat(pooled_labels)
            temperature = float(fit_temperature(logits, labels))
            state, history = _fit_head(bank, fold["fit_instance_ids"], cfg)
            head = torch.nn.Linear(512, 6)
            head.load_state_dict(state)
            x, _, indices = _rows(bank, fold["heldout_instance_ids"], labels=False)
            with torch.inference_mode():
                held = torch.softmax(head(x) / temperature, dim=1).numpy().reshape(-1, 6, 6)
            result[indices] = held.astype(np.float32)
            for index in indices:
                annotations[index] = dict(outer_fold=fold["outer_fold"], temperature=temperature,
                                          fit_instance_ids=fold["fit_instance_ids"])
            calibrations.append(dict(outer_fold=fold["outer_fold"], temperature=temperature,
                                     fitting_rows=len(x), final_epoch=history[-1],
                                     inner_calibration=classification_metrics(logits, labels, temperature)))
    finally:
        torch.set_num_threads(previous_threads)
    return result, annotations, dict(config=cfg, folds=folds, calibrations=calibrations)


def save_feature_bank(groups, arrays: dict, manifest_fields: dict, output_dir: Path) -> FeatureBank:
    """Write arrays, groups and a manifest that ``load_feature_bank`` verifies."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".bank_", dir=output_dir))
    manifest = dict(schema_version=SCHEMA_VERSION, state="COMPLETE", class_names=list(CLASS_NAMES),
                    view_ids=list(VIEW_IDS), group_count=len(groups),
                    counts={split: sum(g["split"] == split for g in groups)
                            for split in SPLITS + ((FINAL_TEST_SPLIT,) if any(g["split"] == FINAL_TEST_SPLIT for g in groups) else ())},
                    files={},
                    **manifest_fields)
    manifest["fingerprint"] = _canonical_hash(manifest["recipe"])
    for name in ARRAY_SHAPES:
        path = stage / f"{name}.npy"
        array = np.ascontiguousarray(arrays[name], dtype=np.float32)
        np.save(path, array, allow_pickle=False)
        manifest["files"][name] = dict(path=path.name, sha256=file_sha256(path), shape=list(array.shape), dtype="float32")
    groups_path = stage / "groups.json"
    groups_path.write_text(json.dumps(groups, ensure_ascii=True, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    manifest["files"]["groups"] = dict(path=groups_path.name, sha256=file_sha256(groups_path))
    (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    load_feature_bank(stage)
    for path in list(stage.iterdir()):
        os.replace(path, output_dir / path.name)
    stage.rmdir()
    return load_feature_bank(output_dir)


def _write_png(path: Path, chw: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(chw.transpose(1, 2, 0))).save(path, format="PNG")


def _stack_groups(datasets, source_root, image_size):
    """Group a prepared cache into [G,6,3,H,W] uint8 stacks with poses and radii."""
    groups, references, positions, radii = _group_prepared_rows(datasets, source_root)
    stacks = np.empty((len(groups), 6, 3, image_size, image_size), dtype=np.uint8)
    for (split, row_index), (group_index, view_index) in references.items():
        stacks[group_index, view_index] = datasets[split].images[row_index]
    return groups, stacks, positions, radii


def filter_train_val_conditions(groups, stacks, positions, radii, conditions):
    """Drop train/val groups outside ``conditions``; test groups keep every condition (evaluation)."""
    if conditions is None:
        return groups, stacks, positions, radii
    keep = [i for i, g in enumerate(groups) if g["split"] == "test" or g["condition"] in conditions]
    return [groups[i] for i in keep], stacks[keep], positions[keep], radii[keep]


def build_shift_bank(prepared_dir, checkpoint_path, calibration_path, output_dir, *, device="cpu",
                     low_light_scale: float = SYNTHETIC_LOW_LIGHT_SCALE, oof_config=None, batch_size=64,
                     supplement_dir=None, synthetic: bool = True, exclude_instance_ids=(),
                     train_val_conditions=None) -> FeatureBank:
    """Build (or verify and reuse) the bank with OOF training probabilities.

    Always holds the real v2 groups. ``supplement_dir`` adds real shifted train/val groups
    from a prepared supplement; ``synthetic`` adds image-space shifted copies of the normal
    train/val groups. A bank needs at least one of the two to carry shifted training data,
    unless ``train_val_conditions`` restricts training and validation groups to those
    conditions (methodology v3: Normal only); test groups always keep every condition.
    """
    conditions = None if train_val_conditions is None else tuple(train_val_conditions)
    if supplement_dir is None and not synthetic and conditions is None:
        raise ValueError("A shift bank needs real shifted groups, synthetic ones, or both")
    if conditions is not None and synthetic:
        raise ValueError("Synthetic shifts cannot be combined with a train/validation condition filter")
    prepared_dir, output_dir = Path(prepared_dir).resolve(), Path(output_dir).resolve()
    checkpoint_path, calibration_path = Path(checkpoint_path).resolve(), Path(calibration_path).resolve()
    root = Path(__file__).resolve().parents[1]
    prepared_manifest = json.loads((prepared_dir / "prepared_manifest.json").read_text(encoding="utf-8"))
    supplement_dirs = ([] if supplement_dir is None else [supplement_dir] if isinstance(supplement_dir, (str, Path))
                       else list(supplement_dir))
    supplement_dirs = [Path(d).resolve() for d in supplement_dirs]
    supplement_manifests = [json.loads((d / "prepared_manifest.json").read_text(encoding="utf-8")) for d in supplement_dirs]
    for supplement_manifest in supplement_manifests:
        if (supplement_manifest["image_size"] != prepared_manifest["image_size"]
                or supplement_manifest["preprocessing"] != prepared_manifest["preprocessing"]):
            raise ValueError("Supplement image size or preprocessing differs from the primary cache")
    excluded = frozenset(exclude_instance_ids)
    recipe = dict(kind="shift_bank_v4", prepared_fingerprint=prepared_manifest["fingerprint"],
                  supplement_fingerprint=(None if not supplement_manifests else supplement_manifests[0]["fingerprint"]
                                          if len(supplement_manifests) == 1 else [m["fingerprint"] for m in supplement_manifests]),
                  synthetic=bool(synthetic),
                  checkpoint_sha256=file_sha256(checkpoint_path), calibration_sha256=file_sha256(calibration_path),
                  low_light_scale=float(low_light_scale), occluder_rules={k: list(v) if v else None for k, v in OCCLUDER_RULES.items()},
                  occluder_grey=OCCLUDER_GREY, synthetic_conditions=list(SYNTHETIC_CONDITIONS),
                  oof=_oof_config(oof_config), torch_version=str(torch.__version__),
                  code_sha256={name: file_sha256(root / name) for name in CODE_DEPENDENCIES})
    if conditions is not None:
        recipe["train_val_conditions"] = sorted(conditions)
    if (output_dir / MANIFEST_NAME).exists():
        bank = load_feature_bank(output_dir)
        if bank.manifest["recipe"] != recipe:
            raise ValueError("Shift bank recipe changed; use a new output directory")
        print(f"REUSED checked shift bank: {len(bank)} groups", flush=True)
        return bank
    if output_dir.exists() and any(p.name != "synthetic_images" for p in output_dir.iterdir()):
        raise ValueError("Shift bank output is incomplete; use an empty directory")
    recognizer = ResNet18Recognizer(checkpoint_path, device=device, calibration_path=calibration_path)
    size = recognizer.image_size
    if size != prepared_manifest["image_size"]:
        raise ValueError("Recognizer input size differs from the prepared cache")
    def kept(groups, stacks, positions, radii):
        return filter_train_val_conditions(groups, stacks, positions, radii, conditions)

    datasets = {split: PreparedImageDataset(prepared_dir, split) for split in SPLITS}
    groups, stacks, positions, radii = kept(*_stack_groups(datasets, prepared_manifest["source_root"], size))
    all_groups, all_stacks, all_positions, all_radii = [list(groups)], [stacks], [positions], [radii]
    for directory, supplement_manifest in zip(supplement_dirs, supplement_manifests):
        supplement = {split: PreparedImageDataset(directory, split) for split in ("train", "val")}
        s_groups, s_stacks, s_positions, s_radii = kept(*_stack_groups(supplement, supplement_manifest["source_root"], size))
        all_groups.append(s_groups)
        all_stacks.append(s_stacks)
        all_positions.append(s_positions)
        all_radii.append(s_radii)
        print(f"SUPPLEMENT groups: {len(s_groups)} from {directory}", flush=True)
    synthetic_root = output_dir / "synthetic_images"
    if synthetic:
        parents = [i for i, g in enumerate(groups) if g["split"] != "test" and g["condition"] == "iid_normal"]
        for condition in SYNTHETIC_CONDITIONS:
            synthetic_stack = np.empty((len(parents), 6, 3, size, size), dtype=np.uint8)
            made = []
            for slot, index in enumerate(parents):
                parent = groups[index]
                views = synthesize_views(stacks[index], condition, low_light_scale=low_light_scale)
                synthetic_stack[slot] = views
                relative = [f"{parent['split']}/{parent['class_name']}/{parent['instance_id']}/start_{parent['start_index']:03d}/{condition}/{view}.png"
                            for view in VIEW_IDS]
                for view_index, name in enumerate(relative):
                    _write_png(synthetic_root / name, views[view_index])
                made.append(synthetic_group(parent, condition, str(synthetic_root), relative))
            print(f"SYNTHETIC {condition}: {len(parents)} groups", flush=True)
            all_groups.append(made)
            all_stacks.append(synthetic_stack)
            all_positions.append(positions[parents])
            all_radii.append(radii[parents])
    merged_groups = [group for part in all_groups for group in part]
    if any(g["split"] == FINAL_TEST_SPLIT or g["instance_id"] in excluded for g in merged_groups):
        raise FinalTestAccessError("Final-test objects must never enter the training/selection bank")
    if conditions is not None and any(g["split"] != "test" and g["condition"] not in conditions for g in merged_groups):
        raise ValueError("A training or validation group outside the condition filter entered the bank")
    stack = np.concatenate(all_stacks)
    print(f"INFERRING {len(merged_groups)} groups", flush=True)
    probabilities, embeddings = recognizer_outputs(recognizer, stack.reshape(-1, 3, size, size), batch_size)
    probabilities, embeddings = probabilities.reshape(len(merged_groups), 6, 6), embeddings.reshape(len(merged_groups), 6, 512)
    del stack, all_stacks
    print("OOF training probabilities", flush=True)
    probabilities, annotations, oof_report = oof_training_probabilities(merged_groups, embeddings, probabilities, oof_config)
    for index, note in annotations.items():
        merged_groups[index]["oof"] = note
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "oof_report.json").write_text(json.dumps(oof_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    arrays = dict(probabilities=probabilities, embeddings=embeddings,
                  positions=np.concatenate(all_positions), radii=np.concatenate(all_radii))
    manifest_fields = dict(recipe=recipe, source_paths=dict(prepared_dir=str(prepared_dir), checkpoint=str(checkpoint_path),
        calibration=str(calibration_path), synthetic_images=str(synthetic_root),
        supplement_dir=[str(d) for d in supplement_dirs] or None))
    return save_feature_bank(merged_groups, arrays, manifest_fields, output_dir)


def build_final_test_bank(prepared_dir, checkpoint_path, calibration_path, output_dir, *, allow_final_test=False,
                          device="cpu", batch_size=64, frozen_receipt_sha256=None) -> FeatureBank:
    """Recognizer outputs for the final-test objects only, with the frozen recognizer and temperature.

    No head is refitted and no label is read for any decision: probabilities come straight from
    the frozen checkpoint and its validation calibration. Requires allow_final_test=True.
    """
    if not allow_final_test:
        raise FinalTestAccessError("Building the final-test bank requires allow_final_test=True")
    prepared_dir, output_dir = Path(prepared_dir).resolve(), Path(output_dir).resolve()
    checkpoint_path, calibration_path = Path(checkpoint_path).resolve(), Path(calibration_path).resolve()
    root = Path(__file__).resolve().parents[1]
    prepared_manifest = json.loads((prepared_dir / "prepared_manifest.json").read_text(encoding="utf-8"))
    if set(prepared_manifest["splits"]) != {FINAL_TEST_SPLIT}:
        raise ValueError("The final-test cache must contain the final_test split only")
    recipe = dict(kind="final_test_bank_v1", prepared_fingerprint=prepared_manifest["fingerprint"],
                  checkpoint_sha256=file_sha256(checkpoint_path), calibration_sha256=file_sha256(calibration_path),
                  frozen_receipt_sha256=frozen_receipt_sha256, torch_version=str(torch.__version__),
                  code_sha256={name: file_sha256(root / name) for name in CODE_DEPENDENCIES})
    if (output_dir / MANIFEST_NAME).exists():
        bank = load_feature_bank(output_dir)
        if bank.manifest["recipe"] != recipe:
            raise ValueError("Final-test bank recipe changed; use a new output directory")
        return bank
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Final-test bank output is incomplete; use an empty directory")
    recognizer = ResNet18Recognizer(checkpoint_path, device=device, calibration_path=calibration_path)
    size = recognizer.image_size
    datasets = {FINAL_TEST_SPLIT: PreparedImageDataset(prepared_dir, FINAL_TEST_SPLIT, allow_final_test=True)}
    groups, stacks, positions, radii = _stack_groups(datasets, prepared_manifest["source_root"], size)
    probabilities, embeddings = recognizer_outputs(recognizer, stacks.reshape(-1, 3, size, size), batch_size)
    arrays = dict(probabilities=probabilities.reshape(len(groups), 6, 6), embeddings=embeddings.reshape(len(groups), 6, 512),
                  positions=positions, radii=radii)
    manifest_fields = dict(recipe=recipe, source_paths=dict(prepared_dir=str(prepared_dir), checkpoint=str(checkpoint_path),
                                                            calibration=str(calibration_path)))
    return save_feature_bank(groups, arrays, manifest_fields, output_dir)
