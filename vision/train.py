"""Reproducible two-stage ResNet18 training on an instance-disjoint cache."""
from __future__ import annotations

import hashlib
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
from torch.utils.data import DataLoader

DEFAULT_CONFIG = dict(seed=42, batch_size=64, num_workers=0, head_epochs=5,
                      finetune_epochs=25, head_lr=1e-3, backbone_lr=1e-5,
                      finetune_head_lr=1e-4, weight_decay=1e-4,
                      patience=7, pretrained=True, amp=True, cpu_threads=4,
                      augmentation=None)
# Training-only photometric and occlusion augmentation in pixel space. Brightness
# scales span the 0.1 light scale of the real low-light condition; erasing with a
# flat colour approximates an occluder. Validation is never augmented.
AUGMENTATION_DEFAULTS = dict(brightness_probability=.7, brightness_range=[.08, 1.],
                             gamma_probability=.5, gamma_range=[.8, 1.25],
                             erase_probability=.5, erase_area=[.05, .35], erase_aspect=[.3, 3.3],
                             flip_probability=.5, requantize=True)


def validate_augmentation(config):
    """Return the merged augmentation config, or None when augmentation is off."""
    if config is None:
        return None
    if not isinstance(config, dict) or set(config) - set(AUGMENTATION_DEFAULTS):
        raise ValueError('Unknown augmentation keys')
    cfg = AUGMENTATION_DEFAULTS | config
    for key in ('brightness_probability', 'gamma_probability', 'erase_probability', 'flip_probability'):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not 0 <= cfg[key] <= 1:
            raise ValueError(f'{key} must lie in [0, 1]')
    for key, low in (('brightness_range', 0.), ('gamma_range', 0.), ('erase_area', 0.), ('erase_aspect', 0.)):
        value = cfg[key]
        if (not isinstance(value, (list, tuple)) or len(value) != 2 or any(isinstance(v, bool) for v in value)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)
                or not low < value[0] <= value[1] or (key in ('brightness_range', 'erase_area') and value[1] > 1)):
            raise ValueError(f'{key} must be an ordered pair inside its valid interval')
        cfg[key] = [float(value[0]), float(value[1])]
    if not isinstance(cfg['requantize'], bool):
        raise ValueError('requantize must be boolean')
    return cfg


def augment_batch(images, config, generator):
    """Augment an ImageNet-normalized float batch [N,3,H,W] in pixel space, deterministically.

    All random draws come from ``generator`` (CPU) so an epoch replays exactly.
    """
    from vision.preprocessing import IMAGENET_MEAN, IMAGENET_STD
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError('augment_batch expects an [N,3,H,W] batch')
    count, _, height, width = images.shape
    device = images.device
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype, device=device).view(1, 3, 1, 1)
    pixels = (images * std + mean).clamp(0., 1.)

    def draw(*shape):
        return torch.rand(*shape, generator=generator)

    low, high = config['brightness_range']
    scale = torch.exp(draw(count) * (math.log(high) - math.log(low)) + math.log(low))
    scale = torch.where(draw(count) < config['brightness_probability'], scale, torch.ones(count))
    pixels = pixels * scale.to(device).view(count, 1, 1, 1)
    low, high = config['gamma_range']
    gamma = draw(count) * (high - low) + low
    gamma = torch.where(draw(count) < config['gamma_probability'], gamma, torch.ones(count))
    pixels = pixels.clamp(0., 1.) ** gamma.to(device).view(count, 1, 1, 1)
    erase = draw(count) < config['erase_probability']
    areas = draw(count) * (config['erase_area'][1] - config['erase_area'][0]) + config['erase_area'][0]
    low, high = config['erase_aspect']
    aspects = torch.exp(draw(count) * (math.log(high) - math.log(low)) + math.log(low))
    tops, lefts, colours = draw(count), draw(count), draw(count, 3)
    for index in range(count):
        if not bool(erase[index]):
            continue
        area = float(areas[index]) * height * width
        box_h = int(min(height, max(1, round(math.sqrt(area * float(aspects[index]))))))
        box_w = int(min(width, max(1, round(math.sqrt(area / float(aspects[index]))))))
        top = int(float(tops[index]) * (height - box_h + 1))
        left = int(float(lefts[index]) * (width - box_w + 1))
        pixels[index, :, top:top + box_h, left:left + box_w] = colours[index].to(device).view(3, 1, 1)
    flip = (draw(count) < config['flip_probability']).to(device)
    pixels = torch.where(flip.view(count, 1, 1, 1), pixels.flip(-1), pixels)
    if config['requantize']:
        pixels = torch.round(pixels * 255.) / 255.
    return (pixels - mean) / std


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def ensure_recipe(output_dir, recipe, *, resume):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / 'run_recipe.json'
    if target.exists():
        if not resume:
            raise FileExistsError('Output already has a run; pass --resume or choose another directory')
        if json.loads(target.read_text(encoding='utf-8')) != recipe:
            raise ValueError('Training recipe mismatch: use another output directory')
    else:
        if any(output_dir.iterdir()):
            raise FileExistsError('Output contains files without a run recipe; choose another directory')
        write_json(target, recipe)


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Keep FP32 evaluation stable across single-image and batched inference.
    # Training's explicitly enabled FP16 autocast remains separate.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def capture_rng_state():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(state[0], state[1].tolist(), state[2], state[3], state[4]),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng_state(state):
    random.setstate(state['python'])
    value = state['numpy']
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def make_optimizer(model, stage, config):
    model.set_training_stage(stage)
    if stage == 'head':
        groups = [dict(params=[p for p in model.parameters() if p.requires_grad], lr=config['head_lr'])]
    else:
        groups = [dict(params=[p for name, p in model.named_parameters()
                               if p.requires_grad and not name.startswith('backbone.fc.')], lr=config['backbone_lr']),
                  dict(params=[p for name, p in model.named_parameters()
                               if p.requires_grad and name.startswith('backbone.fc.')], lr=config['finetune_head_lr'])]
    return torch.optim.AdamW(groups, weight_decay=config['weight_decay'])


def run_epoch(model, loader, device, *, optimizer=None, scaler=None, amp=False,
              return_predictions=False, progress=None, augmentation=None, generator=None):
    training = optimizer is not None
    if augmentation is not None and (not training or generator is None):
        raise ValueError('Augmentation applies to training epochs and needs a generator')
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    predictions, targets, indices = [], [], []
    with torch.set_grad_enabled(training):
        for batch_index, (images, labels, row_indices) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if augmentation is not None:
                with torch.no_grad():
                    images = augment_batch(images, augmentation, generator)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training/validation loss')
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            n = labels.size(0)
            loss_sum += float(loss.detach()) * n
            correct += int((logits.detach().argmax(1) == labels).sum())
            count += n
            if return_predictions:
                predictions.append(logits.detach().float().cpu())
                targets.append(labels.cpu())
                indices.append(row_indices.cpu())
            if progress and ((batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader)):
                progress(batch_index + 1, len(loader), loss_sum / count)
    if not count:
        raise ValueError('Empty training/validation split')
    result = dict(loss=loss_sum / count, accuracy=correct / count, count=count)
    if return_predictions:
        result.update(logits=torch.cat(predictions), labels=torch.cat(targets), indices=torch.cat(indices))
    return result


def _history_csv(output_dir, history):
    import csv
    target = Path(output_dir) / 'metrics.csv'
    with target.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def run_training(prepared_dir, output_dir, config=None, *, device='cuda', resume=False, stop_after_epoch=None,
                 supplement_dir=None, exclude_instance_ids=(), holdout_instance_ids=(), development_dir=None,
                 train_conditions=None):
    """Two-stage training. ``supplement_dir`` (a path or a list of paths) adds prepared
    train/validation supplements: real shifted renders and/or new objects. A supplement may
    never repeat a primary image (same instance, start, condition and view). Without one the
    baseline trains and validates on normal light only. ``exclude_instance_ids`` (the final
    test) must not appear anywhere in training or validation; the check raises if it does.
    ``holdout_instance_ids`` (a strict out-of-fold outer fold) are training instances whose
    images are removed from training; they must not be validation instances, so neither
    early stopping nor the temperature ever sees them.

    Methodology v3 (both off by default): ``development_dir`` is a prepared development cache
    whose ``recognizer_val`` split drives early stopping and checkpoint selection and whose
    ``calibration`` split alone fits the temperature; the policy-validation objects (split
    ``val``) are then not used by the recognizer at all. ``train_conditions`` keeps only those
    visual conditions in the training data (e.g. ``("iid_normal",)``)."""
    from vision.dataset import (FINAL_TEST_SPLIT, CombinedPreparedDataset, ConditionSubsetDataset,
                                InstanceSubsetDataset, PreparedImageDataset)
    from vision.model import ResNet18Classifier
    from vision.calibration import fit_temperature, classification_metrics
    from vision.reporting import save_validation_report, plot_training_history
    import torchvision

    cfg = DEFAULT_CONFIG | (config or {})
    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f'Unknown training keys: {sorted(unknown)}')
    for key in ('batch_size', 'head_epochs', 'patience', 'cpu_threads'):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('finetune_epochs', 'num_workers', 'seed'):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    for key in ('head_lr', 'backbone_lr', 'finetune_head_lr', 'weight_decay'):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    cfg['augmentation'] = validate_augmentation(cfg['augmentation'])
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable in this Python environment')
    torch.set_num_threads(cfg['cpu_threads'])
    seed_everything(cfg['seed'])
    train_data = PreparedImageDataset(prepared_dir, 'train')
    val_data = PreparedImageDataset(prepared_dir, 'val')
    if any(row['condition'] != 'iid_normal' for row in train_data.rows + val_data.rows):
        raise ValueError('The baseline only trains and validates on normal lighting')
    supplements = [] if supplement_dir is None else [supplement_dir] if isinstance(supplement_dir, (str, Path)) else list(supplement_dir)
    if supplements:
        primary_keys = {(r['instance_id'], r.get('start_index'), r['condition'], r['view_id']) for r in train_data.rows + val_data.rows}
        train_data = CombinedPreparedDataset([train_data] + [PreparedImageDataset(d, 'train') for d in supplements])
        val_data = CombinedPreparedDataset([val_data] + [PreparedImageDataset(d, 'val') for d in supplements])
        extra = [row for part in train_data.parts[1:] + val_data.parts[1:] for row in part.rows]
        keys = [(r['instance_id'], r.get('start_index'), r['condition'], r['view_id']) for r in extra]
        if set(keys) & primary_keys or len(set(keys)) != len(keys):
            raise ValueError('A supplement repeats an image that is already in the primary cache or another supplement')
    calibration_data = None
    if development_dir is not None:
        val_data = PreparedImageDataset(development_dir, 'recognizer_val')
        calibration_data = PreparedImageDataset(development_dir, 'calibration')
    conditions = None
    if train_conditions is not None:
        conditions = tuple(train_conditions)
        train_data = ConditionSubsetDataset(train_data, conditions)
        if any(row['condition'] not in conditions for part in (val_data, calibration_data) if part is not None for row in part.rows):
            raise ValueError('Early stopping and calibration must use only the training conditions')
    calibration_rows = calibration_data.rows if calibration_data is not None else []
    excluded = frozenset(exclude_instance_ids)
    if any(row['split'] == FINAL_TEST_SPLIT or row['instance_id'] in excluded
           for row in train_data.rows + val_data.rows + calibration_rows):
        raise ValueError('Final-test objects must never enter recognizer training or calibration')
    if calibration_data is not None:
        train_ids, val_ids, cal_ids = ({row['instance_id'] for row in part.rows} for part in (train_data, val_data, calibration_data))
        if train_ids & cal_ids or val_ids & cal_ids:
            raise ValueError('Calibration objects must be disjoint from training and early-stopping objects')
    holdout = frozenset(holdout_instance_ids)
    if holdout:
        if holdout & excluded:
            raise ValueError('An instance cannot be both held out and excluded')
        if not holdout <= {row['instance_id'] for row in train_data.rows}:
            raise ValueError('Held-out instances must be training instances')
        if holdout & {row['instance_id'] for row in val_data.rows + calibration_rows}:
            raise ValueError('Held-out instances must never enter validation or calibration')
        train_data = InstanceSubsetDataset(train_data, holdout)
        if holdout & {row['instance_id'] for row in train_data.rows}:
            raise ValueError('A held-out instance remained in the training data')
    if {row['instance_id'] for row in train_data.rows} & {row['instance_id'] for row in val_data.rows}:
        raise ValueError('Training/validation instance leakage')
    source_root = Path(__file__).resolve().parents[1]
    capture_files = ('vision/train.py', 'vision/model.py', 'vision/dataset.py', 'vision/preprocessing.py',
                     'vision/calibration.py', 'vision/reporting.py')
    recipe = dict(architecture='resnet18', config=cfg, prepared_fingerprint=train_data.fingerprint,
                  class_names=train_data.manifest['class_names'], image_size=train_data.manifest['image_size'],
                  code_sha256={name:file_sha(source_root / name) for name in capture_files},
                  torch_version=str(torch.__version__), torchvision_version=str(torchvision.__version__),
                  device_type=device.type)
    if excluded:
        recipe['excluded_final_test_instances'] = sorted(excluded)
    if holdout:
        recipe['holdout_instance_ids'] = sorted(holdout)
    if calibration_data is not None:
        recipe['development'] = dict(fingerprint=calibration_data.fingerprint, early_stopping_split='recognizer_val',
                                     calibration_split='calibration')
    if conditions is not None:
        recipe['train_conditions'] = sorted(conditions)
    output_dir = Path(output_dir)
    existing_recipe = (output_dir / 'run_recipe.json').exists()
    ensure_recipe(output_dir, recipe, resume=resume)
    if resume and existing_recipe and not (output_dir / 'last.pt').is_file():
        raise FileNotFoundError('Cannot resume: last.pt is missing; preserve this run and use a new output directory')
    recipe_hash = digest_json(recipe)
    logger = logging.getLogger(f'resnet18.{output_dir.resolve()}')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(output_dir / 'training.log', encoding='utf-8')):
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(handler)
    started = time.monotonic()
    total_epochs = cfg['head_epochs'] + cfg['finetune_epochs']
    status = dict(state='INITIALIZING', epoch=0, total_epochs=total_epochs, device=str(device),
                  train_images=len(train_data), val_images=len(val_data), output_dir=str(output_dir.resolve()))

    def publish(**changes):
        status.update(changes, elapsed_seconds=round(time.monotonic() - started, 2))
        write_json(output_dir / 'status.json', status)

    publish()
    try:
        completed = (output_dir / 'training_summary.json').exists()
        checkpoint_path = output_dir / 'last.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True) if resume and checkpoint_path.exists() else None
        if checkpoint is not None and checkpoint['recipe_sha256'] != recipe_hash:
            raise ValueError('Checkpoint recipe mismatch')
        if resume and completed and checkpoint is not None:
            summary = json.loads((output_dir / 'training_summary.json').read_text(encoding='utf-8'))
            if summary.get('state') == 'COMPLETE':
                if file_sha(output_dir / 'best.pt') != summary['best_checkpoint_sha256']:
                    raise ValueError('Completed best checkpoint checksum mismatch')
                artifacts = summary.get('artifact_sha256', {})
                intact = bool(artifacts) and all((output_dir / name).is_file() and
                         file_sha(output_dir / name) == expected for name,expected in artifacts.items())
                if intact:
                    publish(state='COMPLETE', epoch=summary['completed_epochs'], resumed=True)
                    return summary
                logger.info('Final artifact missing or changed; rebuilding validation reports from saved best weights')
        write_json(output_dir / 'run_config.json', recipe)
        write_json(output_dir / 'environment.json', dict(python=__import__('sys').version, torch=str(torch.__version__),
                   torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None))
        model = ResNet18Classifier(pretrained=cfg['pretrained'] and checkpoint is None).to(device)
        epoch_start, history, best_loss, bad_epochs = 0, [], math.inf, 0
        optimizer, scheduler, last_stage = None, None, None
        scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'] and device.type == 'cuda')
        if checkpoint is not None:
            model.load_state_dict(checkpoint['model_state'])
            epoch_start, history = checkpoint['epoch'], checkpoint['history']
            best_loss, bad_epochs = checkpoint['best_loss'], checkpoint['bad_epochs']
            last_stage = checkpoint['stage']
            optimizer = make_optimizer(model, last_stage, cfg)
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            if last_stage == 'finetune':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['finetune_epochs'])
                scheduler.load_state_dict(checkpoint['scheduler_state'])
            scaler.load_state_dict(checkpoint['scaler_state'])
            restore_rng_state(checkpoint['rng_state'])
            logger.info('RESUMED after epoch %s', epoch_start)
        worker_args = dict(batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                           pin_memory=device.type == 'cuda', persistent_workers=cfg['num_workers'] > 0)
        generator = torch.Generator()
        train_loader = DataLoader(train_data, shuffle=True, generator=generator, **worker_args)
        val_loader = DataLoader(val_data, shuffle=False, **worker_args)
        logger.info('DATA train=%s val=%s input=%s device=%s', len(train_data), len(val_data), recipe['image_size'], device)
        early_stopped = bool(checkpoint and checkpoint.get('early_stopped', False))
        for epoch in range(epoch_start, total_epochs):
            if early_stopped:
                break
            stage = 'head' if epoch < cfg['head_epochs'] else 'finetune'
            if stage != last_stage:
                optimizer = make_optimizer(model, stage, cfg)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['finetune_epochs']) if stage == 'finetune' else None
                last_stage, bad_epochs = stage, 0
            generator.manual_seed(cfg['seed'] + epoch)
            begin = time.monotonic()
            rates = [g['lr'] for g in optimizer.param_groups]
            publish(state='TRAINING', epoch=epoch + 1, stage=stage, batch=0)

            def progress(batch, batches, loss):
                publish(batch=batch, batches=batches, running_train_loss=round(loss, 6))

            augmentation_generator = torch.Generator().manual_seed(cfg['seed'] * 1000 + epoch)
            train_result = run_epoch(model, train_loader, device, optimizer=optimizer, scaler=scaler,
                                     amp=cfg['amp'], progress=progress, augmentation=cfg['augmentation'],
                                     generator=augmentation_generator)
            publish(state='VALIDATING')
            val_result = run_epoch(model, val_loader, device)
            if scheduler is not None:
                scheduler.step()
            improved = val_result['loss'] < best_loss - 1e-8
            bad_epochs = 0 if improved else bad_epochs + 1
            if improved:
                best_loss = val_result['loss']
            early_stopped = stage == 'finetune' and bad_epochs >= cfg['patience']
            history.append(dict(epoch=epoch + 1, stage=stage, train_loss=train_result['loss'],
                                train_accuracy=train_result['accuracy'], val_loss=val_result['loss'],
                                val_accuracy=val_result['accuracy'], seconds=time.monotonic() - begin,
                                backbone_lr=rates[0], head_lr=rates[-1]))
            payload = dict(architecture='resnet18', model_state=model.state_dict(),
                           class_names=recipe['class_names'], image_size=recipe['image_size'], temperature=1.0,
                           epoch=epoch + 1, stage=stage, config=cfg, prepared_fingerprint=train_data.fingerprint,
                           recipe_sha256=recipe_hash, optimizer_state=optimizer.state_dict(),
                           scheduler_state=scheduler.state_dict() if scheduler else None,
                           scaler_state=scaler.state_dict(), rng_state=capture_rng_state(),
                           best_loss=best_loss, bad_epochs=bad_epochs, early_stopped=early_stopped, history=history)
            if improved:
                atomic_torch_save(payload, output_dir / 'best.pt')
            atomic_torch_save(payload, checkpoint_path)
            _history_csv(output_dir, history)
            logger.info('EPOCH %02d/%02d %s train_loss=%.5f train_acc=%.4f val_loss=%.5f val_acc=%.4f seconds=%.1f%s',
                        epoch + 1, total_epochs, stage, train_result['loss'], train_result['accuracy'],
                        val_result['loss'], val_result['accuracy'], history[-1]['seconds'], ' BEST' if improved else '')
            if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch and epoch + 1 < total_epochs and not early_stopped:
                publish(state='PAUSED_AT_EPOCH_BOUNDARY')
                return status.copy()
        publish(state='REPORTING', epoch=len(history))
        best = torch.load(output_dir / 'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(best['model_state'])
        validation = run_epoch(model, val_loader, device, return_predictions=True)
        order = validation['indices'].argsort()
        logits, labels = validation['logits'][order], validation['labels'][order]
        atomic_torch_save(dict(logits=logits, labels=labels, class_names=recipe['class_names']), output_dir / 'validation_logits.pt')
        if calibration_data is not None:
            # The temperature sees the calibration objects only, never the early-stopping ones.
            calibration_loader = DataLoader(calibration_data, shuffle=False, **worker_args)
            fitted = run_epoch(model, calibration_loader, device, return_predictions=True)
            cal_order = fitted['indices'].argsort()
            cal_logits, cal_labels = fitted['logits'][cal_order], fitted['labels'][cal_order]
            atomic_torch_save(dict(logits=cal_logits, labels=cal_labels, class_names=recipe['class_names']),
                              output_dir / 'calibration_logits.pt')
            temperature = fit_temperature(cal_logits, cal_labels)
        else:
            temperature = fit_temperature(logits, labels)
        uncalibrated = classification_metrics(logits, labels)
        # Report images come from the early-stopping rows' own source (the development cache in v3).
        source_path = (val_data if calibration_data is not None else train_data).manifest.get('source_root')
        calibrated = save_validation_report(output_dir / 'reports', logits, labels, val_data.rows,
                                             recipe['class_names'], temperature=temperature, source_root=source_path)
        calibration_record = dict(temperature=temperature, fitted_on='calibration' if calibration_data is not None else 'val',
                                  class_names=recipe['class_names'], best_checkpoint_sha256=file_sha(output_dir / 'best.pt'),
                                  uncalibrated_nll=uncalibrated['nll'], calibrated_nll=calibrated['nll'])
        if calibration_data is not None:
            calibration_record.update(calibration_instance_ids=sorted({row['instance_id'] for row in calibration_data.rows}),
                                      calibration_images=len(calibration_data),
                                      calibration_split_uncalibrated=classification_metrics(cal_logits, cal_labels),
                                      calibration_split_calibrated=classification_metrics(cal_logits, cal_labels, temperature))
        write_json(output_dir / 'calibration.json', calibration_record)
        plot_training_history(output_dir / 'reports', history)
        summary = dict(state='COMPLETE', completed_epochs=len(history), best_epoch=best['epoch'],
                       early_stopped=early_stopped, train_images=len(train_data), val_images=len(val_data),
                       test_images_evaluated=0, image_size=recipe['image_size'], seed=cfg['seed'],
                       temperature=temperature, uncalibrated=uncalibrated,
                       calibrated={key:calibrated[key] for key in ('accuracy','macro_f1','nll','ece')},
                       training_seconds=sum(row['seconds'] for row in history),
                       elapsed_seconds=time.monotonic() - started, best_checkpoint_sha256=file_sha(output_dir / 'best.pt'),
                       prepared_fingerprint=train_data.fingerprint)
        if holdout or calibration_data is not None:
            # Provenance: exactly which instances trained, early-stopped and calibrated this model.
            summary.update(training_instance_ids=sorted({row['instance_id'] for row in train_data.rows}),
                           early_stopping_instance_ids=sorted({row['instance_id'] for row in val_data.rows}),
                           calibration_instance_ids=sorted({row['instance_id'] for row in (calibration_data or val_data).rows}))
        if holdout:
            summary.update(holdout_instance_ids=sorted(holdout))
        if calibration_data is not None:
            summary.update(calibration_split='calibration', calibration_images=len(calibration_data))
        if conditions is not None:
            summary.update(train_conditions=sorted(conditions))
        _history_csv(output_dir, history)
        artifact_paths = [output_dir / name for name in ('best.pt','last.pt','calibration.json',
                          'validation_logits.pt','metrics.csv','run_config.json','environment.json')]
        if calibration_data is not None:
            artifact_paths.append(output_dir / 'calibration_logits.pt')
        artifact_paths += [path for path in (output_dir / 'reports').rglob('*') if path.is_file()]
        summary['artifact_sha256'] = {path.relative_to(output_dir).as_posix():file_sha(path)
                                     for path in artifact_paths}
        write_json(output_dir / 'training_summary.json', summary)
        publish(state='COMPLETE', best_epoch=best['epoch'], val_accuracy=calibrated['accuracy'])
        logger.info('COMPLETE best_epoch=%s val_accuracy=%.4f macro_f1=%.4f temperature=%.4f',
                    best['epoch'], calibrated['accuracy'], calibrated['macro_f1'], temperature)
        return summary
    except BaseException as exc:
        publish(state='FAILED', error=f'{type(exc).__name__}: {exc}')
        logger.exception('TRAINING FAILED')
        raise
    finally:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
