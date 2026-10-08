"""Reproducible BC development, frozen selection, then matched held-out evaluation."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from evaluation.bc_report import select_stop_threshold, save_reports, save_episode_previews
from policy.actions import ACTION_NAMES
from policy.offline import (EpisodeProtocol, OfflineEpisode, RandomPolicy, CoveragePolicy,
                            OraclePolicy, generate_demonstrations, run_episode)
from policy.train_bc import DEFAULT_CONFIG as TRAIN_DEFAULTS, VARIANTS, LearnedBCPolicy, train_bc

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(training_seeds=[11, 23, 37], random_seeds=list(range(20261007, 20261017)),
                cost_weight=.05, max_views=4, training=TRAIN_DEFAULTS)
CODE_FILES = ('policy/feature_bank.py', 'policy/offline.py', 'policy/train_bc.py',
              'policy/behavioral_cloning.py', 'policy/actions.py', 'policy/inference.py',
              'policy/pipeline.py', 'vision/uncertainty.py', 'evaluation/bc_report.py')


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def _check_pairs(bank):
    triples = {}
    for index, group in enumerate(bank.groups):
        key = group['instance_id'], group['start_index'], group['seed']
        conditions = triples.setdefault(key, {})
        if group['condition'] in conditions:
            raise ValueError('Duplicate paired test condition')
        conditions[group['condition']] = index
    for conditions in triples.values():
        if set(conditions) != {'iid_normal', 'low_light', 'partial_occlusion'}:
            raise ValueError('Test groups require three paired conditions')
        normal = conditions['iid_normal']
        for index in conditions.values():
            if (not np.array_equal(bank.positions[index], bank.positions[normal])
                    or bank.radii[index] != bank.radii[normal]
                    or bank.groups[index]['class_index'] != bank.groups[normal]['class_index']):
                raise ValueError('Paired test camera geometry or class differs')
            current, reference = bank.groups[index], bank.groups[normal]
            for key in ('camera_orientations_wxyz', 'camera_intrinsics'):
                if key not in current or key not in reference or current[key] != reference[key]:
                    raise ValueError(f'Paired test {key} differs or is missing')
            for key in ('object_world_matrix', 'object_center_m', 'object_rotation_xyz_degrees',
                        'normalization_scale', 'resolution_hw'):
                left, right = current.get('scene_parameters', {}), reference.get('scene_parameters', {})
                if key not in left or key not in right or left[key] != right[key]:
                    raise ValueError(f'Paired test {key} differs or is missing')


def _plot_learning(runs, output_dir):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, variant in zip(axes.ravel(), VARIANTS):
        for run in runs:
            if run['variant'] != variant:
                continue
            with (Path(output_dir) / 'models' / variant / f"seed_{run['seed']}" / 'metrics.csv').open() as stream:
                history = list(csv.DictReader(stream))
            ax.plot([int(r['epoch']) for r in history], [float(r['val_loss']) for r in history],
                    label=f"seed {run['seed']}")
        ax.set_title(variant)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation action cross entropy')
        ax.legend()
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('BC model selection uses validation decisions only')
    fig.savefig(Path(output_dir) / 'reports' / 'bc_learning_curves.png', dpi=140)
    plt.close(fig)


def run_pipeline(bank, output_dir, config=None, *, previews=True):
    """Run all four variants, using validation only until a selection receipt exists."""
    started = time.monotonic()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    supplied = config or {}
    if set(supplied) - set(DEFAULTS):
        raise ValueError('Unknown pipeline configuration key')
    cfg = DEFAULTS | supplied
    cfg['training'] = TRAIN_DEFAULTS | supplied.get('training', {})
    for name in ('training_seeds', 'random_seeds'):
        seeds = cfg[name]
        if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
            raise ValueError(f'{name} must be distinct nonnegative integer seeds')
    if cfg['max_views'] != 4:
        raise ValueError('This experiment requires exactly a four-observation maximum')
    recipe = dict(config=cfg, bank_fingerprint=bank.fingerprint, variants=list(VARIANTS),
                  fusion='arithmetic_mean', previews=previews,
                  code_sha256={name: file_sha(ROOT / name) for name in CODE_FILES})
    recipe_path = root / 'pipeline_recipe.json'
    if recipe_path.exists():
        if json.loads(recipe_path.read_text(encoding='utf-8')) != recipe:
            raise ValueError('Pipeline recipe mismatch; choose a new output directory')
    else:
        unexpected = [p.name for p in root.iterdir() if p.name not in ('feature_bank', 'console.log', 'console.stderr.log')]
        if unexpected:
            raise ValueError('Output files exist without a pipeline recipe')
        write_json(recipe_path, recipe)
    receipt = root / 'complete.json'
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding='utf-8'))
        if previous['recipe_sha256'] != json_sha(recipe):
            raise ValueError('Completion recipe mismatch')
        for relative, expected in previous['artifacts_sha256'].items():
            path = root / relative
            if not path.is_file() or file_sha(path) != expected:
                raise ValueError(f'Completed pipeline artifact mismatch: {relative}')
        print(f'REUSED checked BC pipeline: {root}', flush=True)
        return json.loads((root / 'summary.json').read_text(encoding='utf-8'))

    def status(state, **extra):
        write_json(root / 'status.json', dict(state=state, elapsed_seconds=time.monotonic()-started, **extra))
        print(state, json.dumps(extra), flush=True)

    try:
        train_bank, val_bank, test_bank = (bank.for_split(s) for s in ('train', 'val', 'test'))
        _check_pairs(test_bank)
        threshold_selection = select_stop_threshold(val_bank)
        protocol = EpisodeProtocol(threshold_selection['threshold'], cfg['cost_weight'], cfg['max_views'])
        protocol_record = dict(asdict(protocol), fusion='arithmetic_mean',
                               cost='euclidean_meters / group_camera_radius',
                               action_names=list(ACTION_NAMES), threshold_selection=threshold_selection,
                               bank_fingerprint=bank.fingerprint)
        write_json(root / 'protocol.json', protocol_record)
        identity = dict(bank_fingerprint=bank.fingerprint, protocol_sha256=json_sha(protocol_record),
                        pipeline_recipe_sha256=json_sha(recipe))
        status('GENERATING_DEMONSTRATIONS', threshold=protocol.stop_threshold)
        demonstrations = {}
        for split, selected_bank in [('train', train_bank), ('val', val_bank)]:
            data = generate_demonstrations(selected_bank, protocol)
            if not len(data['actions']):
                raise ValueError(f'No reachable {split} decisions; inspect recognizer/stopping protocol')
            demonstrations[split] = data
            path = root / f'{split}_demonstrations.npz'
            with path.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **data)
            os.replace(path.with_suffix('.tmp'), path)
        demo_report = {split: dict(states=len(data['actions']),
                                   action_counts=dict(zip(ACTION_NAMES, np.bincount(data['actions'], minlength=6).tolist())),
                                   represented_groups=len(np.unique(data['group_indices'])))
                       for split, data in demonstrations.items()}
        demo_report['identity'] = identity
        write_json(root / 'demonstrations.json', demo_report)
        training_runs = []
        for variant in VARIANTS:
            for seed in cfg['training_seeds']:
                status('TRAINING_BC', variant=variant, seed=seed, completed_runs=len(training_runs),
                       total_runs=len(VARIANTS)*len(cfg['training_seeds']))
                destination = root / 'models' / variant / f'seed_{seed}'
                training_runs.append(train_bc(demonstrations['train'], demonstrations['val'], destination,
                                             variant=variant, seed=seed, config=cfg['training'], identity=identity))
        checkpoints = {f"models/{r['variant']}/seed_{r['seed']}/best.pt": r['best_checkpoint_sha256'] for r in training_runs}
        for path, expected in checkpoints.items():
            if file_sha(root / path) != expected:
                raise ValueError('Selected checkpoint changed before evaluation')
        # This durable receipt precedes the first call that evaluates any test episode.
        frozen = dict(identity=identity, checkpoints=checkpoints, protocol=protocol_record,
                      selected_at_utc=datetime.now(timezone.utc).isoformat(), selection_split='val')
        frozen_path = root / 'selection_frozen.json'
        if frozen_path.exists():
            old = json.loads(frozen_path.read_text(encoding='utf-8'))
            if any(old.get(k) != frozen[k] for k in ('identity', 'checkpoints', 'protocol')):
                raise ValueError('Frozen model selection changed')
        else:
            write_json(frozen_path, frozen)
        status('EVALUATING_FROZEN_POLICIES', test_groups=len(test_bank.groups))
        policies = [('front_only', 0, None)]
        policies += [('random', seed, None) for seed in cfg['random_seeds']]
        policies += [('coverage', 0, CoveragePolicy()), ('oracle', 0, None)]
        for r in training_runs:
            learner = LearnedBCPolicy(root / 'models' / r['variant'] / f"seed_{r['seed']}" / 'best.pt')
            if learner.identity != identity:
                raise ValueError('Policy checkpoint identity differs from frozen protocol')
            policies.append((r['variant'], r['seed'], learner))
        records = []
        temporary = root / 'episodes.jsonl.tmp'
        with temporary.open('w', encoding='utf-8') as stream:
            for split_bank in (val_bank, test_bank):
                for method, seed, learned in policies:
                    for index, group in enumerate(split_bank.groups):
                        active_protocol = (EpisodeProtocol(protocol.stop_threshold, protocol.cost_weight, 1)
                                           if method == 'front_only' else protocol)
                        env = OfflineEpisode(split_bank, index, active_protocol)
                        if method == 'oracle':
                            policy = OraclePolicy(env)
                        elif method == 'random':
                            # Same random stream for the three conditions of each paired scene.
                            scene = f"{seed}:{group['instance_id']}:{group['start_index']}:{group['seed']}"
                            paired_seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], 'little')
                            policy = RandomPolicy(paired_seed)
                        else:
                            policy = learned or CoveragePolicy()
                        record = run_episode(env, policy, oracle_diagnostics=True)
                        record.update(method=method, policy_seed=seed)
                        records.append(record)
                        stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
                    print(f"EVALUATED {split_bank.groups[0]['split']} {method} seed={seed}: {len(split_bank.groups)}", flush=True)
        os.replace(temporary, root / 'episodes.jsonl')
        reports = save_reports(records, root / 'reports', protocol.stop_threshold)
        _plot_learning(training_runs, root)
        if previews:
            save_episode_previews(records, bank, root / 'reports')
        summary = dict(state='COMPLETE', recipe_sha256=json_sha(recipe), bank_fingerprint=bank.fingerprint,
                       train_groups=len(train_bank.groups), validation_groups=len(val_bank.groups),
                       test_groups=len(test_bank.groups), evaluated_episodes=len(records),
                       protocol=protocol_record, demonstrations=demo_report, training_runs=training_runs,
                       seed_summary=reports['seed_summary'], elapsed_seconds=time.monotonic()-started,
                       limitation='Offline discrete views. Oracle optimizes entropy, not guaranteed accuracy.')
        write_json(root / 'summary.json', summary)
        status('COMPLETE', evaluated_episodes=len(records))
        excluded = {'complete.json', 'console.log', 'console.stderr.log'}
        artifacts = {p.relative_to(root).as_posix(): file_sha(p) for p in root.rglob('*')
                     if p.is_file() and p.name not in excluded}
        write_json(receipt, dict(recipe_sha256=json_sha(recipe), artifacts_sha256=artifacts))
        return summary
    except BaseException as exc:
        status('FAILED', error=f'{type(exc).__name__}: {exc}')
        raise
