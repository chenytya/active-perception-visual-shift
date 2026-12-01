"""Frozen Phase 1/2 repeated benchmark, with matching entropy-cost0 BC ablations."""
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from evaluation.bc_report import paired_shift_drops, summarize_episodes
from evaluation.stop_diagnostics import AlwaysStopPolicy
from policy.feature_bank import load_feature_bank, MANIFEST_NAME
from policy.offline import (CoveragePolicy, EpisodeProtocol, FixedSequencePolicy, OfflineEpisode,
                            OraclePolicy, RandomPolicy, run_episode)
from policy.pipeline import _check_pairs, file_sha, json_sha, write_json
from policy.train_bc import DEFAULT_CONFIG, LearnedBCPolicy, train_bc
from policy.train_ppo import LearnedPPOPolicy
from vision.dataset import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 23, 37)
CONDITIONS = ('iid_normal', 'low_light', 'partial_occlusion')
DETERMINISTIC_METHODS = ('front_only', 'coverage', 'fixed_sequence', 'oracle')
METHOD_SEEDS = tuple((method, 0) for method in DETERMINISTIC_METHODS) + tuple(
    (method, seed) for method in ('random', 'bc_vanilla', 'bc_uncertainty', 'bc_history', 'bc_full', 'ppo')
    for seed in SEEDS)
EPISODES_PER_SPLIT = dict(val=120, test=360)
EXPECTED_EPISODES = {split: count * len(METHOD_SEEDS) for split, count in EPISODES_PER_SPLIT.items()}
CODE_DEPENDENCIES = ('evaluation/robustness.py', 'scripts/run_robustness_evaluation.py',
    'evaluation/bc_report.py', 'evaluation/stop_diagnostics.py', 'policy/offline.py',
    'policy/pipeline.py', 'policy/feature_bank.py', 'policy/train_bc.py',
    'policy/behavioral_cloning.py', 'policy/train_ppo.py', 'policy/ppo.py',
    'policy/actions.py', 'policy/inference.py', 'simulation/camera_views.py',
    'vision/uncertainty.py', 'vision/calibration.py', 'vision/dataset.py')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _verify_hashes(root, hashes):
    root = Path(root).resolve()
    if not hashes:
        raise ValueError('Missing checksum receipt')
    for name, expected in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha(path) != expected:
            raise ValueError(f'Artifact checksum/path mismatch: {name}')


def _verify_receipt(root):
    receipt = _read(Path(root) / 'complete.json')
    _verify_hashes(root, receipt.get('artifacts_sha256', {}))
    return receipt


def random_scene_seed(seed, group):
    scene = f"{seed}:{group['instance_id']}:{group['start_index']}:{group['seed']}"
    return int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], 'little')


def _check_population(bank):
    expected = {'train': 720, 'val': 120, 'test': 360}
    if Counter(g['split'] for g in bank.groups) != expected:
        raise ValueError('Benchmark population differs from registration')
    for split, instances, starts in (('train', 6, 20), ('val', 2, 10), ('test', 2, 10)):
        for cls in CLASS_NAMES:
            group = [g for g in bank.groups if g['split'] == split and g['class_name'] == cls]
            if len({g['instance_id'] for g in group}) != instances:
                raise ValueError('Class/instance population differs')
            for iid in {g['instance_id'] for g in group}:
                selected = [g for g in group if g['instance_id'] == iid]
                if {g['start_index'] for g in selected} != set(range(starts)):
                    raise ValueError('Start population differs')
                conditions = CONDITIONS if split == 'test' else ('iid_normal',)
                if Counter(g['condition'] for g in selected) != {c: starts for c in conditions}:
                    raise ValueError('Condition population differs')
    for field in ('instance_id', 'source_uid', 'source_sha256', 'geometry_sha256'):
        owners = {}
        for group in bank.groups:
            value = group.get(field)
            if not value:
                raise ValueError(f'Missing source identity: {field}')
            if owners.setdefault(value, group['split']) != group['split']:
                raise ValueError(f'Cross-split leakage: {field}')
    test = bank.for_split('test')
    _check_pairs(test)
    triples = defaultdict(list)
    for g in test.groups:
        triples[g['instance_id'], g['start_index'], g['seed']].append(g)
    for triple in triples.values():
        for field in ('source_uid', 'geometry_sha256', 'source_sha256'):
            if len({g[field] for g in triple}) != 1:
                raise ValueError(f'Paired source identity differs: {field}')


def _freeze_selection(output, frozen):
    path = output / 'selection_frozen.json'
    if path.exists():
        if _read(path) != frozen:
            raise ValueError('Frozen selection changed')
    else:
        if (output / 'episodes.jsonl').exists():
            raise ValueError('Episodes exist before selection freeze')
        write_json(path, frozen)


def _resume_journal(episode_path, progress_path, recipe_sha, expected):
    """Recover only the checksum-validated committed prefix; retain crash tails."""
    if not progress_path.exists():
        # A legacy first-method interruption has no committed episodes.
        write_json(progress_path, dict(recipe_sha256=recipe_sha, episodes_completed=0,
                                     episodes_sha256=hashlib.sha256(b'').hexdigest()))
    progress = _read(progress_path)
    count = progress.get('episodes_completed')
    if progress.get('recipe_sha256') != recipe_sha or type(count) is not int or not 0 <= count <= len(expected):
        raise ValueError('Partial episode progress recipe/count mismatch')
    raw = episode_path.read_bytes() if episode_path.exists() else b''
    lines = raw.splitlines(keepends=True)
    prefix = b''.join(lines[:count])
    if len(lines) < count or hashlib.sha256(prefix).hexdigest() != progress.get('episodes_sha256'):
        raise ValueError('Partial episode committed prefix checksum mismatch')
    records = [json.loads(line) for line in lines[:count]]
    actual = [(r['split'],r['method'],r['policy_seed'],r['group_id']) for r in records]
    if actual != expected[:count]:
        raise ValueError('Partial episode population/order mismatch')
    tail = raw[len(prefix):]
    if tail:
        quarantine = episode_path.parent / 'interrupted_journal_tails'
        quarantine.mkdir(exist_ok=True)
        evidence = quarantine / (hashlib.sha256(tail).hexdigest() + '.jsonl')
        if evidence.exists() and evidence.read_bytes() != tail:
            raise ValueError('Interrupted journal evidence mismatch')
        evidence.write_bytes(tail)
        # Only after checksum and identity validation, remove the uncommitted tail.
        with episode_path.open('r+b') as stream:
            stream.truncate(len(prefix))
    return records


def _aggregate(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row['method'], row['split'], row['condition']].append(row)
    result = []
    for (method, split, condition), group in sorted(buckets.items()):
        row = dict(method=method, split=split, condition=condition, seeds=len(group),
                   episodes_per_seed=group[0]['episodes'], dispersion='sample SD; not confidence interval')
        for key, value in group[0].items():
            if key in ('policy_seed', 'episodes') or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) or value is None:
                values = [g[key] for g in group if g[key] is not None]
                row[key + '_mean'] = float(np.mean(values)) if values else None
                row[key + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else (0. if values else None)
        result.append(row)
    return result


def _metrics(records, threshold, paired_splits=('test',)):
    rows = summarize_episodes(records, threshold)
    grouped = defaultdict(list)
    for r in records:
        grouped[r['method'], r['policy_seed'], r['split'], r['condition']].append(r)
    instances, classes, buckets = [], [], []
    for row in rows:
        group = grouped[row['method'], row['policy_seed'], row['split'], row['condition']]
        row['utility'] = row['accuracy'] - .02 * row['mean_cost_normalized']
        wrong = [r for r in group if r['prediction'] != r['class_index']]
        errors = Counter(('wrong_initial_confidence' if r['num_views'] == 1 else 'wrong_later_confidence')
                         if r['termination_reason'] == 'confidence_threshold' else
                         'wrong_active_stop' if r['termination_reason'] == 'policy_stop' else
                         'wrong_budget' if r['termination_reason'] == 'budget_exhausted' else 'wrong_other'
                         for r in wrong)
        for key in ('wrong_initial_confidence', 'wrong_later_confidence', 'wrong_active_stop', 'wrong_budget', 'wrong_other'):
            row[key + '_count'] = errors[key]
            row[key + '_rate'] = errors[key] / len(group)
        row['false_confident_rate'] = sum(not r['unresolved'] for r in wrong) / len(group)
        moves = [r['trace'][i]['uncertainty'] - r['trace'][i+1]['uncertainty']
                 for r in group for i in range(len(r['trace'])-1)]
        row['observed_move_count'] = len(moves)
        row['mean_information_gain_per_move'] = float(np.mean(moves)) if moves else None
        key = {k: row[k] for k in ('method', 'policy_seed', 'split', 'condition')}
        buckets.append(key | dict(episodes=len(group), termination_counts=row['termination_counts'], error_counts=dict(errors)))
        for field, destination in (('instance_id', instances), ('class_name', classes)):
            for value in sorted({r[field] for r in group}):
                subset = [r for r in group if r[field] == value]
                destination.append(key | {field: value, 'episodes': len(subset),
                    'accuracy': float(np.mean([r['prediction'] == r['class_index'] for r in subset])),
                    'mean_views': float(np.mean([r['num_views'] for r in subset])),
                    'mean_cost_normalized': float(np.mean([r['total_cost_normalized'] for r in subset]))})
    return dict(per_seed_metrics=rows, condition_aggregated=_aggregate(rows),
                paired_shift_drops=paired_shift_drops(records, paired_splits), per_instance=instances,
                per_class=classes, termination_error_buckets=buckets)


def _save_rows(output, name, rows):
    write_json(output / (name + '.json'), rows)
    flat = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in rows]
    if flat:
        with (output / (name + '.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)


def _sources(v2, bc, ppo):
    receipt = _verify_receipt(v2 / 'experiment')
    source_recipe = _read(v2 / 'experiment/pipeline_recipe.json')
    if receipt['recipe_sha256'] != json_sha(source_recipe):
        raise ValueError('Source experiment recipe mismatch')
    bc_receipt, ppo_receipt = _verify_receipt(bc), _verify_receipt(ppo)
    bc_recipe, ppo_recipe = _read(bc / 'run_recipe.json'), _read(ppo / 'pipeline_recipe.json')
    if bc_receipt['recipe_sha256'] != json_sha(bc_recipe) or ppo_receipt['recipe_sha256'] != json_sha(ppo_recipe):
        raise ValueError('Source model recipe mismatch')
    if Path(bc_recipe['source_root']).resolve() != v2:
        raise ValueError('BC source root mismatch')
    _verify_hashes(v2, bc_recipe['source_sha256'])
    bank = load_feature_bank(v2 / 'oof_bank')
    _verify_hashes(v2 / 'oof_bank', bank.manifest['recipe'].get('artifacts_sha256', {}))
    _check_population(bank)
    record = _read(v2 / 'experiment/protocol.json')
    protocol = EpisodeProtocol(record['stop_threshold'], record['cost_weight'], record['max_views'])
    if asdict(protocol) != dict(stop_threshold=.7000000000000001, cost_weight=.05, max_views=4):
        raise ValueError('Frozen observation protocol changed')
    if any(recipe['bank_fingerprint'] != bank.fingerprint for recipe in (bc_recipe, ppo_recipe, source_recipe, record)):
        raise ValueError('Source bank fingerprint mismatch')
    if any(recipe['protocol'] != asdict(protocol) for recipe in (bc_recipe, ppo_recipe)):
        raise ValueError('Source protocol mismatch')
    bc_summary = _read(bc / 'summary.json')
    if bc_summary['config'] != dict(objective='entropy', cost_weight=0., sampling='archive', min_stop_views=1) or bc_summary['seeds'] != list(SEEDS):
        raise ValueError('Retained BC teacher/seed configuration changed')
    selection = _read(ppo / 'selection.json')
    best_updates = selection.get('best_updates')
    if selection['selection_split'] != 'val' or selection['cost_weight'] != .02:
        raise ValueError('PPO frozen selection changed')
    if (not isinstance(best_updates, list) or len(best_updates) != len(SEEDS)
            or any(type(u) is not int or u < 0 for u in best_updates)):
        raise ValueError('PPO selection must record one selected update per seed')
    if set(selection['checkpoints']) != set(map(str, SEEDS)):
        raise ValueError('PPO selected seeds differ')
    ppo_budget = ppo_recipe['training']['updates']
    if any(u > ppo_budget for u in best_updates):
        raise ValueError('PPO selected update exceeds the registered training budget')
    models = {}
    for seed in SEEDS:
        models['bc_full', seed] = bc / f'seeds/seed_{seed}/model/best.pt'
        chosen = selection['checkpoints'][str(seed)]
        path = Path(chosen['path']).resolve()
        if not path.is_relative_to(ppo) or file_sha(path) != chosen['sha256']:
            raise ValueError('PPO selected model checksum/path mismatch')
        models['ppo', seed] = path
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload['seed'] != seed or payload['update'] != best_updates[SEEDS.index(seed)]:
            raise ValueError('PPO selected update mismatch')
    hashes = {}
    for root, rec in ((v2 / 'experiment', receipt), (bc, bc_receipt), (ppo, ppo_receipt)):
        hashes[str(root / 'complete.json')] = file_sha(root / 'complete.json')
        hashes.update({str(root / name): digest for name, digest in rec['artifacts_sha256'].items()})
    hashes[str(v2 / 'oof_bank' / MANIFEST_NAME)] = file_sha(v2 / 'oof_bank' / MANIFEST_NAME)
    hashes.update({str(v2 / 'oof_bank' / r['path']): r['sha256'] for r in bank.manifest['files'].values()})
    ppo_selection = dict(best_updates=list(best_updates), training_updates=ppo_budget,
                         training=ppo_recipe['training'])
    return bank, protocol, models, hashes, ppo_selection


def run_robustness(v2_root, bc_root, ppo_root, output_dir):
    """Validate preserved sources, fit nine ablations, freeze, then replay 10,080 episodes."""
    started = time.monotonic()
    v2, bc, ppo, output = map(lambda p: Path(p).resolve(), (v2_root, bc_root, ppo_root, output_dir))
    for source in (v2, bc, ppo):
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Output must be independent of source directories')
    bank, protocol, models, hashes, ppo_selection = _sources(v2, bc, ppo)
    training = DEFAULT_CONFIG | dict(epochs=1)
    runtime = dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
                   platform=platform.platform(), device='cpu')
    recipe = dict(schema_version=2, methods=[list(p) for p in METHOD_SEEDS], protocol=asdict(protocol),
        utility_cost_weight=.02, training=training, source_hashes=hashes, bank_fingerprint=bank.fingerprint,
        runtime=runtime, code_sha256={name: file_sha(ROOT / name) for name in CODE_DEPENDENCIES},
        ppo_selection=ppo_selection, expected_episodes=dict(EXPECTED_EPISODES),
        benchmark='repeated benchmark; train-disjoint instances')
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / 'run_recipe.json'
    if recipe_path.exists():
        if _read(recipe_path) != recipe:
            raise ValueError('Robustness recipe changed; choose a new output')
    elif any(output.iterdir()):
        raise ValueError('Output contains files without recipe')
    else:
        write_json(recipe_path, recipe)
    if (output / 'complete.json').exists():
        receipt = _verify_receipt(output)
        if receipt['recipe_sha256'] != json_sha(recipe):
            raise ValueError('Completion recipe mismatch')
        return _read(output / 'summary.json')
    write_json(output / 'protocol.json', recipe['protocol'] | dict(utility_cost_weight=.02))
    def status(stage, **fields):
        write_json(output / 'status.json', dict(stage=stage, **fields))
        print(stage, json.dumps(fields), flush=True)
    try:
        data = {}
        for split, count in (('train', 6668), ('val', 787)):
            with np.load(bc / f'{split}_demonstrations.npz', allow_pickle=False) as archive:
                data[split] = {name: archive[name] for name in archive.files}
            if len(data[split]['actions']) != count:
                raise ValueError('Demonstration population changed')
            indices = data[split]['group_indices']
            if np.any(indices < 0) or np.any(indices >= len(bank.for_split(split).groups)):
                raise ValueError('Demonstration group indices exceed training/validation bank')
        runs = []
        expected_mean = torch.tensor(np.asarray(data['train']['embedding'], np.float64).mean(0).astype(np.float32))
        expected_std = torch.tensor(np.maximum(np.asarray(data['train']['embedding'], np.float64).std(0), training['embedding_std_floor']).astype(np.float32))
        for variant in ('vanilla', 'uncertainty', 'history', 'full'):
            for seed in SEEDS:
                if variant != 'full':
                    status('TRAINING_ABLATION', variant=variant, seed=seed)
                    destination = output / f'models/{variant}/seed_{seed}'
                    run = train_bc(data['train'], data['val'], destination, variant=variant, seed=seed,
                        config=training, identity=dict(benchmark_recipe_sha256=json_sha(recipe), selection_split='val'))
                    models['bc_' + variant, seed] = destination / 'best.pt'
                else:
                    run = _read(bc / f'seeds/seed_{seed}/model/summary.json') | dict(reused=True)
                path = models['bc_' + variant, seed]
                payload = torch.load(path, map_location='cpu', weights_only=True)
                if payload['seed'] != seed or payload['variant'] != variant or payload['epoch'] != 1:
                    raise ValueError('BC model/seed/budget mismatch')
                if not torch.equal(payload['embedding_mean'], expected_mean) or not torch.equal(payload['embedding_std'], expected_std):
                    raise ValueError('BC ablations require identical normalization')
                if run['best_checkpoint_sha256'] != file_sha(path):
                    raise ValueError('BC model checksum mismatch')
                runs.append(run | dict(method='bc_' + variant, optimizer_updates=27, checkpoint=str(path)))
        write_json(output / 'training_summary.json', runs)
        frozen = dict(selection_split='val', no_test_selection=True, recipe_sha256=json_sha(recipe),
            protocol=asdict(protocol), models={f'{m}:{s}': dict(path=str(p), sha256=file_sha(p)) for (m,s),p in models.items()},
            methods=[list(p) for p in METHOD_SEEDS], input_sha256=hashes, code_sha256=recipe['code_sha256'],
            ppo_best_updates=ppo_selection['best_updates'], ppo_training_updates=ppo_selection['training_updates'],
            oracle_privileged_future_views=True)
        _freeze_selection(output, frozen)
        policies = {key: LearnedPPOPolicy(path) if key[0] == 'ppo' else LearnedBCPolicy(path) for key,path in models.items()}
        policies.update({('front_only',0): AlwaysStopPolicy(), ('coverage',0): CoveragePolicy(),
                         ('fixed_sequence',0): FixedSequencePolicy()})
        episode_path, progress_path = output / 'episodes.jsonl', output / 'progress.json'
        expected = [(split,m,s,g['group_id']) for split in ('val','test') for m,s in METHOD_SEEDS for g in bank.for_split(split).groups]
        records = _resume_journal(episode_path,progress_path,json_sha(recipe),expected)
        with episode_path.open('a', encoding='utf-8') as stream:
            offset = 0
            resume_count = len(records)
            for split in ('val','test'):
                selected_bank = bank.for_split(split)
                for method, seed in METHOD_SEEDS:
                    status('EVALUATING', split=split, method=method, seed=seed, episodes_completed=len(records))
                    for index, group in enumerate(selected_bank.groups):
                        offset += 1
                        if offset <= resume_count:
                            continue
                        env = OfflineEpisode(selected_bank,index,protocol)
                        policy = (RandomPolicy(random_scene_seed(seed,group)) if method == 'random' else
                                  OraclePolicy(env) if method == 'oracle' else policies[method,seed])
                        record = run_episode(env,policy,oracle_diagnostics=True)
                        record.update(method=method,policy_seed=seed, group_metadata=group)
                        records.append(record)
                        stream.write(json.dumps(record,allow_nan=False)+'\n')
                    stream.flush()
                    write_json(progress_path, dict(recipe_sha256=json_sha(recipe), episodes_completed=len(records), episodes_sha256=file_sha(episode_path)))
        if len(records) != sum(EXPECTED_EPISODES.values()):
            raise ValueError('Full benchmark episode population incomplete')
        reports = _metrics(records,protocol.stop_threshold)
        for name, rows in reports.items():
            _save_rows(output,name,rows)
        summary = dict(state='COMPLETE', schema_version=2, recipe_sha256=json_sha(recipe),
            benchmark='repeated benchmark', unseen_definition='train-disjoint object instances',
            episodes=len(records), validation_episodes=EXPECTED_EPISODES['val'],
            test_episodes=EXPECTED_EPISODES['test'], training_runs=runs,
            protocol=asdict(protocol), utility_cost_weight=.02, methods=[list(p) for p in METHOD_SEEDS],
            oracle_privileged_future_views=True, elapsed_seconds=time.monotonic()-started,
            selection=frozen, source_hashes=hashes, **reports,
            limitations=['Test bank was previously evaluated; this is a repeated benchmark.',
                         'Validation was reused for development and checkpoint selection.',
                         'Seed dispersion is sample SD, not a confidence interval.',
                         'Front, coverage, fixed sequence and oracle have one deterministic seed; random and learned methods have three.'])
        write_json(output / 'summary.json',summary)
        status('COMPLETE',episodes=len(records))
        # Receipt controls this evaluator's outputs only. Later report artifacts may coexist.
        artifact_hashes = {p.relative_to(output).as_posix(): file_sha(p) for p in output.rglob('*')
                           if p.is_file() and p.name != 'complete.json' and not p.name.endswith('.tmp')}
        write_json(output / 'complete.json',dict(recipe_sha256=json_sha(recipe),
            receipt_scope='evaluation and ablation artifacts at completion; later reports excluded', artifacts_sha256=artifact_hashes))
        return summary
    except Exception as exc:
        status('FAILED',error=f'{type(exc).__name__}: {exc}')
        raise
