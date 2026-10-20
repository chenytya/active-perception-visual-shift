"""Train/validation-only STOP attribution; no fitting or test-set evaluation.

Counterfactuals inspect privileged candidate predictions only after a completed
rollout. They measure one-step opportunity, not an implementable policy or a
causal guarantee that another deployed action selector would find that view.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from policy.actions import ACTIONS, Action
from policy.offline import (CoveragePolicy, EpisodeProtocol, OfflineEpisode,
                            OraclePolicy, RandomPolicy, run_episode)

SEEDS = (11, 23, 37)
BUCKETS = ('initial_automatic_confidence', 'later_automatic_confidence',
           'policy_stop', 'budget_exhausted')
GROUP_FIELDS = ('version', 'method', 'policy_seed', 'split', 'condition')


class AlwaysStopPolicy:
    """Select STOP when the shared rollout gates reach a policy decision."""

    def select(self, state):
        if not state.legal_action_mask[ACTIONS.index(Action.STOP)]:
            raise ValueError('STOP must be legal')
        return Action.STOP


def termination_bucket(record, protocol):
    """Attribute termination from its recorded reason, preserving budget priority."""
    count = record['num_views']
    reason = record['termination_reason']
    if not 1 <= count <= protocol.max_views or len(record['trace']) != count:
        raise ValueError('Invalid observation count')
    if count == protocol.max_views:
        if reason != 'budget_exhausted':
            raise ValueError('Budget must take precedence over confidence at the final view')
        return 'budget_exhausted'
    if reason == 'confidence_threshold':
        if record['final_uncertainty'] > protocol.stop_threshold:
            raise ValueError('Automatic stop did not meet the confidence threshold')
        return 'initial_automatic_confidence' if count == 1 else 'later_automatic_confidence'
    if reason == 'policy_stop':
        if record['trace'][-1]['action'] != 'STOP' or record['final_uncertainty'] <= protocol.stop_threshold:
            raise ValueError('Policy STOP conflicts with the action or automatic gate')
        return 'policy_stop'
    raise ValueError(f'Unexpected termination reason: {reason}')


def counterfactual_next_views(bank, index, record, protocol):
    """Peek each remaining legal view under the same all-observation fusion.

    Automatic confidence termination is bypassed for this diagnostic only; the
    observation budget and visited-view legality remain in force. Each candidate
    starts from the same completed state and does not mutate the actual trace.
    """
    group = bank.groups[index]
    if group['split'] != 'val' or record['split'] != 'val':
        raise ValueError('Counterfactual checks require validation scenes only')
    if record['group_id'] != group['group_id'] or record['class_index'] != group['class_index']:
        raise ValueError('Counterfactual scene identity or truth mismatch')
    env = OfflineEpisode(bank, index, protocol)
    env.reset()
    for previous, following in zip(record['trace'], record['trace'][1:]):
        action = Action(previous['action'])
        env.step(action)
        if env.current_view_id != following['view_id']:
            raise ValueError('Recorded action does not reconstruct its following observation')
    current = env.output
    if (len(env.visited) != record['num_views'] or env.current_view_id != record['trace'][-1]['view_id']
            or not np.array_equal(current.class_probabilities, np.asarray(record['trace'][-1]['probabilities']))):
        raise ValueError('Reconstructed state differs from archived terminal state')
    current_prediction = int(current.class_probabilities.argmax())
    current_confidence = float(current.class_probabilities.max())
    truth = group['class_index']
    candidates = []
    for action, legal in zip(ACTIONS, env.legal_action_mask):
        if not legal or action == Action.STOP:
            continue
        output = env.peek(action)
        prediction = int(output.class_probabilities.argmax())
        confidence = float(output.class_probabilities.max())
        correct = prediction == truth
        candidates.append(dict(action=action.value, probabilities=output.class_probabilities.tolist(),
                               prediction=prediction, correct=correct, confidence=confidence,
                               uncertainty=float(output.uncertainty),
                               resolved=bool(output.uncertainty <= protocol.stop_threshold),
                               confidence_delta=confidence - current_confidence,
                               entropy_delta=float(output.uncertainty - current.uncertainty),
                               wrong_more_confident=bool(current_prediction != truth and not correct
                                                         and confidence > current_confidence),
                               wrong_lower_entropy=bool(current_prediction != truth and not correct
                                                        and output.uncertainty < current.uncertainty)))
    correct_actions = [c['action'] for c in candidates if c['correct']]
    return dict(candidate_count=len(candidates), any_correct=bool(correct_actions),
                any_correct_and_resolved=any(c['correct'] and c['resolved'] for c in candidates),
                correct_actions=correct_actions,
                wrong_more_confident_count=sum(c['wrong_more_confident'] for c in candidates),
                wrong_lower_entropy_count=sum(c['wrong_lower_entropy'] for c in candidates),
                observed_views=[t['view_id'] for t in record['trace']], candidates=candidates)


def _stats(records, total_episodes, total_errors):
    correct = sum(r['prediction'] == r['class_index'] for r in records)
    count = len(records)
    return dict(count=count, correct=correct, errors=count - correct,
                accuracy=correct / count if count else None,
                mean_views=float(np.mean([r['num_views'] for r in records])) if count else None,
                mean_cost_m=float(np.mean([r['total_cost_m'] for r in records])) if count else None,
                mean_cost_normalized=float(np.mean([r['total_cost_normalized'] for r in records])) if count else None,
                episode_share=count / total_episodes if total_episodes else None,
                episode_share_denominator=total_episodes,
                share_of_errors=(count - correct) / total_errors if total_errors else None,
                error_share_denominator=total_errors)


def summarize_stops(records):
    """Per-policy/seed rates; error shares always use all that policy's errors."""
    grouped, seen = defaultdict(list), set()
    for record in records:
        if record['split'] not in ('train', 'val'):
            raise ValueError('STOP diagnostic allows only train and val')
        key = tuple(record[k] for k in GROUP_FIELDS)
        identity = (*key, record['group_id'])
        if identity in seen:
            raise ValueError('duplicate diagnostic episode')
        seen.add(identity)
        if record['termination_bucket'] not in BUCKETS:
            raise ValueError('Unknown termination bucket')
        grouped[key].append(record)
    result = dict(overall=[], buckets=[], per_instance=[], per_class=[], instance_buckets=[], class_buckets=[])
    for key, group in sorted(grouped.items()):
        common = dict(zip(GROUP_FIELDS, key))
        errors = sum(r['prediction'] != r['class_index'] for r in group)
        result['overall'].append(dict(**common, **_stats(group, len(group), errors),
                                      unique_instances=len({r['instance_id'] for r in group})))
        for bucket in BUCKETS:
            selected = [r for r in group if r['termination_bucket'] == bucket]
            result['buckets'].append(dict(**common, termination_bucket=bucket,
                                          **_stats(selected, len(group), errors)))
        for fields, table, bucket_table in ((('instance_id', 'class_name'), 'per_instance', 'instance_buckets'),
                                             (('class_index', 'class_name'), 'per_class', 'class_buckets')):
            parts = defaultdict(list)
            for record in group:
                parts[tuple(record[field] for field in fields)].append(record)
            for identity, selected in sorted(parts.items()):
                info = dict(**common, **dict(zip(fields, identity)))
                result[table].append(dict(**info, **_stats(selected, len(group), errors)))
                for bucket in BUCKETS:
                    subset = [r for r in selected if r['termination_bucket'] == bucket]
                    result[bucket_table].append(dict(**info, termination_bucket=bucket,
                                                     **_stats(subset, len(group), errors)))
    return result


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _table(root, name, rows):
    _write(root / (name + '.json'), rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / (name + '.csv')).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def _counterfactual_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in (*GROUP_FIELDS, 'termination_bucket'))].append(row)
    result = []
    for identity, selected in sorted(groups.items()):
        fixes = sum(r['any_correct'] for r in selected)
        confidence_fixes = sum(r['any_correct_and_resolved'] for r in selected)
        result.append(dict(zip((*GROUP_FIELDS, 'termination_bucket'), identity),
                           eligible_wrong_stops=len(selected), fixable_count=fixes,
                           fixable_fraction=fixes / len(selected),
                           correct_and_resolved_count=confidence_fixes,
                           correct_and_resolved_fraction=confidence_fixes / len(selected),
                           any_wrong_more_confident_count=sum(r['wrong_more_confident_count'] > 0 for r in selected),
                           candidate_count=sum(r['candidate_count'] for r in selected),
                           unique_groups=len({r['group_id'] for r in selected}),
                           unique_instances=len({r['instance_id'] for r in selected}),
                           denominator='Wrong validation stops in this method/seed/bucket only'))
    return result


def _seed_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['version'], row['method'], row['split'], row['condition']].append(row)
    result = []
    for key, values in sorted(grouped.items()):
        result_row = dict(zip(('version', 'method', 'split', 'condition'), key))
        result_row.update(policy_seeds=[r['policy_seed'] for r in values], n_seeds=len(values),
                          episodes_per_seed=[r['count'] for r in values],
                          note='Same scenes repeated across seeds; these are not independent scene samples.')
        for metric in ('accuracy', 'mean_views', 'mean_cost_m', 'mean_cost_normalized'):
            x = [r[metric] for r in values]
            result_row[metric + '_mean'] = float(np.mean(x))
            result_row[metric + '_sample_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else None
        result.append(result_row)
    return result


def run_stop_diagnostics(v1_dir, v2_root, output_dir):
    """Run frozen policies on train/val; checked completed outputs are reused."""
    import torch
    from policy.feature_bank import load_feature_bank
    from policy.train_bc import LearnedBCPolicy

    v1, v2, output = (Path(p).resolve() for p in (v1_dir, v2_root, output_dir))
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output) for source in (v1, v2)):
        raise ValueError('Diagnostic output must be separate from existing experiment artifacts')
    experiments = dict(v1=v1, v2=v2 / 'experiment')
    bank_dirs = dict(v1=v1 / 'feature_bank', v2=v2 / 'oof_bank')
    protocols = {version: _read(path / 'protocol.json') for version, path in experiments.items()}
    stripped = lambda p: {k: v for k, v in p.items() if k != 'bank_fingerprint'}
    if stripped(protocols['v1']) != stripped(protocols['v2']):
        raise ValueError('Diagnostic requires the same v1/v2 episode protocol')
    cfg = protocols['v1']
    protocol = EpisodeProtocol(cfg['stop_threshold'], cfg['cost_weight'], cfg['max_views'])
    if protocol.max_views != 4:
        raise ValueError('STOP diagnostic requires the shared four-observation budget')
    manifests = {version: _read(path / 'feature_bank_manifest.json') for version, path in bank_dirs.items()}
    source_files = {}
    for version, path in experiments.items():
        paths = [path / 'protocol.json', path / 'selection_frozen.json', bank_dirs[version] / 'feature_bank_manifest.json']
        paths += [bank_dirs[version] / entry['path'] for entry in manifests[version]['files'].values()]
        paths += [path / 'models' / 'full' / f'seed_{seed}' / 'best.pt' for seed in SEEDS]
        source_files[version] = {str(p): _sha(p) for p in paths}
    code_root = Path(__file__).resolve().parents[1]
    dependencies = ('evaluation/stop_diagnostics.py', 'policy/feature_bank.py', 'policy/offline.py',
                    'policy/actions.py', 'policy/inference.py', 'policy/train_bc.py',
                    'policy/behavioral_cloning.py', 'simulation/camera_views.py', 'vision/uncertainty.py',
                    'vision/inference.py')
    recipe = dict(schema_version=1, purpose='train_val_stop_diagnosis_no_fitting',
                  inputs={v: str(p) for v, p in experiments.items()}, source_sha256=source_files,
                  code_sha256={name: _sha(code_root / name) for name in dependencies},
                  numpy_version=np.__version__, torch_version=str(torch.__version__),
                  splits=['train', 'val'], full_and_random_seeds=list(SEEDS),
                  deterministic_methods=['always_stop', 'oracle', 'coverage'], deterministic_seed=0,
                  cpu_threads=4, protocol=stripped(cfg),
                  random_seed_derivation='SHA256(policy_seed:instance_id:start_index:scene_seed), first four bytes little-endian',
                  counterfactual_scope='Wrong initial automatic validation stops for all policies; wrong policy STOP for full BC only.',
                  train_recognizers=dict(v1='Original full-training recognizer: in-sample probabilities',
                                         v2='Instance-disjoint OOF probabilities'),
                  validation_recognizer='Original full-training recognizer, identical v1/v2')
    recipe_hash = _json_sha(recipe)
    completion = output / 'complete.json'
    if completion.is_file():
        receipt = _read(completion)
        if receipt['recipe_sha256'] != recipe_hash:
            raise ValueError('Completed diagnostic recipe changed; choose a new output directory')
        for relative, checksum in receipt['artifacts_sha256'].items():
            path = (output / relative).resolve()
            if not path.is_relative_to(output) or not path.is_file() or _sha(path) != checksum:
                raise ValueError(f'Completed diagnostic artifact mismatch: {relative}')
        print(f'REUSED checked STOP diagnostic: {output}', flush=True)
        return _read(output / 'summary.json')
    output.mkdir(parents=True, exist_ok=True)
    recipe_path = output / 'recipe.json'
    if recipe_path.exists():
        if _read(recipe_path) != recipe:
            raise ValueError('Partial diagnostic recipe changed; choose a new output directory')
    elif any(output.iterdir()):
        raise ValueError('Diagnostic output contains files without a matching recipe')
    else:
        _write(recipe_path, recipe)
    # Loading validates the complete bank checksum/schema, but only train/val
    # subsets are retained and evaluated. No archived test episodes are read.
    banks = {}
    learners = {}
    for version, path in bank_dirs.items():
        bank = load_feature_bank(path)
        if bank.fingerprint != protocols[version]['bank_fingerprint']:
            raise ValueError('Protocol and feature-bank identity differ')
        banks[version] = {split: bank.for_split(split) for split in ('train', 'val')}
        frozen = _read(experiments[version] / 'selection_frozen.json')
        if frozen['selection_split'] != 'val' or frozen['protocol'] != protocols[version]:
            raise ValueError('Frozen policy selection does not match the validation protocol')
        learners[version] = {}
        for seed in SEEDS:
            relative = f'models/full/seed_{seed}/best.pt'
            checkpoint = experiments[version] / relative
            if _sha(checkpoint) != frozen['checkpoints'][relative]:
                raise ValueError('Selected BC checkpoint changed')
            learned = LearnedBCPolicy(checkpoint)
            if learned.identity['bank_fingerprint'] != bank.fingerprint:
                raise ValueError('BC checkpoint and feature bank identities differ')
            learners[version][seed] = learned
    del bank
    val_a, val_b = (banks[v]['val'] for v in ('v1', 'v2'))
    if val_a.groups != val_b.groups or any(not np.array_equal(getattr(val_a, name), getattr(val_b, name))
                                           for name in ('probabilities', 'embeddings', 'positions', 'radii')):
        raise ValueError('Validation recognition data must remain identical')
    for split in ('train', 'val'):
        keys = lambda bank: [(g['group_id'], g['instance_id'], g['class_index'], g['start_index'], g['seed']) for g in bank.groups]
        if keys(banks['v1'][split]) != keys(banks['v2'][split]):
            raise ValueError('v1/v2 train/val scene population differs')
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    records, counterfactuals, candidate_rows = [], [], []
    try:
        with (output / 'episodes.jsonl').open('w', encoding='utf-8') as stream:
            for version in ('v1', 'v2'):
                for split in ('train', 'val'):
                    bank = banks[version][split]
                    methods = [('full', seed) for seed in SEEDS] + [('always_stop', 0), ('oracle', 0), ('coverage', 0)]
                    methods += [('random', seed) for seed in SEEDS]
                    for method, seed in methods:
                        for index, group in enumerate(bank.groups):
                            env = OfflineEpisode(bank, index, protocol)
                            if method == 'full':
                                policy = learners[version][seed]
                            elif method == 'always_stop':
                                policy = AlwaysStopPolicy()
                            elif method == 'oracle':
                                policy = OraclePolicy(env)
                            elif method == 'coverage':
                                policy = CoveragePolicy()
                            else:
                                scene = f"{seed}:{group['instance_id']}:{group['start_index']}:{group['seed']}"
                                random_seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], 'little')
                                policy = RandomPolicy(random_seed)
                            record = run_episode(env, policy)
                            record.update(version=version, method=method, policy_seed=seed,
                                          termination_bucket=termination_bucket(record, protocol))
                            records.append(record)
                            stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
                            wrong = record['prediction'] != record['class_index']
                            initial = record['termination_bucket'] == 'initial_automatic_confidence'
                            bc_stop = method == 'full' and record['termination_bucket'] == 'policy_stop'
                            if split == 'val' and wrong and (initial or bc_stop):
                                detail = counterfactual_next_views(bank, index, record, protocol)
                                metadata = {k: record[k] for k in (*GROUP_FIELDS, 'group_id', 'instance_id', 'class_name',
                                                                 'class_index', 'start_index', 'seed', 'termination_bucket',
                                                                 'prediction', 'confidence', 'final_uncertainty', 'num_views')}
                                metadata['counterfactual_id'] = f'{version}:{method}:{seed}:{group["group_id"]}'
                                counterfactuals.append(dict(**metadata, **detail))
                                candidate_rows.extend(dict(metadata, **{'candidate_' + key: value for key, value in candidate.items()})
                                                      for candidate in detail['candidates'])
                        print(f'STOP DIAGNOSTIC {version} {split} {method} seed={seed}: {len(bank.groups)} scenes', flush=True)
    finally:
        torch.set_num_threads(previous_threads)
    tables = summarize_stops(records)
    seed_summary = _seed_summary(tables['overall'])
    counter_summary = _counterfactual_summary(counterfactuals)
    for name, rows in tables.items():
        _table(output, name, rows)
    _table(output, 'seed_summary', seed_summary)
    _table(output, 'counterfactual_summary', counter_summary)
    _table(output, 'counterfactual_candidates', candidate_rows)
    with (output / 'counterfactuals.jsonl').open('w', encoding='utf-8') as stream:
        for row in counterfactuals:
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    simple_records = [{k: v for k, v in row.items() if k != 'trace'} for row in records]
    _table(output, 'episode_metrics', simple_records)
    failures = [dict(version=r['version'], method=r['method'], policy_seed=r['policy_seed'], split=r['split'],
                     group_id=r['group_id'], instance_id=r['instance_id'], class_name=r['class_name'],
                     termination_bucket=r['termination_bucket'], observed_views=[t['view_id'] for t in r['trace']],
                     prediction=r['prediction'], truth=r['class_index'])
                for r in records if r['prediction'] != r['class_index']]
    _table(output, 'failures', failures)
    summary = dict(schema_version=1, recipe_sha256=recipe_hash, state='COMPLETE', test_evaluated=False,
                   model_training_performed=False, output_dir=str(output),
                   counts=dict(episodes=len(records), train_episodes=sum(r['split'] == 'train' for r in records),
                               val_episodes=sum(r['split'] == 'val' for r in records),
                               counterfactual_states=len(counterfactuals), counterfactual_candidates=len(candidate_rows)),
                   scene_counts={version: {split: len(bank.groups) for split, bank in subsets.items()}
                                 for version, subsets in banks.items()},
                   protocol=stripped(cfg), seed_summary=seed_summary, overall=tables['overall'],
                   buckets=tables['buckets'], counterfactual_summary=counter_summary,
                   definitions=dict(accuracy='correct / count within that row',
                                    share_of_errors='errors in row / all errors for the same version, method, policy seed, split, condition',
                                    episode_share='count in row / all episodes for the same version, method, policy seed, split, condition',
                                    initial_automatic_confidence='Confidence gate before any policy decision, at FRONT',
                                    later_automatic_confidence='Confidence gate after at least one movement and before budget exhaustion',
                                    budget_exhausted='Budget check has priority even when final observation meets confidence',
                                    confidence='Predictive entropy <= frozen threshold; terminal max probability is reported separately',
                                    counterfactual_correct='At least one still-legal one-step view makes the fused argmax match ground truth',
                                    counterfactual_resolved='That correct candidate also meets the existing entropy threshold',
                                    random='Same per-scene random stream across v1/v2, seeds 11/23/37',
                                    dispersion='Sample SD over three policy seeds; deterministic methods have null SD'),
                   limitations=['Training uses in-sample recognizer probabilities in v1 and OOF probabilities in v2; this is not a pure policy-only training comparison.',
                                'Validation is reused for earlier BC model selection; these diagnostics are not an untouched generalization test.',
                                'Seed repeats and counterfactual candidates are not independent objects.',
                                'Privileged counterfactuals bypass automatic confidence termination only for analysis; no deployment policy was changed.',
                                'A fixable error does not prove a nonprivileged policy could select the fixing view; unfixable means one-step only.',
                                'STOP-label frequency alone does not identify a causal explanation for policy accuracy changes.'])
    _write(output / 'summary.json', summary)
    hashes = {path.relative_to(output).as_posix(): _sha(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != 'complete.json'}
    _write(completion, dict(recipe_sha256=recipe_hash, artifacts_sha256=hashes))
    return summary
