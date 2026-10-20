"""Reproducible v1/v2 comparison from archived decisions and matched episodes.

All rates are fractions. Seed dispersion is sample SD (ddof=1), not a
confidence interval; repeated scenes and seeds are not independent test sets.
The test split is an already evaluated, repeated benchmark.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation.bc_report import summarize_episodes
from policy.actions import ACTION_NAMES

CLASS_NAMES = ('mug', 'bottle', 'can', 'bowl', 'camera', 'laptop')
VARIANTS = ('vanilla', 'uncertainty', 'history', 'full')
BASELINES = ('front_only', 'random', 'coverage', 'oracle')
CONDITIONS = ('iid_normal', 'low_light', 'partial_occlusion')
METRICS = ('accuracy', 'macro_f1', 'mean_views', 'mean_cost_m', 'mean_cost_normalized',
           'success_at_4', 'ece', 'expert_agreement', 'mean_oracle_regret',
           'false_confident_rate_all', 'false_confident_rate_resolved', 'unresolved_rate')
IDENTITY = ('instance_id', 'start_index', 'seed', 'class_index', 'class_name', 'split', 'condition')


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _write_table(root, name, rows):
    _write_json(root / (name + '.json'), rows)
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (root / (name + '.csv')).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list))
                              else value for key, value in row.items()} for row in rows)


def _key(record):
    return tuple(record[name] for name in ('method', 'policy_seed', 'split', 'condition', 'group_id'))


def _indexed(records):
    indexed = {}
    for record in records:
        key = _key(record)
        if key in indexed:
            raise ValueError(f'duplicate episode identity: {key}')
        indexed[key] = record
    return indexed


def _false_confident(record, threshold):
    return int(record['final_uncertainty'] <= threshold and record['prediction'] != record['class_index'])


def summarize_with_confidence(records, stop_threshold):
    """Extend existing metrics, retaining explicit error numerators/denominators."""
    rows = summarize_episodes(records, stop_threshold)
    buckets = defaultdict(list)
    for record in records:
        buckets[_key(record)[:4]].append(record)
    for row in rows:
        group = buckets[tuple(row[name] for name in ('method', 'policy_seed', 'split', 'condition'))]
        resolved = sum(r['final_uncertainty'] <= stop_threshold for r in group)
        errors = sum(_false_confident(r, stop_threshold) for r in group)
        row.update(false_confident_count=errors, resolved_count=resolved,
                   false_confident_rate_all=errors / len(group),
                   false_confident_rate_resolved=errors / resolved if resolved else None)
    return rows


def aggregate_seed_metrics(rows, metrics=METRICS):
    """Equal seed weighting, explicit n, and sample SD only with at least two seeds."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[name] for name in ('method', 'split', 'condition'))].append(row)
    summaries = []
    for (method, split, condition), values in sorted(buckets.items()):
        values.sort(key=lambda r: r['policy_seed'])
        seeds = [r['policy_seed'] for r in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError('duplicate seed summary')
        row = dict(method=method, split=split, condition=condition, seeds=len(values),
                   policy_seeds=seeds, episodes_per_seed=[r['episodes'] for r in values],
                   episodes_total=sum(r['episodes'] for r in values),
                   decisions_per_seed=[r.get('decision_count', 0) for r in values])
        for metric in metrics:
            observations = [r[metric] for r in values if r.get(metric) is not None]
            row[metric + '_n'] = len(observations)
            row[metric + '_mean'] = float(np.mean(observations)) if observations else None
            row[metric + '_std'] = float(np.std(observations, ddof=1)) if len(observations) > 1 else None
        summaries.append(row)
    return summaries


def matched_episode_deltas(v1_records, v2_records, stop_threshold):
    """Join on policy seed and exact scene; reject mismatched population or truth."""
    old, new = _indexed(v1_records), _indexed(v2_records)
    if set(old) != set(new):
        raise ValueError('paired episode identities differ between v1 and v2')
    rows = []
    for key in sorted(old):
        a, b = old[key], new[key]
        if any(a[field] != b[field] for field in IDENTITY):
            raise ValueError(f'paired scene identity or truth differs: {key}')
        row = {name: b[name] for name in ('method', 'policy_seed', 'split', 'condition', 'group_id', *IDENTITY)}
        row.update(accuracy_delta=int(b['prediction'] == b['class_index']) - int(a['prediction'] == a['class_index']),
                   views_delta=b['num_views'] - a['num_views'],
                   cost_m_delta=b['total_cost_m'] - a['total_cost_m'],
                   cost_normalized_delta=b['total_cost_normalized'] - a['total_cost_normalized'],
                   false_confident_delta=_false_confident(b, stop_threshold) - _false_confident(a, stop_threshold))
        for version, record in (('v1', a), ('v2', b)):
            row[version + '_views'] = record['num_views']
            row[version + '_correct'] = record['prediction'] == record['class_index']
            row[version + '_resolved'] = record['final_uncertainty'] <= stop_threshold
        rows.append(row)
    return rows


def decision_coverage(archive_path, groups, split, *, export_path=None):
    """Recover scene metadata with the split-local indexing used by the pipeline.

The JSONL identifies each original NPZ row and exports its full bank group;
embeddings remain in the immutable NPZ instead of being duplicated in JSON.
"""
    selected = [g for g in groups if g['split'] == split]
    with np.load(archive_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    indices, actions = data['group_indices'], data['actions']
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or
            np.any(indices < 0) or np.any(indices >= len(selected))):
        raise ValueError('demonstration group index cannot be recovered from the split bank')
    if (actions.shape != indices.shape or actions.dtype.kind not in 'iu' or
            np.any(actions < 0) or np.any(actions >= len(ACTION_NAMES))):
        raise ValueError('invalid demonstration action index')
    if any(len(array) != len(indices) for array in data.values()):
        raise ValueError('demonstration arrays have inconsistent row counts')
    if 'legal_action_mask' in data and not np.all(data['legal_action_mask'][np.arange(len(actions)), actions]):
        raise ValueError('demonstration contains an illegal action')
    represented = set(indices.tolist())
    conditions = sorted({g['condition'] for g in selected}) or ['iid_normal']
    rows = []
    for condition in conditions:
        for class_index, class_name in enumerate(CLASS_NAMES):
            total = {i for i, g in enumerate(selected) if g['condition'] == condition and g['class_index'] == class_index}
            active = total & represented
            mask = np.isin(indices, list(total))
            counts = np.bincount(actions[mask], minlength=len(ACTION_NAMES)).tolist()
            rows.append(dict(split=split, condition=condition, class_index=class_index, class_name=class_name,
                             states=int(mask.sum()), total_groups=len(total), represented_groups=len(active),
                             total_instances=len({selected[i]['instance_id'] for i in total}),
                             represented_instances=len({selected[i]['instance_id'] for i in active}),
                             action_counts=dict(zip(ACTION_NAMES, counts)), stop_count=counts[-1],
                             stop_fraction=counts[-1] / int(mask.sum()) if mask.any() else None))
    if export_path is not None:
        with Path(export_path).open('w', encoding='utf-8') as stream:
            for row_index, (group_index, action) in enumerate(zip(indices, actions)):
                row = dict(archive_row=row_index, group_index=int(group_index), split=split,
                           action=ACTION_NAMES[int(action)], group_metadata=selected[int(group_index)])
                for field in ('history_mask', 'current_view', 'legal_action_mask', 'uncertainty'):
                    if field in data:
                        row[field] = data[field][row_index].tolist()
                stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    return dict(split=split, states=len(indices), total_groups=len(selected),
                represented_groups=len(represented),
                total_instances=len({g['instance_id'] for g in selected}),
                represented_instances=len({selected[i]['instance_id'] for i in represented}),
                represented_classes=len({selected[i]['class_index'] for i in represented}),
                action_counts=dict(zip(ACTION_NAMES, np.bincount(actions, minlength=6).tolist())),
                per_class_condition=rows, metadata_recoverable=True,
                archive_sha256=_sha(archive_path), export_path=str(export_path) if export_path else None)


def audit_traces(records):
    counts = Counter({key: 0 for key in ('invalid_view_count', 'duplicate_views',
                      'stop_followed_by_observation', 'illegal_named_action', 'invalid_movement_transition',
                      'terminal_action_mismatch', 'stop_nonzero_cost', 'cost_total_mismatch')})
    for record in records:
        trace = record['trace']
        views = [t['view_id'] for t in trace]
        counts['invalid_view_count'] += int(not 1 <= len(trace) <= 4 or record['num_views'] != len(trace))
        counts['duplicate_views'] += int(len(set(views)) != len(views))
        counts['illegal_named_action'] += int(not views or views[0] != 'FRONT' or
                                              any(v not in ('FRONT', *ACTION_NAMES[:-1]) for v in views))
        counts['cost_total_mismatch'] += int(any(
            not np.isclose(record[total], sum(step.get(component, 0) for step in trace), rtol=0, atol=1e-10)
            for total, component in (('total_cost_m', 'movement_cost_m'),
                                     ('total_cost_normalized', 'movement_cost_normalized'))))
        for index, step in enumerate(trace):
            action = step.get('action')
            final = index == len(trace) - 1
            if action == 'STOP':
                counts['stop_followed_by_observation'] += int(not final)
                counts['stop_nonzero_cost'] += int(step.get('movement_cost_m', 0) != 0 or
                                                  step.get('movement_cost_normalized', 0) != 0)
            if action is not None and action not in ACTION_NAMES:
                counts['illegal_named_action'] += 1
            if not final and action != 'STOP':
                counts['invalid_movement_transition'] += int(action != trace[index + 1]['view_id'] or action in views[:index + 1])
            if final:
                counts['terminal_action_mismatch'] += int(
                    action not in (None, 'STOP') or ((action == 'STOP') != (record['termination_reason'] == 'policy_stop')))
    return dict(passed=not any(counts.values()), episodes=len(records), **counts)


def _check_episode_bank(records, bank):
    lookup = {g['group_id']: g for g in bank.groups}
    for record in records:
        group = lookup.get(record['group_id'])
        if group is None or any(record[field] != group[field] for field in IDENTITY):
            raise ValueError(f"bank scene identity or truth differs from episode: {record['group_id']}")
    required = {g['group_id'] for g in bank.groups if g['split'] in ('val', 'test')}
    if {r['group_id'] for r in records} != required:
        raise ValueError('bank held-out scene population differs from episodes')


def compare_baselines(v1_records, v2_records):
    """Compare entire canonical records, including trace probabilities and actions."""
    old, new = _indexed(v1_records), _indexed(v2_records)
    result = {}
    for method in BASELINES:
        keys = {key for key in old if key[0] == method} | {key for key in new if key[0] == method}
        mismatches = [key for key in sorted(keys) if key not in old or key not in new or old[key] != new[key]]
        result[method] = dict(episodes=len(keys), identical=bool(keys) and not mismatches,
                              mismatched_episodes=len(mismatches), mismatch_examples=[list(k) for k in mismatches[:5]],
                              comparison='Complete JSON record and trace exact equality')
    return result


def audit_banks(v1, v2):
    """Check raw array bytes, scene metadata, ordering and all split identities."""
    same_order = [g['group_id'] for g in v1.groups] == [g['group_id'] for g in v2.groups]
    def identical(a, b):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    base_fields_equal = same_order and all(
        all(key in b and b[key] == value for key, value in a.items()) and
        not (set(b) - set(a) - {'oof'}) and
        (a['split'] == 'train' or a == b)
        for a, b in zip(v1.groups, v2.groups))
    unchanged = {name + '_identical': identical(getattr(v1, name), getattr(v2, name))
                 for name in ('embeddings', 'positions', 'radii')}
    probability_checks = {}
    if same_order:
        for split, label in (('val', 'validation'), ('test', 'test')):
            mask = np.array([g['split'] == split for g in v1.groups])
            probability_checks[label + '_probabilities_identical'] = identical(v1.probabilities[mask], v2.probabilities[mask])
        train = np.array([g['split'] == 'train' for g in v1.groups])
        changed = int(np.count_nonzero(np.any(v1.probabilities[train] != v2.probabilities[train], axis=(1, 2))))
    else:
        probability_checks = dict(validation_probabilities_identical=False, test_probabilities_identical=False)
        changed = None
    split_receipts = {}
    for name, bank in (('v1', v1), ('v2', v2)):
        collisions = []
        for field in ('instance_id', 'source_uid', 'source_sha256', 'geometry_sha256'):
            seen = {}
            for group in bank.groups:
                if group.get(field) is None:
                    continue
                split = seen.setdefault(group[field], group['split'])
                if split != group['split']:
                    collisions.append(dict(field=field, value=group[field], splits=[split, group['split']]))
        split_receipts[name] = dict(passed=not collisions, collisions=collisions,
                                   instances={split: sorted({g['instance_id'] for g in bank.groups if g['split'] == split})
                                              for split in ('train', 'val', 'test')})
    checks = dict(group_order_identical=same_order, original_group_metadata_identical=base_fields_equal,
                  **unchanged, **probability_checks)
    return dict(passed=all(checks.values()) and all(r['passed'] for r in split_receipts.values()),
                **checks, changed_train_groups=changed, split_nonoverlap=split_receipts,
                v1_fingerprint=v1.fingerprint, v2_fingerprint=v2.fingerprint,
                train_probability_note='Only train probabilities and added train oof metadata may differ.')


def _observation_audit(recipe):
    """Structural source evidence; complementary to independent code review/tests."""
    import ast
    from dataclasses import fields
    import inspect
    import textwrap
    from policy.inference import PolicyState
    from policy.offline import OfflineEpisode, run_episode
    from policy.train_bc import LearnedBCPolicy
    field_names = [f.name for f in fields(PolicyState)]
    expected = ['visual_embedding', 'uncertainty', 'current_view', 'history_mask', 'legal_action_mask']
    state_tree = ast.parse(textwrap.dedent(inspect.getsource(OfflineEpisode.state)))
    prohibited = sorted({node.attr for node in ast.walk(state_tree) if isinstance(node, ast.Attribute)
                         and node.attr in {'bank', 'group', 'index', 'peek', '_recognition', 'probabilities'}})
    select_tree = ast.parse(textwrap.dedent(inspect.getsource(LearnedBCPolicy.select)))
    policy_prohibited = sorted({node.attr for node in ast.walk(select_tree) if isinstance(node, ast.Attribute)
                               and node.attr in {'bank', 'group', 'peek', 'class_index', 'class_name', 'label', 'labels'}})
    run_tree = ast.parse(textwrap.dedent(inspect.getsource(run_episode)))
    policy_lines = [node.lineno for node in ast.walk(run_tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'policy' and node.func.attr == 'select']
    oracle_lines = [node.lineno for node in ast.walk(run_tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == 'OraclePolicy']
    source_root = Path(__file__).resolve().parents[1]
    expected_hashes = recipe.get('code_sha256', {})
    names = ('policy/offline.py', 'policy/inference.py', 'policy/train_bc.py', 'policy/behavioral_cloning.py')
    hashes = {name: _sha(source_root / name) for name in names}
    hashes_match = all(expected_hashes.get(name) == hashes[name] for name in names)
    order_ok = bool(policy_lines and oracle_lines and max(policy_lines) < min(oracle_lines))
    return dict(passed=field_names == expected and not prohibited and not policy_prohibited and order_ok and hashes_match,
                observation_fields=field_names, prohibited_state_attributes=prohibited,
                prohibited_policy_attributes=policy_prohibited, diagnostics_after_policy_selection=order_ok,
                evaluated_source_hashes_match=hashes_match, source_sha256=hashes,
                scope='Structural evidence plus archived code hashes; independent semantic review is also required.')


def _run_inventory(records, recipe):
    actual = {(r['method'], r['policy_seed']) for r in records if r['method'] in VARIANTS}
    expected = {(method, seed) for method in VARIANTS for seed in (11, 23, 37)}
    expected_groups = {(r['split'], r['condition'], r['group_id']) for r in records}
    complete = all({(r['split'], r['condition'], r['group_id']) for r in records
                    if (r['method'], r['policy_seed']) == pair} == expected_groups for pair in expected)
    conditions = {(r['split'], r['condition']) for r in records}
    expected_conditions = {('val', 'iid_normal'), *(('test', c) for c in CONDITIONS)}
    return dict(passed=actual == expected and complete and conditions == expected_conditions and
                set(recipe['variants']) == set(VARIANTS) and recipe['config']['training_seeds'] == [11, 23, 37],
                expected_runs=12, observed_runs=len(actual), runs=[list(p) for p in sorted(actual)],
                identical_scene_population_per_run=complete, conditions=[list(p) for p in sorted(conditions)])


def _selection_audit(root, protocol):
    path = root / 'selection_frozen.json'
    if not path.is_file():
        return dict(passed=False, error='Missing frozen selection receipt')
    frozen = _read_json(path)
    expected_paths = {f'models/{variant}/seed_{seed}/best.pt' for variant in VARIANTS for seed in (11, 23, 37)}
    checkpoints = frozen.get('checkpoints', {})
    unchanged = set(checkpoints) == expected_paths and all(
        (root / name).is_file() and _sha(root / name) == checksum for name, checksum in checkpoints.items())
    return dict(passed=unchanged and frozen.get('selection_split') == 'val' and frozen.get('protocol') == protocol,
                frozen_checkpoints_unchanged=unchanged, checkpoint_count=len(checkpoints),
                selection_split=frozen.get('selection_split'), receipt_sha256=_sha(path),
                selected_at_utc=frozen.get('selected_at_utc'),
                chronology_note='Pipeline writes this receipt before test evaluation; timestamp alone is not a chronology proof.')


def _plots(root, summaries, coverage_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'v1': '#637e93', 'v2': '#d27a39'}
    panels = [('val', 'iid_normal'), *(('test', c) for c in CONDITIONS)]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
    for col, (split, condition) in enumerate(panels):
        for row, metric, label, scale in ((0, 'accuracy', 'Accuracy (%)', 100),
                                          (1, 'mean_views', 'Views per episode', 1)):
            ax = axes[row, col]
            for offset, version in ((-.2, 'v1'), (.2, 'v2')):
                chosen = {r['method']: r for r in summaries if r['version'] == version and
                          r['split'] == split and r['condition'] == condition}
                values = [scale * chosen[v][metric + '_mean'] for v in VARIANTS]
                errors = [scale * (chosen[v][metric + '_std'] or 0) for v in VARIANTS]
                bars = ax.bar(np.arange(4) + offset, values, .38, yerr=errors, capsize=2,
                              color=colors[version], label=version)
                ax.bar_label(bars, fmt='%.1f' if row == 0 else '%.2f', fontsize=7, padding=3, rotation=90)
            ax.set_xticks(range(4), VARIANTS, rotation=35, ha='right')
            ax.set_title(f'{split}: {condition}')
            ax.set_ylabel(label)
            ax.set_ylim(0, 110 if row == 0 else 4.6)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0 and row == 0:
                ax.legend()
    fig.suptitle('v1 in-sample vs v2 OOF demonstrations | frozen evaluation recognizer\n'
                 'Three policy seeds; bars show mean ± sample SD. Test is a repeated benchmark.')
    fig.savefig(root / 'comparison_accuracy_views.png', dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for col, split in enumerate(('train', 'val')):
        for row, metric, label in ((0, 'states', 'Expert-labeled decision states (count)'),
                                  (1, 'represented_groups', 'Scenes with decision states (count)')):
            ax = axes[row, col]
            for offset, version in ((-.2, 'v1'), (.2, 'v2')):
                chosen = {r['class_name']: r for r in coverage_rows if r['version'] == version and r['split'] == split}
                values = [chosen[c][metric] for c in CLASS_NAMES]
                bars = ax.bar(np.arange(6) + offset, values, .38, color=colors[version], label=version)
                ax.bar_label(bars, fmt='%d', fontsize=8, padding=3)
            ax.set_xticks(range(6), CLASS_NAMES)
            ax.set_ylabel(label)
            ax.set_title(f'{split} / iid_normal')
            ax.margins(y=.18)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend()
    fig.suptitle('Decision coverage by source class | original NPZ rows joined to archived bank metadata\n'
                 'Includes every class, including zero-decision classes; counts are not seed averages.')
    fig.savefig(root / 'decision_coverage.png', dpi=145)
    plt.close(fig)


def build_issue3_report(v1_dir, v2_dir, output_dir, *, bank_dir=None):
    """Create separate review artifacts; never modify either input experiment.

    v2_dir accepts an experiment directory or its parent runtime root. Pass
    bank_dir explicitly when the v2 FeatureBank is stored outside that root.
    """
    from policy.feature_bank import load_feature_bank
    v1_root, supplied_v2, root = (Path(p).resolve() for p in (v1_dir, v2_dir, output_dir))
    v2_root = supplied_v2 / 'experiment' if (supplied_v2 / 'experiment' / 'episodes.jsonl').is_file() else supplied_v2
    v1_bank_dir = v1_root / 'feature_bank'
    if bank_dir is None:
        candidates = (supplied_v2 / 'oof_bank', v2_root.parent / 'oof_bank', v2_root / 'feature_bank')
        bank_dir = next((p for p in candidates if (p / 'feature_bank_manifest.json').is_file()), candidates[0])
    v2_bank_dir = Path(bank_dir).resolve()
    # Runtime root/review is allowed; either actual experiment/bank tree is not.
    if any(root == path or root.is_relative_to(path) or path.is_relative_to(root)
           for path in (v1_root, v2_root, v1_bank_dir, v2_bank_dir)):
        raise ValueError('Report output must be separate from the input experiment and bank trees')
    versions = {'v1': v1_root, 'v2': v2_root}
    records = {name: [json.loads(line) for line in (path / 'episodes.jsonl').read_text(encoding='utf-8').splitlines() if line]
               for name, path in versions.items()}
    protocols = {name: _read_json(path / 'protocol.json') for name, path in versions.items()}
    recipes = {name: _read_json(path / 'pipeline_recipe.json') for name, path in versions.items()}
    banks = {'v1': load_feature_bank(v1_bank_dir), 'v2': load_feature_bank(v2_bank_dir)}
    for version in versions:
        _check_episode_bank(records[version], banks[version])
    clean = lambda value: {key: val for key, val in value.items() if key != 'bank_fingerprint'}
    protocol_same = clean(protocols['v1']) == clean(protocols['v2'])
    if not protocol_same:
        raise ValueError('Paired comparison requires identical stopping and cost protocols')
    threshold = protocols['v1']['stop_threshold']
    deltas = matched_episode_deltas(records['v1'], records['v2'], threshold)
    root.mkdir(parents=True, exist_ok=True)
    coverage, coverage_rows, metrics, summaries = {}, [], [], []
    for version, path in versions.items():
        coverage[version] = {}
        for split in ('train', 'val'):
            item = decision_coverage(path / f'{split}_demonstrations.npz', banks[version].groups, split,
                                     export_path=root / f'{version}_{split}_state_metadata.jsonl')
            coverage[version][split] = item
            coverage_rows.extend(dict(version=version, **row) for row in item['per_class_condition'])
        seed_rows = summarize_with_confidence(records[version], threshold)
        metrics.extend(dict(version=version, **row) for row in seed_rows)
        summaries.extend(dict(version=version, **row) for row in aggregate_seed_metrics(seed_rows))
    old_rows = {tuple(row[k] for k in ('method', 'policy_seed', 'split', 'condition')): row
                for row in metrics if row['version'] == 'v1'}
    paired_rows = []
    for row in metrics:
        if row['version'] != 'v2':
            continue
        key = tuple(row[k] for k in ('method', 'policy_seed', 'split', 'condition'))
        old = old_rows[key]
        paired = {k: row[k] for k in ('method', 'policy_seed', 'split', 'condition', 'episodes', 'decision_count')}
        for metric in METRICS:
            paired[metric + '_delta'] = row[metric] - old[metric] if row[metric] is not None and old[metric] is not None else None
        paired.update(v1_decision_count=old['decision_count'], v2_decision_count=row['decision_count'],
                      v1_resolved_count=old['resolved_count'], v2_resolved_count=row['resolved_count'])
        paired_rows.append(paired)
    paired_summaries = aggregate_seed_metrics(paired_rows, [m + '_delta' for m in METRICS])
    baseline = compare_baselines(records['v1'], records['v2'])
    bank_audit = audit_banks(banks['v1'], banks['v2'])
    audits = {name: audit_traces(values) for name, values in records.items()}
    inventories = {name: _run_inventory(records[name], recipes[name]) for name in versions}
    selections = {name: _selection_audit(path, protocols[name]) for name, path in versions.items()}
    observation = _observation_audit(recipes['v2'])
    identities_match = all(banks[name].fingerprint == protocols[name]['bank_fingerprint'] == recipes[name]['bank_fingerprint']
                           for name in versions)
    checks = dict(
        paired_episode_identity_and_truth=dict(passed=True, paired_episodes=len(deltas)),
        data_unchanged_except_train_probabilities=bank_audit,
        split_nonoverlap=dict(passed=all(x['passed'] for x in bank_audit['split_nonoverlap'].values()),
                             versions=bank_audit['split_nonoverlap']),
        protocol_same_except_bank_fingerprint=dict(passed=protocol_same, stop_threshold=threshold,
                                                   max_views=protocols['v2']['max_views']),
        pipeline_recipe_same_except_bank_fingerprint=dict(passed=clean(recipes['v1']) == clean(recipes['v2'])),
        bank_identity_bound_to_protocol=dict(passed=identities_match),
        baselines_unchanged=dict(passed=all(x['identical'] for x in baseline.values()), methods=baseline),
        legal_named_actions_four_view_limit_stop_no_capture=dict(passed=all(x['passed'] for x in audits.values()), versions=audits),
        four_variants_three_seeds=dict(passed=all(x['passed'] for x in inventories.values()), versions=inventories),
        frozen_validation_selection=dict(passed=all(x['passed'] for x in selections.values()), versions=selections),
        decision_metadata_recoverable=dict(passed=True, versions={v: {s: c['states'] for s, c in data.items()}
                                                                for v, data in coverage.items()}),
        observation_only_policy_contract=observation)
    acceptance = dict(all_machine_checks_passed=all(c['passed'] for c in checks.values()), checks=checks,
                      improvement_required=False, status='machine_evidence_only',
                      independent_code_review_required=True,
                      scope='Offline Issue 3 BC acceptance evidence. Does not close an issue or claim merge/live deployment.')
    diagnostics_path = v2_bank_dir / 'fold_report.json'
    diagnostics = _read_json(diagnostics_path) if diagnostics_path.is_file() else None
    report = dict(schema_version=1, benchmark_status='repeated_test_benchmark',
                  inputs={name: str(path) for name, path in versions.items()},
                  input_sha256={name: {file: _sha(path / file) for file in
                                      ('episodes.jsonl', 'protocol.json', 'pipeline_recipe.json',
                                       'train_demonstrations.npz', 'val_demonstrations.npz')}
                                for name, path in versions.items()},
                  bank_directories=dict(v1=str(v1_bank_dir), v2=str(v2_bank_dir)),
                  acceptance=acceptance, coverage=coverage, metrics=metrics, seed_summary=summaries,
                  paired_seed_deltas=paired_rows, paired_seed_summary=paired_summaries,
                  oof_fold_diagnostics=diagnostics,
                  definitions=dict(false_confident='Incorrect terminal prediction with entropy <= shared threshold, regardless of termination reason.',
                                   false_confident_rate_all='false_confident_count / episodes',
                                   false_confident_rate_resolved='false_confident_count / resolved_count; null when denominator is zero',
                                   expert_agreement='Agreement over held-out policy decisions only; automatic stops excluded.',
                                   mean_oracle_regret='Mean privileged one-step best score minus chosen-action score, over held-out decisions.',
                                   paired_deltas='v2 minus v1, joined on method, policy seed, split, condition and exact scene identity.',
                                   sample_sd='Sample SD across policy seeds, ddof=1; null for fewer than two seeds.',
                                   units='accuracy/ECE/Success@4/error rates are fractions; views are counts; cost_m is meters; cost_normalized is camera radii.'),
                  limitations=['Test is a repeated benchmark already evaluated in v1, not a new untouched holdout.',
                               'Nested calibration heads fit 12 instances; outer heads fit 24. Their calibration distributions can differ.',
                               'Validation/test use the original full-training recognizer. Their ECE does not measure OOF-head calibration.',
                               'OOF outer-held training labels in fold diagnostics are diagnostics only and do not select heads.',
                               'Policy seed SD does not quantify uncertainty from new object populations.',
                               'Entropy-based privileged expert scores are not guaranteed to improve recognition accuracy.'])
    for name, rows in (('metrics', metrics), ('seed_summary', summaries), ('decision_coverage', coverage_rows),
                       ('matched_episode_deltas', deltas), ('paired_seed_deltas', paired_rows),
                       ('paired_seed_summary', paired_summaries)):
        _write_table(root, name, rows)
    _write_json(root / 'acceptance.json', acceptance)
    _plots(root, summaries, coverage_rows)
    _write_json(root / 'issue3_report.json', report)
    return report
