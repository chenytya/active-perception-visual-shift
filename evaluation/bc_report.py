"""Metrics from saved episode traces, paired shifts, and reviewable plots."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from vision.calibration import classification_metrics


def select_stop_threshold(validation_bank):
    """Validation-only empirical precision gate; not a confidence guarantee."""
    if not validation_bank.groups or any(g['split'] != 'val' for g in validation_bank.groups):
        raise ValueError('Threshold selection requires validation groups only')
    p = np.asarray(validation_bank.probabilities, dtype=np.float64).reshape(-1, 6)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError('Invalid probabilities')
    labels = np.repeat([g['class_index'] for g in validation_bank.groups], 6)
    entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(1)
    correct = p.argmax(1) == labels
    candidates = []
    for threshold in np.linspace(0, .8, 9):
        accepted = entropy <= threshold
        count = int(accepted.sum())
        accuracy = float(correct[accepted].mean()) if count else None
        candidates.append(dict(threshold=float(threshold), selected_count=count,
                               selected_accuracy=accuracy, coverage=count/len(p)))
    eligible = [r for r in candidates if r['selected_count'] >= 30 and r['selected_accuracy'] >= .95]
    # Lower threshold breaks identical-coverage ties; no extra stopping without evidence.
    selected = max(eligible, key=lambda r: (r['selected_count'], -r['threshold'])) if eligible else candidates[0]
    return dict(selected, fallback=not bool(eligible), candidates=candidates,
                selection_split='val', required_accuracy=.95, minimum_observations=30)


def _group_key(record):
    return record['method'], record['policy_seed'], record['split'], record['condition']


def summarize_episodes(records, stop_threshold):
    grouped = defaultdict(list)
    seen = set()
    for record in records:
        identity = (*_group_key(record), record['group_id'])
        if identity in seen:
            raise ValueError('duplicate episode record')
        seen.add(identity)
        grouped[_group_key(record)].append(record)
    rows = []
    for key, group in sorted(grouped.items()):
        probabilities = np.asarray([r['trace'][-1]['probabilities'] for r in group])
        labels = [r['class_index'] for r in group]
        stats = classification_metrics(np.log(np.maximum(probabilities, 1e-30)), labels)
        row = dict(zip(('method', 'policy_seed', 'split', 'condition'), key))
        row.update(episodes=len(group), accuracy=stats['accuracy'], macro_f1=stats['macro_f1'],
                   ece=stats['ece'], nll=stats['nll'], per_class=stats['per_class'],
                   mean_views=float(np.mean([r['num_views'] for r in group])),
                   mean_cost_m=float(np.mean([r['total_cost_m'] for r in group])),
                   mean_cost_normalized=float(np.mean([r['total_cost_normalized'] for r in group])),
                   mean_entropy_reduction=float(np.mean([r['initial_uncertainty']-r['final_uncertainty'] for r in group])),
                   unresolved_rate=float(np.mean([r['unresolved'] for r in group])),
                   termination_counts=dict(Counter(r['termination_reason'] for r in group)))
        for k in (1, 2, 4):
            row[f'success_at_{k}'] = float(np.mean([
                any(t['prediction'] == r['class_index'] and t['uncertainty'] <= stop_threshold
                    for t in r['trace'][:k]) for r in group]))
        confident = [r for r in group if not r['unresolved']]
        row['resolved_accuracy'] = (float(np.mean([r['prediction'] == r['class_index'] for r in confident]))
                                    if confident else None)
        decisions = [t for r in group for t in r['trace'] if 'oracle_agreement' in t]
        row['decision_count'] = len(decisions)
        row['expert_agreement'] = float(np.mean([t['oracle_agreement'] for t in decisions])) if decisions else None
        row['mean_oracle_regret'] = float(np.mean([t['oracle_regret'] for t in decisions])) if decisions else None
        rows.append(row)
    return rows


def paired_shift_drops(records, splits=('test',)):
    """Normal-minus-shift accuracy and view change on paired scenes of the given split(s)."""
    by_seed = defaultdict(dict)
    for r in records:
        if r['split'] not in splits:
            continue
        key = (r['method'], r['policy_seed'], r['instance_id'], r['start_index'], r['seed'])
        if r['condition'] in by_seed[key]:
            raise ValueError('duplicate matched condition')
        by_seed[key][r['condition']] = r
    changes = defaultdict(list)
    for key, conditions in by_seed.items():
        if set(conditions) != {'iid_normal', 'low_light', 'partial_occlusion'}:
            raise ValueError('paired test conditions must cover identical episode populations')
        normal = conditions['iid_normal']
        for shift in ('low_light', 'partial_occlusion'):
            altered = conditions[shift]
            changes[key[0], key[1], shift].append((
                int(normal['prediction'] == normal['class_index'])-int(altered['prediction'] == altered['class_index']),
                altered['num_views']-normal['num_views']))
    return [dict(method=method, policy_seed=seed, condition=condition, paired_groups=len(values),
                 accuracy_drop=float(np.mean([v[0] for v in values])),
                 change_in_mean_views=float(np.mean([v[1] for v in values])))
            for (method, seed, condition), values in sorted(changes.items())]


def seed_summary(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row['method'], row['split'], row['condition']].append(row)
    metrics = ('accuracy', 'macro_f1', 'mean_views', 'mean_cost_m', 'mean_cost_normalized',
               'ece', 'unresolved_rate', 'success_at_1', 'success_at_2', 'success_at_4',
               'expert_agreement', 'mean_oracle_regret')
    summaries = []
    for (method, split, condition), group in sorted(buckets.items()):
        result = dict(method=method, split=split, condition=condition,
                      seeds=len(group), episodes_per_seed=group[0]['episodes'])
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            result[metric+'_mean'] = float(np.mean(values)) if values else None
            result[metric+'_std'] = (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0) if values else None
        summaries.append(result)
    return summaries


def save_reports(records, output_dir, stop_threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = summarize_episodes(records, stop_threshold)
    summaries = seed_summary(rows)
    drops = paired_shift_drops(records)
    instances = defaultdict(list)
    for r in records:
        instances[(*_group_key(r), r['instance_id'], r['class_name'])].append(r)
    instance_rows = [dict(zip(('method', 'policy_seed', 'split', 'condition', 'instance_id', 'class_name'), key),
                          episodes=len(values), accuracy=float(np.mean([r['prediction'] == r['class_index'] for r in values])),
                          mean_views=float(np.mean([r['num_views'] for r in values])))
                     for key, values in sorted(instances.items())]
    for name, data in [('metrics', rows), ('seed_summary', summaries), ('paired_shift_drops', drops),
                       ('per_instance', instance_rows)]:
        (root / f'{name}.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
        flattened = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in data]
        if flattened:
            with (root / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
                writer.writeheader()
                writer.writerows(flattened)
    conditions = ('iid_normal', 'low_light', 'partial_occlusion')
    methods = ('front_only', 'random', 'coverage', 'vanilla', 'uncertainty', 'history', 'full', 'oracle')
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for col, condition in enumerate(conditions):
        chosen = {r['method']: r for r in summaries if r['split'] == 'test' and r['condition'] == condition}
        available = [m for m in methods if m in chosen]
        for row, metric, label in [(0, 'accuracy', 'Final recognition accuracy (%)'),
                                   (1, 'mean_views', 'Observed views per episode')]:
            scale = 100 if row == 0 else 1
            ax = axes[row, col]
            ax.bar(np.arange(len(available)), [scale*chosen[m][metric+'_mean'] for m in available],
                   yerr=[scale*chosen[m][metric+'_std'] for m in available], color='#386c91', capsize=3)
            ax.set_xticks(np.arange(len(available)), available, rotation=40, ha='right')
            ax.set_title(condition)
            ax.set_ylabel(label)
            ax.set_ylim(0, 100 if row == 0 else 4.1)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Unseen-instance test: BC uses 3 seeds; random uses 10; bars show mean +/- sample SD\n'
                 'Same scenes, frozen classifier and stopping rule; oracle uses privileged future views')
    fig.savefig(root / 'policy_comparison.png', dpi=140)
    plt.close(fig)
    return dict(metrics=rows, seed_summary=summaries, paired_shift_drops=drops)


def save_episode_previews(records, bank, output_dir):
    """Show actual full-BC decisions, including confidently wrong failures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from simulation.camera_views import VIEW_IDS

    lookup = {g['group_id']: g for g in bank.groups}
    candidates = [r for r in records if r['method'] == 'full' and r['policy_seed'] == 11 and r['split'] == 'test']
    picks = []
    for condition in ('iid_normal', 'low_light', 'partial_occlusion'):
        subset = [r for r in candidates if r['condition'] == condition]
        for wrong in (False, True):
            matches = [r for r in subset if (r['prediction'] != r['class_index']) == wrong]
            if matches:
                picks.append(max(matches, key=lambda r: r['num_views']))
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 4, figsize=(13, 3.4*len(picks)), squeeze=False)
    for row_index, record in enumerate(picks):
        group = lookup[record['group_id']]
        for col in range(4):
            ax = axes[row_index, col]
            ax.axis('off')
            if col >= len(record['trace']):
                continue
            step = record['trace'][col]
            source = Path(group['source_root']) / group['images'][VIEW_IDS.index(step['view_id'])]
            with Image.open(source) as im:
                ax.imshow(im)
            caption = f"{step['view_id']} | H={step['uncertainty']:.3f}\npred={step['prediction']}, conf={step['confidence']:.2f}"
            if col == 0:
                caption = f"{record['condition']} / true={record['class_name']}\n" + caption
            if col == len(record['trace'])-1:
                caption += f"\n{record['termination_reason']}"
            ax.set_title(caption, fontsize=9)
    fig.suptitle('Actual BC full trajectories, seed 11. Empty columns were not observed.\n'
                 'Class indices: mug 0, bottle 1, can 2, bowl 3, camera 4, laptop 5')
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(Path(output_dir) / 'episode_previews.png', dpi=130)
    plt.close(fig)
