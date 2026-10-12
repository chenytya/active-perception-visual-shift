"""Post-process completed experiments without changing their frozen receipts."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _records(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def trajectory_example(record, bank, destination):
    """Plot measured world positions and only actually observed RGB images."""
    from PIL import Image
    from simulation.camera_views import VIEW_IDS
    plt = _plots()
    index = next(i for i, g in enumerate(bank.groups) if g['group_id'] == record['group_id'])
    group, positions = bank.groups[index], bank.positions[index]
    visited = [VIEW_IDS.index(t['view_id']) for t in record['trace']]
    fig = plt.figure(figsize=(14, 6), layout='constrained')
    grid = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(grid[0, :2], projection='3d')
    ax.scatter(*positions.T, color='gray', alpha=.5)
    center = group['scene_parameters']['object_center_m']
    ax.scatter(*center, color='black', marker='s', label='object center')
    for view, position in zip(VIEW_IDS, positions):
        ax.text(*position, view, fontsize=8)
    selected = positions[visited]
    ax.plot(*selected.T, 'o-', color='tab:blue', label='observed camera path')
    for ordinal, point in enumerate(selected, 1):
        ax.text(*point, str(ordinal), color='tab:blue')
    ax.set(xlabel='world X (m)', ylabel='world Y (m)', zlabel='world Z (m)')
    ax.legend(fontsize=8)
    info = fig.add_subplot(grid[0, 2:])
    info.axis('off')
    info.text(.01, .9, '\n'.join([record['method'] + ' / seed ' + str(record['policy_seed']),
              group['class_name'] + ' / ' + group['condition'], group['instance_id'],
              ' -> '.join(VIEW_IDS[i] for i in visited),
              'termination: ' + record['termination_reason'],
              f"class correct: {record['prediction'] == record['class_index']}",
              f"travel: {record['total_cost_m']:.3f}m; normalized {record['total_cost_normalized']:.3f}",
              'STOP/confidence/budget add no camera point.']), va='top', fontsize=10)
    for ordinal, view in enumerate(visited):
        ax = fig.add_subplot(grid[1, ordinal])
        ax.imshow(Image.open(Path(group['source_root']) / group['images'][view]).convert('RGB'))
        trace = record['trace'][ordinal]
        ax.set_title(f"{ordinal+1}. {VIEW_IDS[view]}\nH={trace['uncertainty']:.3f}", fontsize=10)
        ax.axis('off')
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def robustness_reports(output, bank):
    output = Path(output)
    summary = _json(output / 'summary.json')
    if summary['state'] != 'COMPLETE':
        raise ValueError('Only completed frozen evaluations can be reported')
    reports = output / 'reports'
    reports.mkdir(exist_ok=True)
    rows = [r for r in summary['condition_aggregated'] if r['split'] == 'test']
    methods = list(dict.fromkeys(r['method'] for r in rows))
    conditions = ('iid_normal', 'low_light', 'partial_occlusion')
    plt = _plots()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    for ax, metric, label in zip(axes, ('accuracy', 'mean_views', 'mean_cost_normalized'),
                                ('classification accuracy (%)', 'observations', 'normalized travel')):
        scale = 100 if metric == 'accuracy' else 1
        x = np.arange(len(methods))
        for ordinal, condition in enumerate(conditions):
            selected = [next(r for r in rows if r['method'] == method and r['condition'] == condition) for method in methods]
            ax.bar(x + (ordinal-1)*.25, [r[metric+'_mean']*scale for r in selected], .25,
                   yerr=[r[metric+'_std']*scale for r in selected], label=condition)
        ax.set_xticks(x, methods, rotation=65, ha='right', fontsize=8)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Repeated benchmark: frozen selection; SD across seeds, not confidence intervals')
    fig.savefig(reports/'conditions.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    metrics = ('wrong_initial_confidence', 'wrong_later_confidence', 'wrong_active_stop', 'wrong_budget')
    selected = [next(r for r in rows if r['method'] == 'ppo' and r['condition'] == c) for c in conditions]
    bottom = np.zeros(3)
    for metric in metrics:
        values = np.array([r[metric+'_rate_mean']*100 for r in selected])
        ax.bar(conditions, values, bottom=bottom, label=metric)
        bottom += values
    ax.set_ylabel('incorrect episodes (% of all scenes)')
    ax.legend(fontsize=9)
    ax.set_title('PPO error causes: automatic confidence, active STOP, budget')
    fig.savefig(reports/'ppo_errors.png', dpi=150)
    plt.close(fig)
    episodes = _records(output/'episodes.jsonl')
    examples = []
    for condition in conditions:
        candidates = [r for r in episodes if r['method']=='ppo' and r['policy_seed']==11 and r['split']=='test' and r['condition']==condition]
        for correct in (False, True):
            subset = [r for r in candidates if (r['prediction']==r['class_index']) == correct and r['num_views']>1]
            if subset:
                record = sorted(subset, key=lambda r:r['group_id'])[0]
                name = f"trajectory_{condition}_{'correct' if correct else 'wrong'}.png"
                trajectory_example(record, bank, reports/name)
                examples.append({'file': name, 'group_id': record['group_id'], 'correct':correct})
    (reports/'examples.json').write_text(json.dumps(examples,indent=2)+'\n', encoding='utf-8')
    return reports


def task_reports(output):
    """Metrics use task success; feature inspection is not classification accuracy."""
    output = Path(output)
    summary = _json(output/'summary.json')
    if summary.get('state', summary.get('stage')) != 'COMPLETE':
        raise ValueError('Task experiment is not complete')
    path = output/'test_episodes.jsonl'
    records = _records(path)
    reports = output/'reports'
    reports.mkdir(exist_ok=True)
    buckets = defaultdict(list)
    for r in records:
        buckets[r['method'], r['task'], r['condition'], r['policy_seed']].append(r)
    rows=[]
    for key, group in sorted(buckets.items()):
        rows.append(dict(zip(('method','task','condition','seed'),key)) | dict(
            success=float(np.mean([r['success'] for r in group])),
            ceiling=float(np.mean([not r['feature_unreachable'] for r in group])),
            mean_views=float(np.mean([r['num_views'] for r in group])),
            utility=float(np.mean([r['utility'] for r in group])), episodes=len(group)))
    (reports/'task_success_rows.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    plt = _plots()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    methods=sorted({r['method'] for r in rows})
    for task, axes_row in zip(('IDENTIFY','INSPECT_FEATURE'), axes):
        for condition, ax in zip(('iid_normal','low_light','partial_occlusion'), axes_row):
            subset=[r for r in rows if r['task']==task and r['condition']==condition]
            values=[np.mean([r['success'] for r in subset if r['method']==m])*100 for m in methods]
            sd=[np.std([r['success'] for r in subset if r['method']==m],ddof=1)*100 if sum(r['method']==m for r in subset)>1 else 0 for m in methods]
            ax.bar(methods,values,yerr=sd)
            if task=='INSPECT_FEATURE':
                ax.axhline(subset[0]['ceiling']*100,color='red',ls='--',label='all-six feature ceiling')
                ax.legend(fontsize=7)
            ax.tick_params(axis='x',labelrotation=65,labelsize=7)
            ax.set_ylim(0,105)
            ax.set_title(task+' / '+condition,fontsize=10)
            ax.set_ylabel('task success (%)')
    fig.suptitle('Task-view pilot: 12 test objects, one matched start; assistant visibility labels')
    fig.savefig(reports/'task_success.png',dpi=160)
    plt.close(fig)
    return reports
