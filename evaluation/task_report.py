"""Task pilot training curves and observed evidence examples, after completion."""
import csv
import json
from pathlib import Path


def save_task_details(output, bank, label_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    output=Path(output)
    reports=output/'reports'
    reports.mkdir(exist_ok=True)
    summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for run in summary['runs']:
        path=output/f"models/{run['method']}/seed_{run['seed']}/metrics.csv"
        with path.open(encoding='utf-8') as stream:
            rows=list(csv.DictReader(stream))
        val=[r for r in rows if r['val_utility']]
        style='-' if run['method']=='task_conditioned' else '--'
        label=f"{run['method']} {run['seed']} (best {run['best_update']})"
        axes[0].plot([int(r['update']) for r in val],[float(r['val_utility']) for r in val],style,label=label)
        axes[1].plot([int(r['update']) for r in rows if r['mean_episode_return']],
                     [float(r['mean_episode_return']) for r in rows if r['mean_episode_return']],style,label=label)
    axes[0].set(xlabel='update',ylabel='two-task validation utility')
    axes[1].set(xlabel='update',ylabel='sampled training episode return')
    axes[0].legend(fontsize=7)
    fig.suptitle('Fixed six-run pilot; reused validation, no test checkpoint selection')
    fig.savefig(reports/'training_curves.png',dpi=150)
    plt.close(fig)
    records=[json.loads(line) for line in (output/'test_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
    groups={g['group_id']:g for g in bank.groups}
    labels={r['group_id']:r['visible'] for r in json.loads(Path(label_path).read_text(encoding='utf-8'))['records']}
    selected=[r for r in records if r['method']=='task_conditioned' and r['policy_seed']==11 and r['condition']=='iid_normal']
    examples=[]
    for inspect in selected:
        if inspect['task']!='INSPECT_FEATURE' or not inspect['success']:
            continue
        identify=next(r for r in selected if r['task']=='IDENTIFY' and r['group_id']==inspect['group_id'])
        if identify['num_views']<inspect['num_views']:
            examples=[identify,inspect]
            break
    if examples:
        fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
        for record,row in zip(examples,axes):
            group=groups[record['group_id']]
            for ax in row:ax.axis('off')
            for step,ax in zip(record['trace'],row):
                index=group['view_ids'].index(step['view_id'])
                ax.imshow(Image.open(Path(group['source_root'])/group['images'][index]).convert('RGB'))
                ax.set_title(f"{record['task']} / {step['view_id']}\nvisible={labels[record['group_id']][index]}, action={step['action']}",fontsize=8)
        fig.suptitle('Same scene, different tasks: observed evidence only; labels shown for review')
        fig.savefig(reports/'task_evidence.png',dpi=150)
        plt.close(fig)
        (reports/'task_evidence.json').write_text(json.dumps(examples,indent=2)+'\n',encoding='utf-8')
    return reports
