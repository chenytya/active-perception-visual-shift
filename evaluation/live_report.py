"""Post-run review sheets from actual captured online RGB, without replay images."""
import json
from pathlib import Path


def save_live_preview(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    output = Path(output)
    records = json.loads((output/'episodes.json').read_text(encoding='utf-8'))
    classes = ('mug','bottle','can','bowl','camera','laptop')
    conditions = ('iid_normal','low_light','partial_occlusion')
    reports=output/'reports'
    reports.mkdir(exist_ok=True)
    fig, axes=plt.subplots(6,3,figsize=(10,19),layout='constrained')
    for name,row in zip(classes,axes):
        for condition,ax in zip(conditions,row):
            record=next(r for r in records if r['class_name']==name and r['condition']==condition)
            ax.imshow(Image.open(record['trace'][0]['image_path']).convert('RGB'))
            ax.axis('off')
            ax.set_title(f"{name} / {condition}\nfinal {classes[record['prediction']]}; {record['num_views']} observations",
                         color='green' if record['correct'] else 'red',fontsize=9)
    fig.suptitle('Actual online RGB smoke: first frames; final predictions shown\n6 validation objects × 3 conditions; not formal robustness/feature metrics')
    fig.savefig(reports/'actual_rgb.png',dpi=130)
    plt.close(fig)
    record=next(r for r in records if r['num_views']==4)
    fig,axes=plt.subplots(1,4,figsize=(13,4),layout='constrained')
    for step,ax in zip(record['trace'],axes):
        ax.imshow(Image.open(step['image_path']).convert('RGB'))
        ax.axis('off')
        ax.set_title(f"{step['view_id']}\nH={step['entropy']:.3f}; action={step['action']}",fontsize=9)
    fig.suptitle(f"Actual selected observations: {record['class_name']} / {record['termination_reason']}")
    fig.savefig(reports/'four_observations.png',dpi=140)
    plt.close(fig)
    return reports
