"""Validation artifacts and training curves; never accesses the test partition."""
import json
from pathlib import Path
import numpy as np
import torch
from vision.calibration import classification_metrics, _inputs, _probabilities


def _plotter():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def save_validation_report(output_dir, logits, labels, rows, class_names, temperature=1.0, source_root=None):
    """Save predictions, grouped metrics and figures from supplied validation rows."""
    x,y = _inputs(logits, labels)
    if len(rows) != len(y) or len(class_names) != 6 or len(set(class_names)) != 6:
        raise ValueError('Expected one row per prediction and six unique class names')
    # Recognizer selection rows only: 'val', or methodology v3's separate 'recognizer_val' split.
    partitions = {row.get('split', 'val') for row in rows}
    if len(partitions) != 1 or not partitions <= {'val', 'recognizer_val'}:
        raise ValueError('Validation reports require validation rows only')
    destination = Path(output_dir)
    destination.mkdir(parents=True,exist_ok=True)
    metrics = classification_metrics(logits,labels,temperature)
    metrics['class_names'] = list(class_names)
    metrics['evaluation_partition'] = partitions.pop()
    metrics['per_class'] = [{**r,'class_name':class_names[r['class_index']]} for r in metrics['per_class']]
    for key,name in [('view_id','per_view'),('instance_id','per_instance')]:
        groups = {}
        for index,row in enumerate(rows):
            groups.setdefault(str(row.get(key,'unknown')),[]).append(index)
        metrics[name] = {group:classification_metrics(torch.from_numpy(x[indices]),torch.from_numpy(y[indices]),temperature)
                         for group,indices in groups.items()}
    probabilities,_ = _probabilities(x,temperature)
    predicted = probabilities.argmax(1)
    with (destination/'val_predictions.jsonl').open('w',encoding='utf-8') as stream:
        for i,row in enumerate(rows):
            record = {**row,'true_class_index':int(y[i]),'true_class_name':class_names[y[i]],
                      'predicted_class_index':int(predicted[i]),'predicted_class_name':class_names[predicted[i]],
                      'correct':bool(y[i]==predicted[i]),'confidence':float(probabilities[i].max()),
                      'probabilities':probabilities[i].tolist(),'logits':x[i].tolist(),'temperature':float(temperature)}
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    (destination/'validation_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plt = _plotter()
    fig,ax = plt.subplots(figsize=(8,7))
    matrix = np.asarray(metrics['confusion_matrix'])
    display = ax.imshow(matrix,cmap='Blues')
    fig.colorbar(display,ax=ax)
    ax.set(xticks=range(6),yticks=range(6),xticklabels=class_names,yticklabels=class_names,
           xlabel='Predicted class',ylabel='True class',title='Validation confusion matrix')
    for i in range(6):
        for j in range(6):
            ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(destination/'confusion_matrix.png',dpi=150); plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    nonempty = [b for b in metrics['reliability_bins'] if b['count']]
    axes[0].plot([0,1],[0,1],color='gray',linestyle='--')
    axes[0].plot([b['confidence'] for b in nonempty],[b['accuracy'] for b in nonempty],'o-')
    axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='Mean confidence',ylabel='Observed accuracy',title=f"Reliability (ECE {metrics['ece']:.3f})")
    axes[1].hist(probabilities.max(1),bins=np.linspace(0,1,16))
    axes[1].set(xlabel='Confidence',ylabel='Images',title='Validation confidence')
    fig.tight_layout(); fig.savefig(destination/'confidence_reliability.png',dpi=150); plt.close(fig)
    if source_root is not None:
        from PIL import Image,ImageOps,ImageDraw
        wrong = np.flatnonzero(predicted != y)[:24]
        if len(wrong):
            sheet = Image.new('RGB',(4*224,((len(wrong)+3)//4)*256),'white')
            draw = ImageDraw.Draw(sheet)
            for slot,i in enumerate(wrong):
                # Combined datasets tag each row with its own source root.
                root = Path(rows[i].get('source_root') or source_root).resolve()
                path = (root/rows[i]['image']).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('Image escapes source_root')
                with Image.open(path) as source:
                    tile = ImageOps.contain(source.convert('RGB'),(224,224))
                px,py = (slot%4)*224,(slot//4)*256
                sheet.paste(tile,(px+(224-tile.width)//2,py))
                draw.text((px+3,py+226),f'{class_names[y[i]]} -> {class_names[predicted[i]]}',fill='black')
                draw.text((px+3,py+240),f'confidence {probabilities[i].max():.3f}',fill='black')
            sheet.save(destination/'wrong_examples.png')
    return metrics


def plot_training_history(output_dir, history):
    if not history:
        raise ValueError('history must not be empty')
    destination = Path(output_dir)
    destination.mkdir(parents=True,exist_ok=True)
    plt = _plotter()
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    epochs = [r['epoch'] for r in history]
    for ax,metric in zip(axes,('loss','accuracy')):
        for split in ('train','val'):
            ax.plot(epochs,[r[f'{split}_{metric}'] for r in history],label=split)
        ax.set(xlabel='Epoch',ylabel=metric.capitalize())
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout()
    path = destination/'training_curves.png'
    fig.savefig(path,dpi=150); plt.close(fig)
    return path
