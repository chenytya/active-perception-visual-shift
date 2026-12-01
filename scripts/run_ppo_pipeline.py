"""Run one BC-initialized PPO pilot, using train/validation and matched baselines."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEEDS = (11, 23, 37)
DEFAULT_V2 = Path('D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008')
DEFAULT_BC = Path('D:/robot_rl/YCB_Camera_Demo/outputs/rsi_bc_loop_recovered_20261009/candidates/round1_cost0')
DEFAULT_OUTPUT = Path('D:/robot_rl/YCB_Camera_Demo/outputs/ppo_bc_pilot_20261011')


def verify_receipt(root, name='complete.json'):
    from policy.pipeline import file_sha
    root=Path(root).resolve()
    receipt=json.loads((root/name).read_text(encoding='utf-8'))
    hashes=receipt.get('artifacts_sha256',{})
    if not hashes:
        raise ValueError('Missing artifact checksum receipt')
    for relative,digest in hashes.items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha(path)!=digest:
            raise ValueError(f'Invalid artifact path or checksum: {relative}')
    return receipt


def validate_output(output,sources):
    output=Path(output).resolve()
    for source in sources:
        source=Path(source).resolve()
        if output==source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('PPO output must be separate from all source directories')


def random_scene_seed(seed,group):
    scene=f"{seed}:{group['instance_id']}:{group['start_index']}:{group['seed']}"
    return int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4],'little')


def runtime_identity():
    import platform
    import numpy as np
    import torch
    return dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
                platform=platform.platform(),device='cpu')


def promotion(ppo,bc,cost_weight):
    import numpy as np
    p,b={r['policy_seed']:r for r in ppo},{r['policy_seed']:r for r in bc}
    if len(ppo)!=3 or len(bc)!=3 or set(p)!=set(SEEDS) or set(b)!=set(SEEDS):
        raise ValueError('Promotion requires exactly the same three paired seeds')
    deltas={k:float(np.mean([p[s][k]-b[s][k] for s in SEEDS])) for k in
            ('accuracy','macro_f1','mean_views','mean_cost_normalized')}
    utility=[p[s]['accuracy']-b[s]['accuracy']-cost_weight*(p[s]['mean_cost_normalized']-b[s]['mean_cost_normalized']) for s in SEEDS]
    classes=[]
    for s in SEEDS:
        a={c['class_name']:c['accuracy'] for c in p[s]['per_class']}
        z={c['class_name']:c['accuracy'] for c in b[s]['per_class']}
        if set(a)!=set(z):
            raise ValueError('Promotion requires matching class populations')
        classes.append({c:a[c]-z[c] for c in a})
    class_deltas={c:float(np.mean([a[c] for a in classes])) for c in classes[0]}
    tests=[(float(np.mean(utility))>=.005-1e-10,'mean utility improvement below 0.005'),
           (sum(d>1e-10 for d in utility)>=2,'fewer than two seeds improve utility'),
           (deltas['accuracy']>=-1e-10,'mean accuracy decreases'),
           (deltas['macro_f1']>=-1e-10,'mean macro F1 decreases'),
           (min(class_deltas.values())>=-.05-1e-10,'a class loses more than five percentage points')]
    reasons=[reason for passed,reason in tests if not passed]
    return dict(retain=not reasons,reasons=reasons,deltas=deltas,mean_utility_gain=float(np.mean(utility)),
                paired_seed_utility_deltas=dict(zip(map(str,SEEDS),utility)),per_class_deltas=class_deltas)


def evaluate(bank,protocol,policies,cost_weight):
    import numpy as np
    from policy.offline import OfflineEpisode,RandomPolicy,run_episode
    from evaluation.bc_report import summarize_episodes
    from vision.dataset import CLASS_NAMES
    if not bank.groups or any(g['split']!='val' for g in bank.groups):
        raise ValueError('PPO comparisons permit validation episodes only')
    records=[]
    for method,seed,policy in policies:
        for index,group in enumerate(bank.groups):
            selected=RandomPolicy(random_scene_seed(seed,group)) if method=='random' else policy
            record=run_episode(OfflineEpisode(bank,index,protocol),selected)
            record.update(method=method,policy_seed=seed)
            records.append(record)
    rows=summarize_episodes(records,protocol.stop_threshold)
    for row in rows:
        row['utility']=row['accuracy']-cost_weight*row['mean_cost_normalized']
        row['wrong_policy_stop_count']=sum(r['prediction']!=r['class_index'] and r['termination_reason']=='policy_stop'
            for r in records if r['method']==row['method'] and r['policy_seed']==row['policy_seed'])
        row['per_class']=[c|dict(class_name=CLASS_NAMES[c['class_index']],accuracy=c['recall']) for c in row['per_class']]
        ids=sorted({r['instance_id'] for r in records})
        row['per_instance']={iid:float(np.mean([r['prediction']==r['class_index'] for r in records
             if r['instance_id']==iid and r['method']==row['method'] and r['policy_seed']==row['policy_seed']])) for iid in ids}
    return records,rows


def _plots(output,rows,cost_weight):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for seed in SEEDS:
        history=list(csv.DictReader((output/f'models/seed_{seed}/metrics.csv').open(encoding='utf-8')))
        for column,ax in (('val_accuracy',axes[0,0]),('val_utility',axes[0,1])):
            selected=[r for r in history if r.get(column) not in ('',None)]
            ax.plot([int(r['update']) for r in selected],[float(r[column]) for r in selected],label=f'seed {seed}')
    axes[0,0].set_title('Greedy validation accuracy');axes[0,1].set_title(f'Validation utility: accuracy - {cost_weight} cost')
    methods=('front_only','coverage','random','bc','ppo')
    for metric,ax in (('mean_views',axes[1,0]),('utility',axes[1,1])):
        values=[np.mean([r[metric] for r in rows if r['method']==m]) for m in methods]
        ax.bar(methods,values,color=['#999999','#999999','#999999','#438c91','#df815b'])
        ax.set_title(metric)
    for ax in axes[0]:
        ax.set_xlabel('PPO update');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('PPO pilot — reused validation, not untouched-test evidence')
    fig.savefig(output/'comparison.png',dpi=150)
    plt.close(fig)


def _previews(output,bank,records):
    from PIL import Image,ImageDraw,ImageFont
    from vision.dataset import CLASS_NAMES,VIEW_IDS
    chosen=[]
    for r in records:
        if r['method']=='ppo' and r['policy_seed']==11 and r['prediction']!=r['class_index'] and r['num_views']>1:
            if r['instance_id'] not in {x['instance_id'] for x in chosen}:
                chosen.append(r)
        if len(chosen)==3: break
    if not chosen: chosen=[r for r in records if r['method']=='ppo' and r['policy_seed']==11][:3]
    image=Image.new('RGB',(1000,240*len(chosen)+50),'#f5f5f5')
    draw=ImageDraw.Draw(image)
    try: font=ImageFont.truetype('arial.ttf',14)
    except OSError: font=ImageFont.load_default()
    groups={g['group_id']:g for g in bank.groups}
    draw.text((10,10),'PPO selected checkpoint: actual validation observation sequences',fill='black',font=font)
    for row,r in enumerate(chosen):
        y=50+row*240
        draw.text((10,y),f"True: {r['class_name']} | predicted {CLASS_NAMES[r['prediction']]} | {r['termination_reason']} | ...{r['instance_id'][-8:]}",fill='black',font=font)
        group=groups[r['group_id']]
        for col,t in enumerate(r['trace']):
            path=Path(group['source_root'])/group['images'][VIEW_IDS.index(t['view_id'])]
            with Image.open(path) as source:
                tile=source.convert('RGB').resize((190,190))
            x=10+col*245
            image.paste(tile,(x,y+25))
            draw.text((x,y+217),f"{t['view_id']} -> {CLASS_NAMES[t['prediction']]}",fill='black',font=font)
    image.save(output/'episode_previews.png')


def run_pipeline(v2_root,bc_root,output,config=None,*,previews=True):
    import numpy as np
    from policy.feature_bank import load_feature_bank,MANIFEST_NAME
    from policy.offline import EpisodeProtocol,CoveragePolicy
    from policy.pipeline import file_sha,json_sha,write_json
    from policy.train_bc import LearnedBCPolicy
    from policy.train_ppo import DEFAULT_CONFIG,CODE_DEPENDENCIES,validate_config,train_ppo,LearnedPPOPolicy
    from evaluation.stop_diagnostics import AlwaysStopPolicy
    v2_root,bc_root,output=map(lambda p:Path(p).resolve(),(v2_root,bc_root,output))
    validate_output(output,[v2_root,bc_root])
    bc_receipt=verify_receipt(bc_root)
    bc_recipe=json.loads((bc_root/'run_recipe.json').read_text())
    if bc_receipt.get('recipe_sha256')!=json_sha(bc_recipe):
        raise ValueError('BC completion recipe mismatch')
    if bc_recipe.get('source_root')!=str(v2_root):
        raise ValueError('BC and PPO source directories differ')
    for relative,digest in bc_recipe['source_sha256'].items():
        path=(v2_root/relative).resolve()
        if not path.is_relative_to(v2_root) or not path.is_file() or file_sha(path)!=digest:
            raise ValueError(f'BC source artifact changed: {relative}')
    bc_summary=json.loads((bc_root/'summary.json').read_text())
    if bc_summary['config']!=dict(objective='entropy',cost_weight=0.,sampling='archive',min_stop_views=1) or bc_summary['seeds']!=list(SEEDS):
        raise ValueError('Pilot requires the retained three-seed RSI BC configuration')
    bank=load_feature_bank(v2_root/'oof_bank')
    if bank.fingerprint!=bc_recipe['bank_fingerprint']:
        raise ValueError('BC and PPO feature bank fingerprints differ')
    train,val=bank.for_split('train'),bank.for_split('val')
    if len(train.groups)!=720 or len(val.groups)!=120 or {g['instance_id'] for g in train.groups}&{g['instance_id'] for g in val.groups}:
        raise ValueError('Pilot train/validation population or instance split differs')
    protocol_record=json.loads((v2_root/'experiment/protocol.json').read_text())
    protocol=EpisodeProtocol(protocol_record['stop_threshold'],protocol_record['cost_weight'],protocol_record['max_views'])
    if asdict(protocol)!=bc_recipe['protocol'] or protocol.max_views!=4:
        raise ValueError('PPO observation protocol differs from the frozen BC protocol')
    training=validate_config(config or {})
    codes=tuple(sorted(set(CODE_DEPENDENCIES)|{'scripts/run_ppo_pipeline.py','evaluation/stop_diagnostics.py','policy/pipeline.py'}))
    checkpoints={str(s):str((bc_root/f'seeds/seed_{s}/model/best.pt').resolve()) for s in SEEDS}
    source_hashes={str(v2_root/'oof_bank'/MANIFEST_NAME):file_sha(v2_root/'oof_bank'/MANIFEST_NAME),
                   str(v2_root/'experiment/protocol.json'):file_sha(v2_root/'experiment/protocol.json'),
                   str(bc_root/'complete.json'):file_sha(bc_root/'complete.json')}
    source_hashes.update({p:file_sha(p) for p in checkpoints.values()})
    recipe=dict(training=training,seeds=list(SEEDS),bank_fingerprint=bank.fingerprint,protocol=asdict(protocol),runtime=runtime_identity(),
                source_hashes=source_hashes,previews=previews,
                code_sha256={p:file_sha(ROOT/p) for p in codes})
    output.mkdir(parents=True,exist_ok=True)
    recipe_path=output/'pipeline_recipe.json'
    if recipe_path.exists():
        if json.loads(recipe_path.read_text())!=recipe: raise ValueError('PPO pipeline recipe changed; choose a new output')
    elif any(output.iterdir()): raise ValueError('PPO output contains unclaimed files')
    else: write_json(recipe_path,recipe)
    if (output/'complete.json').exists():
        receipt=verify_receipt(output)
        if receipt['recipe_sha256']!=json_sha(recipe): raise ValueError('PPO completion recipe mismatch')
        print(f'REUSED completed PPO pilot: {output}',flush=True)
        return json.loads((output/'summary.json').read_text())
    def status(stage,**kwargs):
        write_json(output/'status.json',dict(stage=stage,**kwargs))
        print(stage,json.dumps(kwargs),flush=True)
    try:
        identity=dict(bank_fingerprint=bank.fingerprint,pipeline_recipe_sha256=json_sha(recipe))
        runs=[]
        for seed in SEEDS:
            status('TRAINING',seed=seed,completed_models=len(runs),total_models=3)
            runs.append(train_ppo(train,val,checkpoints[str(seed)],output/f'models/seed_{seed}',
                        seed=seed,protocol=protocol,config=training,identity=identity))
        selected={str(s):str(output/f'models/seed_{s}/best.pt') for s in SEEDS}
        for seed,run in zip(SEEDS,runs):
            if file_sha(selected[str(seed)])!=run['best_checkpoint_sha256']:
                raise ValueError('Selected PPO checkpoint changed before comparison')
        write_json(output/'selection.json',dict(selection_split='val',cost_weight=training['cost_weight'],
            checkpoints={s:dict(path=p,sha256=file_sha(p)) for s,p in selected.items()},best_updates=[r['best_update'] for r in runs]))
        status('COMPARING_VALIDATION')
        policies=[('front_only',0,AlwaysStopPolicy()),('coverage',0,CoveragePolicy())]
        for seed in SEEDS:
            policies.extend([('random',seed,None),('bc',seed,LearnedBCPolicy(checkpoints[str(seed)])),
                             ('ppo',seed,LearnedPPOPolicy(selected[str(seed)]))])
        records,rows=evaluate(val,protocol,policies,training['cost_weight'])
        with (output/'validation_episodes.jsonl').open('w',encoding='utf-8') as f:
            for record in records: f.write(json.dumps(record,allow_nan=False)+'\n')
        write_json(output/'validation_metrics.json',rows)
        decision=promotion([r for r in rows if r['method']=='ppo'],[r for r in rows if r['method']=='bc'],training['cost_weight'])
        aggregates=[]
        for method in ('front_only','coverage','random','bc','ppo'):
            subset=[r for r in rows if r['method']==method]
            aggregate={key:float(np.mean([r[key] for r in subset])) for key in
                ('accuracy','macro_f1','mean_views','mean_cost_normalized','utility')}
            aggregate.update(method=method,seeds=len(subset),wrong_policy_stop_count=sum(r['wrong_policy_stop_count'] for r in subset))
            aggregates.append(aggregate)
        _plots(output,rows,training['cost_weight'])
        if previews: _previews(output,val,records)
        summary=dict(state='COMPLETE',recipe_sha256=json_sha(recipe),training_runs=runs,metrics=aggregates,promotion=decision,
            validation_groups=len(val.groups),validation_instances=len({g['instance_id'] for g in val.groups}),
            final_comparison_episodes=len(records),test_evaluated=False,model_deployed=False,
            limitations=['Reused validation selects checkpoints and candidates; no independent generalization claim.',
                         'Random samples legal movements until shared gates stop; it does not proactively STOP.',
                         'Initial confidence stops remain fixed for all policies.'],source_hashes=source_hashes)
        write_json(output/'summary.json',summary)
        lines=['# PPO 单次试验结果','',f"PPO 晋升：{decision['retain']}；原因：{'; '.join(decision['reasons']) or '通过预注册标准'}",'',
               '验证集为重复开发数据；未评价测试集。','', '| 方法 | 准确率 | F1 | 观察数 | 归一化成本 | utility |','|---|---:|---:|---:|---:|---:|']
        for r in aggregates: lines.append(f"| {r['method']} | {r['accuracy']:.4%} | {r['macro_f1']:.4%} | {r['mean_views']:.3f} | {r['mean_cost_normalized']:.3f} | {r['utility']:.4f} |")
        (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        status('COMPLETE',ppo_promoted=decision['retain'])
        hashes={p.relative_to(output).as_posix():file_sha(p) for p in output.rglob('*') if p.is_file() and p.name!='complete.json'}
        write_json(output/'complete.json',dict(recipe_sha256=json_sha(recipe),artifacts_sha256=hashes))
        return summary
    except Exception as exc:
        status('FAILED',error=f'{type(exc).__name__}: {exc}')
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-root',type=Path,default=DEFAULT_V2)
    parser.add_argument('--bc-root',type=Path,default=DEFAULT_BC)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/ppo.yaml')
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if args.status:
        p=args.output_dir/'status.json'
        print(p.read_text(encoding='utf-8') if p.exists() else '{"stage":"NOT_STARTED"}')
        return
    import yaml
    config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    result=run_pipeline(args.v2_root,args.bc_root,args.output_dir,config)
    print(json.dumps(dict(state=result['state'],metrics=result['metrics'],promotion=result['promotion']),indent=2))


if __name__=='__main__': main()
