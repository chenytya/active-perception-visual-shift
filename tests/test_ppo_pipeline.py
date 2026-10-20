"""Utility selection and data/output guards for the single PPO pilot."""
import hashlib
import json

import pytest


def rows(accuracy=.9, cost=.5, f1=.9):
    return [dict(policy_seed=s,accuracy=accuracy,macro_f1=f1,mean_cost_normalized=cost,
                 mean_views=1.5,per_class=[{'class_name':c,'accuracy':accuracy} for c in
                     ('mug','bottle','can','bowl','camera','laptop')]) for s in (11,23,37)]


def test_promotion_requires_joint_gain_and_keeps_rejection_reasons():
    from scripts.run_ppo_pipeline import promotion
    old=rows()
    assert promotion(rows(cost=.1),old,.02)['retain']
    assert not promotion(rows(accuracy=.89,cost=0),old,.02)['retain']
    assert not promotion(rows(f1=.89,cost=.1),old,.02)['retain']
    new=rows(cost=.1)
    for r in new:
        r['per_class'][0]['accuracy']=.84
    assert not promotion(new,old,.02)['retain']


def test_promotion_requires_paired_seed_population():
    from scripts.run_ppo_pipeline import promotion
    new=rows(cost=.1)
    new[-1]['policy_seed']=99
    with pytest.raises(ValueError,match='seed'):
        promotion(new,rows(),.02)


def test_receipt_and_output_guards_preserve_source(tmp_path):
    from scripts.run_ppo_pipeline import verify_receipt,validate_output
    source=tmp_path/'source'
    source.mkdir()
    p=source/'data.txt'
    p.write_text('protected')
    receipt={'artifacts_sha256':{'data.txt':hashlib.sha256(p.read_bytes()).hexdigest()}}
    (source/'complete.json').write_text(json.dumps(receipt))
    verify_receipt(source)
    with pytest.raises(ValueError,match='separate'):
        validate_output(source/'new',[source])
    receipt['artifacts_sha256']={'../data.txt':'bad'}
    (source/'complete.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='artifact|path'):
        verify_receipt(source)
    assert p.read_text()=='protected'


def test_random_scene_seed_matches_existing_matched_baseline():
    from scripts.run_ppo_pipeline import random_scene_seed
    group=dict(instance_id='object',start_index=3,seed=42)
    expected=int.from_bytes(hashlib.sha256(b'11:object:3:42').digest()[:4],'little')
    assert random_scene_seed(11,group)==expected


def test_pipeline_completed_reuse_binds_runtime_and_source(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import scripts.run_ppo_pipeline as pipeline
    import policy.feature_bank as features
    import policy.train_bc as bc
    import policy.train_ppo as ppo
    from evaluation.stop_diagnostics import AlwaysStopPolicy
    from policy.pipeline import file_sha,json_sha
    source,bc_root,output=tmp_path/'v2',tmp_path/'bc',tmp_path/'output'
    (source/'oof_bank').mkdir(parents=True)
    (source/'experiment').mkdir()
    protocol=dict(stop_threshold=.7,cost_weight=.05,max_views=4)
    (source/'experiment/protocol.json').write_text(json.dumps(protocol))
    (source/'oof_bank/feature_bank_manifest.json').write_text('{}')
    recipe=dict(source_root=str(source.resolve()),bank_fingerprint='fixture',protocol=protocol,
        source_sha256={name:file_sha(source/name) for name in
            ('experiment/protocol.json','oof_bank/feature_bank_manifest.json')})
    bc_root.mkdir()
    (bc_root/'run_recipe.json').write_text(json.dumps(recipe))
    (bc_root/'summary.json').write_text(json.dumps(dict(config=dict(objective='entropy',cost_weight=0.,sampling='archive',min_stop_views=1),seeds=list(pipeline.SEEDS))))
    for seed in pipeline.SEEDS:
        p=bc_root/f'seeds/seed_{seed}/model/best.pt'
        p.parent.mkdir(parents=True);p.write_bytes(b'fixture')
    hashes={p.relative_to(bc_root).as_posix():file_sha(p) for p in bc_root.rglob('*') if p.is_file()}
    (bc_root/'complete.json').write_text(json.dumps(dict(recipe_sha256=json_sha(recipe),artifacts_sha256=hashes)))
    def bank(split,count):
        names=('mug','bottle','can','bowl','camera','laptop')
        perclass=count//6
        groups=[dict(group_id=f'{split}_{i}',instance_id=f'{split}_{i//(perclass//(6 if split=="train" else 2))}',
                     class_index=i//perclass,class_name=names[i//perclass],split=split,condition='iid_normal',start_index=i,seed=42) for i in range(count)]
        probs=np.repeat(np.eye(6)[[g['class_index'] for g in groups]][:,None,:],6,axis=1)
        return SimpleNamespace(groups=groups,probabilities=probs,embeddings=np.zeros((count,6,512),np.float32),positions=np.zeros((count,6,3)),radii=np.ones(count),fingerprint='fixture')
    banks={'train':bank('train',720),'val':bank('val',120)}
    monkeypatch.setattr(features,'load_feature_bank',lambda _:SimpleNamespace(fingerprint='fixture',for_split=lambda s:banks[s]))
    calls=[]
    def fit(*args,**kwargs):
        dest=args[3];dest.mkdir(parents=True)
        (dest/'best.pt').write_bytes(b'fixture PPO')
        calls.append(kwargs['seed'])
        return dict(best_update=0,best_checkpoint_sha256=file_sha(dest/'best.pt'))
    monkeypatch.setattr(ppo,'train_ppo',fit)
    monkeypatch.setattr(ppo,'LearnedPPOPolicy',lambda _:AlwaysStopPolicy())
    monkeypatch.setattr(bc,'LearnedBCPolicy',lambda _:AlwaysStopPolicy())
    monkeypatch.setattr(pipeline,'_plots',lambda *a:None)
    result=pipeline.run_pipeline(source,bc_root,output,{'updates':1},previews=False)
    assert result['final_comparison_episodes']==1320 and result['test_evaluated'] is False
    before={str(p):(p.stat().st_mtime_ns,file_sha(p)) for p in output.rglob('*') if p.is_file()}
    assert pipeline.run_pipeline(source,bc_root,output,{'updates':1},previews=False)==result
    assert before=={str(p):(p.stat().st_mtime_ns,file_sha(p)) for p in output.rglob('*') if p.is_file()}
    original_runtime=pipeline.runtime_identity()
    monkeypatch.setattr(pipeline,'runtime_identity',lambda:original_runtime|{'torch':'changed'})
    with pytest.raises(ValueError,match='recipe'):
        pipeline.run_pipeline(source,bc_root,output,{'updates':1},previews=False)
    monkeypatch.setattr(pipeline,'runtime_identity',lambda:original_runtime)
    (source/'experiment/protocol.json').write_text(json.dumps(protocol|{'max_views':2}))
    with pytest.raises(ValueError,match='source'):
        pipeline.run_pipeline(source,bc_root,output,{'updates':1},previews=False)
    assert calls==list(pipeline.SEEDS)
