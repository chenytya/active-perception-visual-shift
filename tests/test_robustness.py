import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.robustness import (EXPECTED_EPISODES, METHOD_SEEDS, _aggregate, _check_population,
                                  _freeze_selection, _verify_receipt, random_scene_seed)
from evaluation.bc_report import paired_shift_drops


def test_registered_population_and_random_pairing():
    assert len(METHOD_SEEDS) == 22
    assert len(set(METHOD_SEEDS)) == 22
    assert ('fixed_sequence', 0) in METHOD_SEEDS and ('coverage', 0) in METHOD_SEEDS
    assert EXPECTED_EPISODES == dict(val=2640, test=7920)
    a = dict(instance_id='a', start_index=2, seed=3, condition='iid_normal')
    assert random_scene_seed(11, a) == random_scene_seed(11, a | {'condition': 'low_light'})
    assert random_scene_seed(11, a) != random_scene_seed(23, a)


def test_receipt_rejects_mutation_and_escape(tmp_path):
    from policy.pipeline import file_sha
    (tmp_path / 'model').write_text('one')
    receipt = dict(artifacts_sha256={'model': file_sha(tmp_path / 'model')})
    (tmp_path / 'complete.json').write_text(json.dumps(receipt))
    assert _verify_receipt(tmp_path) == receipt
    (tmp_path / 'model').write_text('two')
    with pytest.raises(ValueError, match='checksum'):
        _verify_receipt(tmp_path)
    receipt['artifacts_sha256'] = {'../escape': 'x'}
    (tmp_path / 'complete.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        _verify_receipt(tmp_path)


def test_freeze_is_immutable_and_required_before_replay(tmp_path):
    frozen = dict(models={'bc': 'hash'}, protocol={'max_views': 4})
    _freeze_selection(tmp_path, frozen)
    _freeze_selection(tmp_path, frozen)
    with pytest.raises(ValueError, match='selection'):
        _freeze_selection(tmp_path, frozen | {'models': {}})
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'episodes.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='freeze'):
        _freeze_selection(other, frozen)


def test_resume_rejects_corrupt_committed_prefix_without_truncation(tmp_path):
    import hashlib
    from evaluation.robustness import _resume_journal
    row=dict(split='val',method='front_only',policy_seed=0,group_id='one')
    prefix=(json.dumps(row)+'\n').encode()
    journal=tmp_path / 'episodes.jsonl'
    journal.write_bytes(prefix+b'{incomplete crash tail')
    progress=tmp_path / 'progress.json'
    progress.write_text(json.dumps(dict(recipe_sha256='recipe',episodes_completed=1,
                                        episodes_sha256=hashlib.sha256(prefix).hexdigest())))
    changed=journal.read_bytes().replace(b'one',b'two')
    journal.write_bytes(changed)
    with pytest.raises(ValueError,match='prefix checksum'):
        _resume_journal(journal,progress,'recipe',[('val','front_only',0,'one')])
    assert journal.read_bytes()==changed
    assert not (tmp_path / 'interrupted_journal_tails').exists()


def test_pair_drop_and_sample_sd_are_hand_calculated():
    rows = [dict(method='random', policy_seed=s, split='test', condition='iid_normal',
                 episodes=2, accuracy=a, utility=a) for s, a in [(11, 0.), (23, .5), (37, 1.)]]
    result = _aggregate(rows)[0]
    assert result['accuracy_mean'] == .5
    assert result['accuracy_std'] == .5
    records = [dict(method='random', policy_seed=11, split='test', instance_id='a',
                    start_index=0, seed=2, class_index=0, condition=c, prediction=p, num_views=v)
               for c, p, v in [('iid_normal', 0, 1), ('low_light', 1, 3), ('partial_occlusion', 0, 2)]]
    drops = paired_shift_drops(records)
    assert drops[0]['accuracy_drop'] == 1
    assert drops[0]['change_in_mean_views'] == 2


def test_metrics_cost_and_wrong_initial_confidence_are_hand_calculated():
    from evaluation.robustness import _metrics
    records=[]
    for condition in ('iid_normal','low_light','partial_occlusion'):
        for i in range(6):
            correct=i % 2 == 0
            prediction=i if correct else (i+1)%6
            probabilities=[.01]*6
            probabilities[prediction]=.95
            records.append(dict(method='front_only',policy_seed=0,split='test',condition=condition,
                group_id=f'{condition}_{i}',instance_id=str(i),start_index=0,seed=1,class_index=i,
                class_name=str(i),prediction=prediction,num_views=1,total_cost_m=2.,total_cost_normalized=1.,
                initial_uncertainty=.3,final_uncertainty=.3,unresolved=False,
                termination_reason='confidence_threshold',trace=[dict(probabilities=probabilities,
                prediction=prediction,uncertainty=.3)]))
    result=_metrics(records,.7)
    row=result['per_seed_metrics'][0]
    assert row['accuracy']==.5
    assert row['utility']==.48
    assert row['wrong_initial_confidence_count']==3
    assert row['false_confident_rate']==.5
    assert row['mean_information_gain_per_move'] is None


def test_population_rejects_missing_conditions_and_leakage():
    with pytest.raises(ValueError, match='population'):
        _check_population(SimpleNamespace(groups=[]))


def test_all_class_instance_conditions_and_source_leakage(monkeypatch):
    import evaluation.robustness as module
    groups=[]
    for split,instances,starts in [('train',6,20),('val',2,10),('test',2,10)]:
        for cls in module.CLASS_NAMES:
            for i in range(instances):
                iid=f'{split}_{cls}_{i}'
                for start in range(starts):
                    for condition in module.CONDITIONS if split=='test' else ('iid_normal',):
                        groups.append(dict(split=split,class_name=cls,instance_id=iid,start_index=start,
                                           condition=condition,seed=1,source_uid=iid,
                                           source_sha256=iid,geometry_sha256=iid))
    bank=SimpleNamespace(groups=groups,for_split=lambda s:SimpleNamespace(groups=[g for g in groups if g['split']==s]))
    monkeypatch.setattr(module,'_check_pairs',lambda bank:None)
    _check_population(bank)
    groups[-1]['condition']='iid_normal'
    with pytest.raises(ValueError,match='Condition'):
        _check_population(bank)
    groups[-1]['condition']='partial_occlusion'
    groups[-1]['geometry_sha256']=groups[0]['geometry_sha256']
    with pytest.raises(ValueError,match='leakage'):
        _check_population(bank)


@pytest.mark.parametrize('crash_at',[None,30,150])
def test_full_replay_freezes_before_test_and_trains_only_train_val(tmp_path, monkeypatch, crash_at):
    import evaluation.robustness as module
    from policy.pipeline import file_sha, write_json
    v2, bc, ppo, out = [tmp_path / name for name in ('v2', 'bc', 'ppo', 'out')]
    bc.mkdir()
    groups = {split: [dict(group_id=f'{split}_{i}', split=split, instance_id='a', start_index=i, seed=1)
                       for i in range(count)] for split,count in [('train',720),('val',120),('test',360)]}
    bank = SimpleNamespace(fingerprint='bank', for_split=lambda s: SimpleNamespace(groups=groups[s]))
    models = {}
    for method in ('bc_full','ppo'):
        for seed in (11,23,37):
            path = bc / f'{method}_{seed}.pt'
            path.write_text('model')
            models[method,seed] = path
            if method == 'bc_full':
                target = bc / f'seeds/seed_{seed}/model'
                target.mkdir(parents=True)
                write_json(target / 'summary.json', dict(best_checkpoint_sha256=file_sha(path)))
    ppo_selection = dict(best_updates=[50, 5, 40], training_updates=50, training=dict(updates=50))
    monkeypatch.setattr(module, '_sources', lambda *args: (bank, module.EpisodeProtocol(.7),models,{},ppo_selection))
    class Archive(dict):
        @property
        def files(self): return list(self)
        def __enter__(self): return self
        def __exit__(self,*args): pass
    def load(path, **kwargs):
        split = 'train' if 'train_' in str(path) else 'val'
        n = 6668 if split == 'train' else 787
        return Archive(actions=np.zeros(n,dtype=int),embedding=np.zeros((n,512),dtype=np.float32),
                       group_indices=np.zeros(n,dtype=int), split=np.asarray([split]))
    monkeypatch.setattr(module.np,'load',load)
    calls = []
    def train(train,val,path,*,variant,seed,config,identity):
        assert train['split'][0] == 'train' and val['split'][0] == 'val'
        assert config['epochs'] == 1 and config['batch_size'] == 256
        path.mkdir(parents=True,exist_ok=True)
        (path / 'best.pt').write_text('model')
        calls.append((variant,seed))
        return dict(best_checkpoint_sha256=file_sha(path / 'best.pt'))
    monkeypatch.setattr(module,'train_bc',train)
    def checkpoint(path,**kwargs):
        if 'bc_full_' in str(path):
            variant,seed='full',int(path.stem.split('_')[-1])
        else:
            variant,seed=path.parent.parent.name,int(path.parent.name.split('_')[-1])
        return dict(seed=seed,variant=variant,epoch=1,embedding_mean=module.torch.zeros(512),
                    embedding_std=module.torch.full((512,),.0001))
    monkeypatch.setattr(module.torch,'load',checkpoint)
    for name in ('LearnedBCPolicy','LearnedPPOPolicy','OraclePolicy'):
        monkeypatch.setattr(module,name,lambda *args: object())
    monkeypatch.setattr(module,'OfflineEpisode',lambda bank,i,protocol: bank.groups[i])
    replay_calls=0
    def replay(group,policy,**kwargs):
        nonlocal replay_calls
        replay_calls+=1
        assert (out / 'selection_frozen.json').exists()
        assert kwargs['oracle_diagnostics']
        if replay_calls==crash_at:
            raise RuntimeError('injected mid-method crash')
        return group.copy()
    monkeypatch.setattr(module,'run_episode',replay)
    monkeypatch.setattr(module,'_metrics',lambda *args: {})
    monkeypatch.setattr(module,'CODE_DEPENDENCIES',())
    source_before={str(p):file_sha(p) for p in bc.rglob('*') if p.is_file()}
    if crash_at is not None:
        with pytest.raises(RuntimeError,match='injected'):
            module.run_robustness(v2,bc,ppo,out)
        freeze_before=file_sha(out / 'selection_frozen.json')
        assert _read_progress_count(out)==(0 if crash_at==30 else 120)
        if crash_at==30:
            (out / 'progress.json').unlink()  # Legacy first-method interruption.
    result=module.run_robustness(v2,bc,ppo,out)
    assert len(calls)==(9 if crash_at is None else 18)
    if crash_at is not None:
        assert file_sha(out / 'selection_frozen.json')==freeze_before
        assert list((out / 'interrupted_journal_tails').glob('*.jsonl'))
    assert {str(p):file_sha(p) for p in bc.rglob('*') if p.is_file()}==source_before
    assert result['episodes']==10560
    records=[json.loads(line) for line in (out / 'episodes.jsonl').read_text().splitlines()]
    assert Counter(r['split'] for r in records)=={'val':2640,'test':7920}
    assert len({(r['method'],r['policy_seed'],r['split'],r['group_id']) for r in records})==10560
    assert sum(r['method']=='fixed_sequence' for r in records)==480
    frozen=json.loads((out / 'selection_frozen.json').read_text())
    assert frozen['ppo_best_updates']==[50,5,40] and frozen['ppo_training_updates']==50
    (out / 'post_report.md').write_text('external report')
    assert module.run_robustness(v2,bc,ppo,out)['episodes']==10560


def _read_progress_count(output):
    return json.loads((output / 'progress.json').read_text())['episodes_completed']
