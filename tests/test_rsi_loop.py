"""Frozen candidate gates and bounded controller lifecycle without real fitting."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


CLASSES = ('mug', 'bottle', 'can', 'bowl', 'camera', 'laptop')
BASE_CONFIG = dict(objective='entropy', cost_weight=.05, sampling='archive', min_stop_views=1)


def summary(accuracies=(.75, .75, .75), *, views=1.5, cost=.5, f1=.75):
    rows = []
    for seed, accuracy in zip((11, 23, 37), accuracies):
        rows.append(dict(seed=seed, accuracy=accuracy, macro_f1=f1, mean_views=views,
                         mean_cost_normalized=cost, wrong_policy_stop_count=5, episodes=120,
                         per_class={c: accuracy for c in CLASSES},
                         per_instance={f'{c}_{i}': accuracy for c in CLASSES for i in (0, 1)}, optimizer_updates=27))
    return dict(schema_version=1, state='COMPLETE', config=BASE_CONFIG.copy(), seeds=[11, 23, 37],
                train_states=6668, val_states=787, per_seed=rows,
                aggregate={k + '_mean': float(np.mean([r[k] for r in rows])) for k in
                           ('accuracy', 'macro_f1', 'mean_views', 'mean_cost_normalized', 'wrong_policy_stop_count', 'episodes')},
                checkpoint_paths={str(s): '/placeholder/model' for s in (11, 23, 37)},
                episode_paths={str(s): '/placeholder/episodes' for s in (11, 23, 37)},
                test_evaluated=False, checks=dict(named_actions=True, max4=True, stop_no_image=True, no_test=True))


def test_retention_requires_every_gate_and_reports_paired_deltas():
    from policy.rsi_loop import compare_summaries
    old, new = summary(), summary((.775, .775, .75 - 1/120), views=1.75, cost=1., f1=.75)
    decision = compare_summaries(old, new)
    assert decision['retain'] is True
    assert decision['paired_seed_deltas'][2]['accuracy'] == pytest.approx(-1/120)
    assert decision['deltas']['accuracy'] == pytest.approx(.0138888888888889)
    assert decision['reasons'] == []


@pytest.mark.parametrize('kind', ['small_gain', 'one_seed_only', 'single_seed_drop', 'f1', 'class', 'views', 'cost'])
def test_retention_rejects_each_independent_constraint(kind):
    from policy.rsi_loop import compare_summaries
    old, new = summary(), summary((.775, .775, .775), f1=.78)
    if kind == 'small_gain':
        new = summary((.758, .758, .758), f1=.78)
    elif kind == 'one_seed_only':
        new = summary((.8, .75, .75), f1=.78)
    elif kind == 'single_seed_drop':
        new = summary((.8, .8, .7333333333333333), f1=.78)
    elif kind == 'f1':
        new = summary((.775, .775, .775), f1=.74)
    elif kind == 'class':
        for r in new['per_seed']:
            r['per_class']['mug'] = .69
    elif kind == 'views':
        new = summary((.775, .775, .775), views=1.751, f1=.78)
    else:
        new = summary((.775, .775, .775), cost=1.001, f1=.78)
    result = compare_summaries(old, new)
    assert result['retain'] is False
    assert result['reasons']


@pytest.mark.parametrize('kind', ['seed', 'duplicate_seed', 'class', 'instance', 'nan', 'aggregate', 'test', 'check'])
def test_comparison_rejects_incomparable_or_invalid_summaries(kind):
    from policy.rsi_loop import compare_summaries
    old, new = summary(), summary((.775, .775, .775))
    if kind == 'seed':
        new['seeds'] = [11, 23]
    elif kind == 'duplicate_seed':
        new['per_seed'][2]['seed'] = 11
    elif kind == 'class':
        del new['per_seed'][1]['per_class']['can']
    elif kind == 'instance':
        new['per_seed'][2]['per_instance']['other'] = new['per_seed'][2]['per_instance'].pop('can_0')
    elif kind == 'nan':
        new['per_seed'][1]['mean_cost_normalized'] = float('nan')
    elif kind == 'aggregate':
        new['aggregate']['accuracy_mean'] = .99
    elif kind == 'test':
        new['test_evaluated'] = True
    else:
        new['checks']['max4'] = False
    with pytest.raises(ValueError):
        compare_summaries(old, new)


def input_tree(root):
    root.mkdir()
    (root / 'oof_bank').mkdir()
    (root / 'experiment').mkdir()
    groups = [dict(group_id=f'{c}_{i}_{start}', instance_id=f'{c}_{i}', class_index=k,
                   class_name=c, split='val', condition='iid_normal', start_index=start, seed=99)
              for k, c in enumerate(CLASSES) for i in (0, 1) for start in range(10)]
    for relative, value in [('oof_bank/groups.json', groups), ('oof_bank/feature_bank_manifest.json', {}),
                             ('experiment/protocol.json', dict(stop_threshold=.7, max_views=4, cost_weight=.05)),
                             ('experiment/selection_frozen.json', {}), ('experiment/pipeline_recipe.json', {})]:
        (root / relative).write_text(json.dumps(value))
    for name in ('train_demonstrations.npz', 'val_demonstrations.npz'):
        (root / 'experiment' / name).write_bytes(b'test fixture archive; never used for fitting')
    artifacts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / 'experiment').iterdir()}
    (root / 'experiment/complete.json').write_text(json.dumps(dict(artifacts_sha256=artifacts)))
    return groups


def fake_worker_factory(groups, scores, calls):
    """Write complete, real JSONL episodes and checksums; never fit a network."""
    def run(v2_root, candidate_dir, config):
        from policy.rsi_loop import _json_sha, _source_hashes, _input_hashes, _runtime_versions
        root = Path(candidate_dir)
        if (root / 'complete.json').exists():
            return json.loads((root / 'summary.json').read_text())
        calls.append((root.name, config.copy()))
        root.mkdir(parents=True, exist_ok=True)
        per_seed, checkpoint_paths, episode_paths = [], {}, {}
        # First N scenes of each 20-scene class are correct: macro F1 follows accuracy.
        n_correct = scores.get(root.name, 15)
        for seed in (11, 23, 37):
            records = []
            for n, g in enumerate(groups):
                correct = n % 20 < n_correct
                prediction = g['class_index'] if correct else (g['class_index'] + 1) % 6
                probabilities = [.02] * 6
                probabilities[prediction] = .9
                records.append(dict(g, method='full', policy_seed=seed, prediction=prediction,
                                    confidence=.9, initial_uncertainty=.48, final_uncertainty=.48,
                                    unresolved=False, termination_reason='confidence_threshold', num_views=1,
                                    total_cost_m=0., total_cost_normalized=0.,
                                    trace=[dict(view_id='FRONT', probabilities=probabilities, prediction=prediction,
                                                confidence=.9, uncertainty=.48, action=None,
                                                movement_cost_m=0., movement_cost_normalized=0.)]))
            episode_path = root / f'episodes_{seed}.jsonl'
            episode_path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            checkpoint = root / f'model_{seed}.pt'
            checkpoint.write_bytes(b'fake test checkpoint')
            checkpoint_paths[str(seed)] = str(checkpoint.resolve())
            episode_paths[str(seed)] = str(episode_path.resolve())
            accuracy = n_correct / 20
            per_seed.append(dict(seed=seed, accuracy=accuracy, macro_f1=accuracy, mean_views=1.,
                                 mean_cost_normalized=0., wrong_policy_stop_count=0, episodes=120,
                                 normalization_sha256=dict(mean='a' * 64, std='b' * 64), normalization_changed=False,
                                 per_class={c: accuracy for c in CLASSES},
                                 per_instance={g['instance_id']: sum(r['prediction']==r['class_index'] for r in records
                                     if r['instance_id']==g['instance_id']) / 10 for g in groups}, optimizer_updates=27))
        result = summary()
        result.update(config=config.copy(), per_seed=per_seed, checkpoint_paths=checkpoint_paths, episode_paths=episode_paths)
        result['aggregate'] = {k + '_mean': float(np.mean([r[k] for r in per_seed])) for k in
                               ('accuracy', 'macro_f1', 'mean_views', 'mean_cost_normalized', 'wrong_policy_stop_count', 'episodes')}
        inputs = _input_hashes(Path(v2_root))
        source_names = ('experiment/train_demonstrations.npz', 'experiment/val_demonstrations.npz',
                        'experiment/protocol.json', 'experiment/pipeline_recipe.json',
                        'experiment/complete.json', 'oof_bank/feature_bank_manifest.json')
        recipe = dict(schema_version=1, config=config.copy(), source_root=str(Path(v2_root).resolve()),
                      source_sha256={name: inputs[name] for name in source_names}, code_sha256=_source_hashes(),
                      seeds=[11, 23, 37], registered_budget=dict(epochs=1, train_states=6668, val_states=787,
                                                              batch_size=256, optimizer_updates_per_seed=27))
        recipe.update({k: _runtime_versions()[k] for k in ('torch_version', 'numpy_version')})
        (root / 'run_recipe.json').write_text(json.dumps(recipe))
        (root / 'summary.json').write_text(json.dumps(result))
        receipt = dict(schema_version=1, recipe_sha256=_json_sha(recipe), artifacts_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()})
        (root / 'complete.json').write_text(json.dumps(receipt))
        return result
    return run


@pytest.fixture
def setup_loop(tmp_path, monkeypatch):
    import policy.rsi_loop as module
    source, output = tmp_path / 'v2', tmp_path / 'loop'
    groups = input_tree(source)
    calls, scores = [], {}
    monkeypatch.setattr(module, '_source_hashes', lambda: {'frozen_source': 'abc'})
    monkeypatch.setattr(module, '_run_experiment', fake_worker_factory(groups, scores, calls))
    return module, source, output, calls, scores


def test_three_rounds_keep_each_round_start_fixed_and_stop_at_bound(setup_loop):
    module, source, output, calls, scores = setup_loop
    scores.update(baseline=15, round1_cost0=16, round1_true_probability=17, round2_min_stop_views2=18,
                  round3_instance_balanced=19)
    first = module.run_next_round(source, output)
    assert first['stage'] == 'READY' and first['next_round'] == 2
    assert first['incumbent']['candidate_id'] == 'round1_true_probability'
    ledger = json.loads((output / 'rounds/round_1.json').read_text())
    assert {x['comparison_incumbent'] for x in ledger['candidates']} == {'baseline'}
    second = module.run_next_round(source, output)
    assert second['incumbent']['config']['min_stop_views'] == 2
    final = module.run_next_round(source, output)
    assert final['stage'] == 'COMPLETE' and final['stop_reason'] == 'maximum_rounds'
    assert final['completed_rounds'] == [1, 2, 3]
    assert final['incumbent']['config']['sampling'] == 'instance_balanced'
    assert len(calls) == 5
    assert module.run_next_round(source, output) == final and len(calls) == 5


def test_two_no_improvement_rounds_stop_without_round_three(setup_loop):
    module, source, output, calls, scores = setup_loop
    first = module.run_next_round(source, output)
    assert first['no_improvement_rounds'] == 1
    final = module.run_next_round(source, output)
    assert final['stage'] == 'COMPLETE' and final['stop_reason'] == 'two_rounds_without_improvement'
    assert final['completed_rounds'] == [1, 2]
    assert len(calls) == 4 and final['incumbent']['candidate_id'] == 'baseline'


def test_pause_prevents_work_and_removal_resumes(setup_loop):
    module, source, output, calls, scores = setup_loop
    output.mkdir()
    (output / 'PAUSE').touch()
    state = module.run_next_round(source, output)
    assert state['stage'] == 'PAUSED' and calls == []
    (output / 'PAUSE').unlink()
    assert module.run_next_round(source, output)['completed_rounds'] == [1]


def test_failure_preserves_evidence_and_never_automatically_retries(setup_loop, monkeypatch):
    module, source, output, calls, scores = setup_loop
    original = module._run_experiment
    def broken(v2, directory, config):
        if Path(directory).name == 'round1_cost0':
            Path(directory).mkdir(parents=True)
            (Path(directory) / 'failure_evidence.txt').write_text('interrupted candidate')
            raise RuntimeError('training failed')
        return original(v2, directory, config)
    monkeypatch.setattr(module, '_run_experiment', broken)
    state = module.run_next_round(source, output)
    assert state['stage'] == 'FAILED' and 'training failed' in state['error']['message']
    monkeypatch.setattr(module, '_run_experiment', original)
    assert module.run_next_round(source, output) == state
    assert (output / 'candidates/round1_cost0/failure_evidence.txt').read_text() == 'interrupted candidate'
    assert len(calls) == 1


@pytest.mark.parametrize('change', ['source', 'receipt', 'runtime', 'input'])
def test_changed_source_or_corrupt_candidate_cannot_be_reused(setup_loop, monkeypatch, change):
    module, source, output, calls, scores = setup_loop
    module.run_next_round(source, output)
    if change == 'source':
        monkeypatch.setattr(module, '_source_hashes', lambda: {'frozen_source': 'changed'})
    elif change == 'runtime':
        runtime = module._runtime_versions() | {'torch_version': 'different'}
        monkeypatch.setattr(module, '_runtime_versions', lambda: runtime)
    elif change == 'input':
        (source / 'experiment/train_demonstrations.npz').write_bytes(b'replaced training states')
    else:
        (output / 'candidates/baseline/model_11.pt').write_bytes(b'corrupted')
    state = module.run_next_round(source, output)
    assert state['stage'] == 'FAILED'
    assert len(calls) == 3


def test_running_state_recovers_under_reacquired_lock_without_refitting_complete_candidates(setup_loop):
    module, source, output, calls, scores = setup_loop
    state = module.run_next_round(source, output)
    # Simulate death after the round ledger was committed but before state advancement.
    state.update(stage='RUNNING', next_round=1, completed_rounds=[], no_improvement_rounds=0)
    (output / 'loop_state.json').write_text(json.dumps(state))
    again = module.run_next_round(source, output)
    assert again['completed_rounds'] == [1] and len(calls) == 3


def test_recovery_uses_round_history_and_not_an_uncommitted_incumbent(setup_loop):
    module, source, output, calls, scores = setup_loop
    scores.update(round1_cost0=16, round1_true_probability=17)
    state = module.run_next_round(source, output)
    state.update(stage='RUNNING', next_round=1, completed_rounds=[], no_improvement_rounds=0)
    (output / 'loop_state.json').write_text(json.dumps(state))
    recovered = module.run_next_round(source, output)
    assert recovered['stage'] == 'READY' and recovered['incumbent']['candidate_id'] == 'round1_true_probability'
    assert len(calls) == 3


def test_inputs_and_ledger_are_checked_before_next_round(setup_loop):
    module, source, output, calls, scores = setup_loop
    module.run_next_round(source, output)
    ledger = output / 'rounds/round_1.json'
    data = json.loads(ledger.read_text())
    data['selected_candidate'] = 'invented'
    ledger.write_text(json.dumps(data))
    assert module.run_next_round(source, output)['stage'] == 'FAILED'
    assert len(calls) == 3


def test_same_round_ties_use_frozen_order_not_finish_order(setup_loop):
    module, source, output, calls, scores = setup_loop
    scores.update(round1_cost0=16, round1_true_probability=16)
    assert module.run_next_round(source, output)['incumbent']['candidate_id'] == 'round1_cost0'


def test_cross_process_lock_reports_busy_and_releases_after_process_death(tmp_path):
    from policy.rsi_loop import LoopLock, run_next_round
    output = tmp_path / 'loop'
    output.mkdir()
    code = 'import sys; from pathlib import Path; from policy.rsi_loop import LoopLock; lock=LoopLock(Path(sys.argv[1])); print(lock.acquire(),flush=True); sys.stdin.readline()'
    # Windows venv python.exe is a launcher: terminate the actual interpreter,
    # not a launcher whose child legitimately continues holding the OS lock.
    process = subprocess.Popen([getattr(sys, '_base_executable', sys.executable), '-c', code, str(output)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == 'True'
        # The owner can die during initial recipe creation. Its monitor file
        # must not make a concurrent invocation reject the owned directory.
        (output / 'active_run.json').write_text('{}')
        assert run_next_round(tmp_path / 'source', output)['stage'] == 'BUSY'
        process.terminate()
        process.wait(timeout=10)
        lock = LoopLock(output)
        assert lock.acquire()
        lock.release()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def test_unknown_output_and_input_overlap_are_rejected_before_work(tmp_path):
    from policy.rsi_loop import run_next_round
    source = tmp_path / 'v2'
    with pytest.raises(ValueError, match='separate'):
        run_next_round(source, source / 'loop')
    output = tmp_path / 'unknown'
    output.mkdir()
    (output / 'unrelated.txt').write_text('preserve')
    with pytest.raises(ValueError, match='Unknown'):
        run_next_round(source, output)
    assert (output / 'unrelated.txt').read_text() == 'preserve'


@pytest.mark.parametrize('tamper', ['hash_path', 'missing_code_binding', 'false_metrics', 'missing_artifact',
                                  'changed_truth', 'normalization', 'changed_source_binding'])
def test_self_consistent_but_invalid_candidate_is_rejected(setup_loop, monkeypatch, tamper):
    module, source, output, calls, scores = setup_loop
    original = module._run_experiment
    def corrupt(v2, directory, config):
        value = original(v2, directory, config)
        directory = Path(directory)
        if directory.name != 'round1_cost0':
            return value
        worker_recipe = json.loads((directory / 'run_recipe.json').read_text())
        if tamper == 'missing_code_binding':
            worker_recipe.pop('code_sha256')
        elif tamper == 'changed_source_binding':
            worker_recipe['source_sha256']['experiment/protocol.json'] = 'f' * 64
        elif tamper == 'false_metrics':
            for row in value['per_seed']:
                row['accuracy'] = .99
            value['aggregate']['accuracy_mean'] = .99
        elif tamper == 'normalization':
            value['per_seed'][0]['normalization_sha256']['mean'] = 'c' * 64
        elif tamper == 'changed_truth':
            path = directory / 'episodes_11.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines()]
            records[0]['instance_id'] = 'other_instance'
            path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        (directory / 'run_recipe.json').write_text(json.dumps(worker_recipe))
        (directory / 'summary.json').write_text(json.dumps(value))
        artifacts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()
                     if p.is_file() and p.name != 'complete.json'}
        if tamper == 'hash_path':
            artifacts['../outside.txt'] = 'f' * 64
        elif tamper == 'missing_artifact':
            artifacts.pop('model_11.pt')
        (directory / 'complete.json').write_text(json.dumps(dict(schema_version=1,
            recipe_sha256=module._json_sha(worker_recipe), artifacts_sha256=artifacts)))
        return value
    monkeypatch.setattr(module, '_run_experiment', corrupt)
    result = module.run_next_round(source, output)
    assert result['stage'] == 'FAILED'
    assert result['incumbent']['candidate_id'] == 'baseline'
