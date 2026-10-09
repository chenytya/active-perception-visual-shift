"""STOP attribution and privileged one-step checks use the real replay engine."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from policy.actions import Action
from policy.offline import EpisodeProtocol, OfflineEpisode, run_episode


def bank(probabilities=None, *, label=0, split='val'):
    probs = np.tile([.2, .8, 0, 0, 0, 0], (1, 6, 1)).astype('float32')
    if probabilities is not None:
        probs[0] = probabilities
    group = dict(group_id='scene', instance_id='object', class_index=label,
                 class_name=('mug', 'bottle', 'can', 'bowl', 'camera', 'laptop')[label],
                 split=split, condition='iid_normal', start_index=0, seed=99)
    return SimpleNamespace(groups=[group], probabilities=probs,
                           embeddings=np.zeros((1, 6, 512), dtype='float32'),
                           positions=np.arange(18, dtype='float32').reshape(1, 6, 3),
                           radii=np.ones(1, dtype='float32'))


class LeftThenStop:
    def select(self, state):
        return Action.LEFT if int(state.history_mask.sum()) == 1 else Action.STOP


class MovementPolicy:
    def select(self, state):
        from policy.actions import ACTIONS
        return next(a for a, legal in zip(ACTIONS, state.legal_action_mask) if legal)


def test_initial_confident_error_is_automatic_not_policy_stop():
    from evaluation.stop_diagnostics import AlwaysStopPolicy, termination_bucket
    source = bank(np.tile([.1, .9, 0, 0, 0, 0], (6, 1)))
    protocol = EpisodeProtocol(.4)
    record = run_episode(OfflineEpisode(source, 0, protocol), AlwaysStopPolicy())
    assert termination_bucket(record, protocol) == 'initial_automatic_confidence'
    assert record['num_views'] == 1
    assert record['trace'][0]['action'] is None
    assert record['prediction'] != record['class_index']


def test_fourth_observation_budget_precedes_confidence_gate():
    from evaluation.stop_diagnostics import termination_bucket
    probabilities = np.tile([.5, .5, 0, 0, 0, 0], (6, 1))
    probabilities[3] = [1, 0, 0, 0, 0, 0]
    source = bank(probabilities)
    protocol = EpisodeProtocol(.67)
    record = run_episode(OfflineEpisode(source, 0, protocol), MovementPolicy())
    assert record['final_uncertainty'] < protocol.stop_threshold
    assert record['num_views'] == 4
    assert termination_bucket(record, protocol) == 'budget_exhausted'


def test_policy_stop_and_later_confidence_are_separate_buckets():
    from evaluation.stop_diagnostics import termination_bucket
    source, protocol = bank(), EpisodeProtocol(.1)
    record = run_episode(OfflineEpisode(source, 0, protocol), LeftThenStop())
    assert termination_bucket(record, protocol) == 'policy_stop'
    assert record['num_views'] == 2
    source.probabilities[0, 1] = [0, 1, 0, 0, 0, 0]
    protocol = EpisodeProtocol(.4)
    record = run_episode(OfflineEpisode(source, 0, protocol), LeftThenStop())
    assert termination_bucket(record, protocol) == 'later_automatic_confidence'


def test_counterfactual_can_fix_confident_wrong_start_without_meeting_threshold():
    from evaluation.stop_diagnostics import AlwaysStopPolicy, counterfactual_next_views
    probabilities = np.tile([.1, .9, 0, 0, 0, 0], (6, 1))
    probabilities[1] = [1, 0, 0, 0, 0, 0]
    source, protocol = bank(probabilities), EpisodeProtocol(.4)
    record = run_episode(OfflineEpisode(source, 0, protocol), AlwaysStopPolicy())
    result = counterfactual_next_views(source, 0, record, protocol)
    assert result['candidate_count'] == 5
    assert result['any_correct'] is True
    assert result['any_correct_and_resolved'] is False
    assert result['correct_actions'] == ['LEFT']
    assert record['num_views'] == 1  # Diagnostics must not add a deployed observation.


def test_counterfactual_uses_all_prior_views_and_excludes_visited_views():
    from evaluation.stop_diagnostics import counterfactual_next_views
    source, protocol = bank(), EpisodeProtocol(.1)
    source.probabilities[0, 2] = [1, 0, 0, 0, 0, 0]
    source.probabilities[0, 5] = [0, 1, 0, 0, 0, 0]
    record = run_episode(OfflineEpisode(source, 0, protocol), LeftThenStop())
    result = counterfactual_next_views(source, 0, record, protocol)
    candidates = {c['action']: c for c in result['candidates']}
    assert set(candidates) == {'RIGHT', 'TOP', 'BACK', 'CLOSER'}
    # (0.2 + 0.2 + 1.0) / 3 remains wrong; averaging the fused 0.2 and 1.0 would incorrectly fix it.
    assert candidates['RIGHT']['probabilities'][0] == pytest.approx(1.4 / 3)
    assert result['any_correct'] is False
    assert result['wrong_more_confident_count'] == 1
    assert candidates['CLOSER']['confidence'] == pytest.approx(2.6 / 3)


def test_counterfactual_respects_budget_and_rejects_test_split():
    from evaluation.stop_diagnostics import counterfactual_next_views
    source, protocol = bank(label=2), EpisodeProtocol(.1)
    record = run_episode(OfflineEpisode(source, 0, protocol), MovementPolicy())
    result = counterfactual_next_views(source, 0, record, protocol)
    assert result['candidate_count'] == 0
    assert result['any_correct'] is False
    source.groups[0]['split'] = 'test'
    record['split'] = 'test'
    with pytest.raises(ValueError, match='validation'):
        counterfactual_next_views(source, 0, record, protocol)


def test_bucket_error_shares_have_correct_denominators_and_empty_buckets():
    from evaluation.stop_diagnostics import summarize_stops
    rows = []
    for n, (bucket, correct, views) in enumerate([
        ('initial_automatic_confidence', False, 1), ('policy_stop', False, 2), ('policy_stop', True, 1)
    ]):
        rows.append(dict(version='v2', method='full', policy_seed=11, split='val', condition='iid_normal',
                         group_id=f'g{n}', instance_id='a' if n < 2 else 'b',
                         class_index=0, class_name='mug', prediction=0 if correct else 1,
                         num_views=views, total_cost_m=0., total_cost_normalized=0.,
                         termination_bucket=bucket))
    result = summarize_stops(rows)
    buckets = {row['termination_bucket']: row for row in result['buckets']}
    stop = buckets['policy_stop']
    assert stop['count'] == 2 and stop['correct'] == stop['errors'] == 1
    assert stop['accuracy'] == .5 and stop['mean_views'] == 1.5
    assert stop['share_of_errors'] == .5
    assert stop['error_share_denominator'] == 2
    assert stop['episode_share'] == pytest.approx(2 / 3)
    assert stop['episode_share_denominator'] == 3
    assert buckets['budget_exhausted']['count'] == 0
    assert buckets['budget_exhausted']['accuracy'] is None
    objects = {row['instance_id']: row for row in result['per_instance']}
    assert objects['a']['errors'] == 2 and objects['a']['share_of_errors'] == 1
    assert objects['b']['errors'] == 0


def test_bucket_summary_rejects_test_and_duplicate_episodes():
    from evaluation.stop_diagnostics import summarize_stops
    record = run_episode(OfflineEpisode(bank(), 0, EpisodeProtocol(.1)), LeftThenStop())
    record.update(version='v1', method='full', policy_seed=11, termination_bucket='policy_stop')
    with pytest.raises(ValueError, match='duplicate'):
        summarize_stops([record, copy.deepcopy(record)])
    record['split'] = 'test'
    with pytest.raises(ValueError, match='train.*val'):
        summarize_stops([record])


def write_diagnostic_fixture(root, version):
    import hashlib
    import json
    import torch
    from policy.feature_bank import _canonical_hash
    from policy.train_bc import _model
    bank_root = root / ('feature_bank' if version == 'v1' else 'oof_bank')
    experiment = root if version == 'v1' else root / 'experiment'
    bank_root.mkdir(parents=True)
    experiment.mkdir(exist_ok=True)
    views = ['FRONT', 'LEFT', 'RIGHT', 'TOP', 'BACK', 'CLOSER']
    groups = []
    for number, split in enumerate(['train', 'val', 'val', 'test']):
        item = dict(bank(split=split).groups[0], instance_id=f'{split}_{number}',
                    group_id=f'{split}_{number}', images=[f'{split}_{number}/{v}.png' for v in views],
                    source_root='fixture')
        groups.append(item)
    probabilities = np.tile([.2, .8, 0, 0, 0, 0], (4, 6, 1)).astype('float32')
    probabilities[1, 0] = [.1, .9, 0, 0, 0, 0]
    probabilities[:, 1] = [1, 0, 0, 0, 0, 0]
    arrays = dict(probabilities=probabilities, embeddings=np.zeros((4, 6, 512), dtype='float32'),
                  positions=np.ones((4, 6, 3), dtype='float32'), radii=np.ones(4, dtype='float32'))
    files = {}
    for name, array in arrays.items():
        path = bank_root / f'{name}.npy'
        np.save(path, array)
        files[name] = dict(path=path.name, dtype='float32', shape=list(array.shape),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path = bank_root / 'groups.json'
    path.write_text(json.dumps(groups))
    files['groups'] = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    recipe = dict(fixture=version)
    fingerprint = _canonical_hash(recipe)
    manifest = dict(schema_version=1, state='COMPLETE', recipe=recipe, fingerprint=fingerprint,
                    class_names=['mug', 'bottle', 'can', 'bowl', 'camera', 'laptop'], view_ids=views,
                    group_count=4, counts=dict(train=1, val=2, test=1), files=files)
    (bank_root / 'feature_bank_manifest.json').write_text(json.dumps(manifest))
    protocol = dict(stop_threshold=.4, cost_weight=.05, max_views=4, bank_fingerprint=fingerprint)
    (experiment / 'protocol.json').write_text(json.dumps(protocol))
    checkpoints = {}
    for seed in [11, 23, 37]:
        model = _model('full', 8)
        for parameter in model.parameters():
            parameter.data.zero_()
        model.network[-1].bias.data[-1] = 10
        path = experiment / 'models/full' / f'seed_{seed}' / 'best.pt'
        path.parent.mkdir(parents=True)
        torch.save(dict(architecture='bc_mlp', action_names=views[1:] + ['STOP'], variant='full',
                        identity=dict(bank_fingerprint=fingerprint), embedding_mean=torch.zeros(512),
                        embedding_std=torch.ones(512), hidden_dim=8, model_state=model.state_dict()), path)
        checkpoints[path.relative_to(experiment).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (experiment / 'selection_frozen.json').write_text(json.dumps(dict(
        selection_split='val', protocol=protocol, checkpoints=checkpoints)))


def test_complete_diagnostic_excludes_test_and_reuses_checked_results(tmp_path):
    import json
    from evaluation.stop_diagnostics import run_stop_diagnostics
    v1, v2, output = (tmp_path / x for x in ('v1', 'v2', 'stop'))
    write_diagnostic_fixture(v1, 'v1')
    write_diagnostic_fixture(v2, 'v2')
    result = run_stop_diagnostics(v1, v2, output)
    assert result['test_evaluated'] is False and result['model_training_performed'] is False
    assert result['counts']['episodes'] == 54
    assert result['counts']['train_episodes'] == 18
    assert result['counts']['val_episodes'] == 36
    records = [json.loads(s) for s in (output / 'episodes.jsonl').read_text().splitlines()]
    assert {r['split'] for r in records} == {'train', 'val'}
    counterfacts = [json.loads(s) for s in (output / 'counterfactuals.jsonl').read_text().splitlines()]
    assert len(counterfacts) == 24
    assert all(row['any_correct'] for row in counterfacts)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir() if p.is_file()}
    assert run_stop_diagnostics(v1, v2, output) == result
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    (output / 'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='artifact mismatch'):
        run_stop_diagnostics(v1, v2, output)
    assert (output / 'summary.json').read_text() == '{}'


def test_diagnostic_output_cannot_be_inside_existing_artifacts(tmp_path):
    from evaluation.stop_diagnostics import run_stop_diagnostics
    with pytest.raises(ValueError, match='separate'):
        run_stop_diagnostics(tmp_path / 'v1', tmp_path / 'v2', tmp_path / 'v1' / 'reports')
