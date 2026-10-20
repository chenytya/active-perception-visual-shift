"""Issue 3 reports must preserve pairing, denominators, and state provenance."""
import copy
import json

import numpy as np
import pytest


def episode(group='scene_a', *, correct=True, resolved=True):
    p = [.9, .02, .02, .02, .02, .02] if correct else [.02, .9, .02, .02, .02, .02]
    uncertainty = .3 if resolved else 1.2
    return dict(group_id=group, instance_id=group, start_index=0, seed=8,
                class_index=0, class_name='mug', split='test', condition='iid_normal',
                method='full', policy_seed=11, prediction=int(not correct), confidence=.9,
                initial_uncertainty=uncertainty, final_uncertainty=uncertainty,
                unresolved=not resolved, termination_reason='budget_exhausted', num_views=1,
                total_cost_m=0., total_cost_normalized=0.,
                trace=[dict(view_id='FRONT', probabilities=p, prediction=int(not correct),
                            uncertainty=uncertainty, confidence=.9, action=None,
                            movement_cost_m=0., movement_cost_normalized=0.)])


def group(group_id, split, class_index=0):
    names = ('mug', 'bottle', 'can', 'bowl', 'camera', 'laptop')
    return dict(group_id=group_id, split=split, instance_id=group_id + '_object',
                class_index=class_index, class_name=names[class_index], start_index=0,
                seed=8, condition='iid_normal', source_root='original_images',
                images=['FRONT.png'], scene_parameters={'light_intensity': 20})


def test_false_confident_rates_keep_all_and_resolved_denominators():
    # A lost budget-terminated error or a denominator of three instead of two is wrong.
    from evaluation.issue3_report import summarize_with_confidence
    rows = summarize_with_confidence([
        episode('a', correct=False), episode('b'),
        episode('c', correct=False, resolved=False)], .7)
    assert len(rows) == 1
    assert rows[0]['false_confident_count'] == 1
    assert rows[0]['resolved_count'] == 2
    assert rows[0]['episodes'] == 3
    assert rows[0]['false_confident_rate_all'] == pytest.approx(1 / 3)
    assert rows[0]['false_confident_rate_resolved'] == .5
    unresolved = summarize_with_confidence([episode(resolved=False)], .7)[0]
    assert unresolved['false_confident_rate_resolved'] is None


@pytest.mark.parametrize('change', ['missing', 'truth', 'scene', 'duplicate'])
def test_matched_deltas_reject_changed_populations_or_truth(change):
    from evaluation.issue3_report import matched_episode_deltas
    left = [episode()]
    right = copy.deepcopy(left)
    if change == 'missing':
        right.clear()
    elif change == 'truth':
        right[0]['class_index'] = 1
    elif change == 'scene':
        right[0]['start_index'] = 9
    else:
        right.append(copy.deepcopy(right[0]))
    with pytest.raises(ValueError, match='(pair|identity|truth|duplicate)'):
        matched_episode_deltas(left, right, .7)


def test_matched_deltas_use_v2_minus_v1_on_same_policy_seed():
    from evaluation.issue3_report import matched_episode_deltas
    old, new = episode(correct=False), episode(correct=True)
    rows = matched_episode_deltas([old], [new], .7)
    assert rows[0]['accuracy_delta'] == 1
    assert rows[0]['false_confident_delta'] == -1
    assert rows[0]['views_delta'] == 0
    assert rows[0]['policy_seed'] == 11


def test_coverage_joins_split_local_indices_and_preserves_zero_classes(tmp_path):
    from evaluation.issue3_report import decision_coverage
    # Bank indices are interleaved; archive group zero means the first train group.
    groups = [group('val0', 'val', 1), group('train0', 'train'),
              group('train1', 'train', 2), group('train2', 'train', 5)]
    archive = tmp_path / 'train_demonstrations.npz'
    np.savez(archive, group_indices=np.array([1, 1, 0]), actions=np.array([5, 0, 5]),
             history_mask=np.array([[1, 0, 1, 0, 0, 0]] * 3),
             current_view=np.array([[0, 0, 1, 0, 0, 0]] * 3),
             legal_action_mask=np.array([[1, 0, 1, 1, 1, 1]] * 3, dtype=bool),
             uncertainty=np.array([[1.1]] * 3))
    exported = tmp_path / 'states.jsonl'
    result = decision_coverage(archive, groups, 'train', export_path=exported)
    assert result['states'] == 3
    assert result['represented_groups'] == result['represented_instances'] == 2
    assert result['represented_classes'] == 2
    classes = {row['class_name']: row for row in result['per_class_condition']}
    assert set(classes) == {'mug', 'bottle', 'can', 'bowl', 'camera', 'laptop'}
    assert classes['can']['states'] == 2
    assert classes['can']['action_counts']['STOP'] == 1
    assert classes['laptop']['states'] == 0
    assert classes['laptop']['total_groups'] == 1
    states = [json.loads(line) for line in exported.read_text().splitlines()]
    assert states[0]['archive_row'] == 0
    assert states[0]['group_metadata']['group_id'] == 'train1'
    assert states[0]['group_metadata']['scene_parameters'] == {'light_intensity': 20}
    assert states[0]['split'] == 'train'
    assert states[0]['action'] == 'STOP'
    assert states[2]['group_metadata']['group_id'] == 'train0'


def test_coverage_rejects_unrecoverable_group_index(tmp_path):
    from evaluation.issue3_report import decision_coverage
    archive = tmp_path / 'bad.npz'
    np.savez(archive, group_indices=np.array([2]), actions=np.array([5]))
    with pytest.raises(ValueError, match='group index'):
        decision_coverage(archive, [group('a', 'train')], 'train')


def test_trace_validation_detects_revisit_and_stop_capture():
    from evaluation.issue3_report import audit_traces
    record = episode()
    record['trace'][0]['action'] = 'STOP'
    record['termination_reason'] = 'policy_stop'
    assert audit_traces([record])['passed']
    record['trace'].append(copy.deepcopy(record['trace'][0]))
    record['num_views'] = 2
    audit = audit_traces([record])
    assert not audit['passed']
    assert audit['duplicate_views'] == 1
    assert audit['stop_followed_by_observation'] == 1


def test_baseline_check_catches_trace_change_even_if_scores_match():
    from evaluation.issue3_report import compare_baselines
    old = episode()
    old['method'] = 'coverage'
    new = copy.deepcopy(old)
    new['trace'][0]['probabilities'] = [.89, .03, .02, .02, .02, .02]
    result = compare_baselines([old], [new])
    assert result['coverage']['identical'] is False
    assert result['coverage']['mismatched_episodes'] == 1


def test_seed_summary_uses_sample_sd_and_reports_observation_counts():
    from evaluation.issue3_report import aggregate_seed_metrics
    rows = [dict(method='full', split='test', condition='iid_normal', policy_seed=seed,
                 episodes=10, decision_count=seed, accuracy=accuracy)
            for seed, accuracy in [(11, 0.), (23, 1.), (37, 1.)]]
    row = aggregate_seed_metrics(rows)[0]
    assert row['accuracy_mean'] == pytest.approx(2 / 3)
    assert row['accuracy_std'] == pytest.approx(1 / np.sqrt(3))
    assert row['accuracy_n'] == 3
    assert row['episodes_total'] == 30
    assert row['episodes_per_seed'] == [10, 10, 10]
    assert row['policy_seeds'] == [11, 23, 37]


def write_experiment(root, fingerprint_tag):
    """Small on-disk pipeline outputs with actual feature-bank checksums."""
    import hashlib
    from policy.feature_bank import _canonical_hash
    names = ['mug', 'bottle', 'can', 'bowl', 'camera', 'laptop']
    views = ['FRONT', 'LEFT', 'RIGHT', 'TOP', 'BACK', 'CLOSER']
    bank_dir = root / 'feature_bank'
    bank_dir.mkdir(parents=True)
    groups = []
    for split in ('train', 'val', 'test'):
        for class_index in range(6):
            for condition in (('iid_normal', 'low_light', 'partial_occlusion') if split == 'test' else ('iid_normal',)):
                row = group(f'{split}_{class_index}_{condition}', split, class_index)
                row['instance_id'] = f'{split}_object_{class_index}'
                row['condition'] = condition
                row['images'] = [f"{row['group_id']}/{view}.png" for view in views]
                groups.append(row)
    (bank_dir / 'groups.json').write_text(json.dumps(groups))
    arrays = dict(probabilities=np.tile([.9, .02, .02, .02, .02, .02], (len(groups), 6, 1)).astype('float32'),
                  embeddings=np.ones((len(groups), 6, 512), dtype='float32'),
                  positions=np.ones((len(groups), 6, 3), dtype='float32'), radii=np.ones(len(groups), dtype='float32'))
    if fingerprint_tag == 'v2':
        arrays['probabilities'][0] = [.8, .04, .04, .04, .04, .04]
    files = {}
    for name, array in arrays.items():
        np.save(bank_dir / f'{name}.npy', array)
        files[name] = dict(path=f'{name}.npy', shape=list(array.shape), dtype='float32')
    files['groups'] = dict(path='groups.json')
    for record in files.values():
        record['sha256'] = hashlib.sha256((bank_dir / record['path']).read_bytes()).hexdigest()
    bank_recipe = dict(fixture=fingerprint_tag)
    fingerprint = _canonical_hash(bank_recipe)
    manifest = dict(schema_version=1, state='COMPLETE', recipe=bank_recipe, fingerprint=fingerprint,
                    class_names=names, view_ids=views, group_count=len(groups),
                    counts=dict(train=6, val=6, test=18), files=files)
    (bank_dir / 'feature_bank_manifest.json').write_text(json.dumps(manifest))
    protocol = dict(stop_threshold=.7, cost_weight=.05, max_views=4, bank_fingerprint=fingerprint,
                    fusion='arithmetic_mean', action_names=views[1:] + ['STOP'])
    recipe = dict(config=dict(training_seeds=[11, 23, 37], random_seeds=[10]),
                  variants=['vanilla', 'uncertainty', 'history', 'full'], bank_fingerprint=fingerprint,
                  code_sha256={})
    records = []
    methods = [(m, s) for m in recipe['variants'] for s in [11, 23, 37]]
    methods += [('front_only', 0), ('random', 10), ('coverage', 0), ('oracle', 0)]
    for row in groups:
        if row['split'] == 'train':
            continue
        for method, seed in methods:
            record = episode(row['group_id'])
            record.update({key: row[key] for key in ('instance_id', 'split', 'class_index', 'class_name', 'condition')})
            record.update(method=method, policy_seed=seed)
            record['termination_reason'] = 'confidence_threshold'
            records.append(record)
    (root / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    for split in ('train', 'val'):
        np.savez(root / f'{split}_demonstrations.npz', actions=np.array([5]), group_indices=np.array([0]),
                 embedding=np.ones((1, 512)), uncertainty=np.ones((1, 1)),
                 current_view=np.array([[1, 0, 0, 0, 0, 0]]), history_mask=np.array([[1, 0, 0, 0, 0, 0]]),
                 legal_action_mask=np.ones((1, 6), dtype=bool), action_scores=np.zeros((1, 6)))
    checkpoints = {}
    for method in recipe['variants']:
        for seed in [11, 23, 37]:
            path = root / 'models' / method / f'seed_{seed}' / 'best.pt'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'fixture')
            checkpoints[path.relative_to(root).as_posix()] = hashlib.sha256(b'fixture').hexdigest()
    frozen = dict(selection_split='val', checkpoints=checkpoints, protocol=protocol,
                  identity=dict(bank_fingerprint=fingerprint))
    for name, value in [('protocol', protocol), ('pipeline_recipe', recipe), ('selection_frozen', frozen)]:
        (root / f'{name}.json').write_text(json.dumps(value))
    return bank_dir


def test_build_report_writes_review_only_and_validates_real_banks(tmp_path):
    from evaluation.issue3_report import build_issue3_report
    v1, v2, review = tmp_path / 'v1', tmp_path / 'v2', tmp_path / 'review'
    write_experiment(v1, 'v1')
    bank = write_experiment(v2, 'v2')
    before = {path: path.read_bytes() for root in (v1, v2) for path in root.rglob('*') if path.is_file()}
    result = build_issue3_report(v1, v2, review, bank_dir=bank)
    assert result['acceptance']['checks']['paired_episode_identity_and_truth']['passed']
    assert result['acceptance']['checks']['data_unchanged_except_train_probabilities']['passed']
    assert result['acceptance']['checks']['four_variants_three_seeds']['passed']
    assert result['acceptance']['checks']['baselines_unchanged']['passed']
    assert result['benchmark_status'] == 'repeated_test_benchmark'
    assert result['acceptance']['improvement_required'] is False
    assert (review / 'comparison_accuracy_views.png').is_file()
    assert (review / 'decision_coverage.png').is_file()
    assert (review / 'matched_episode_deltas.csv').is_file()
    assert (review / 'v2_train_state_metadata.jsonl').is_file()
    assert all(path.read_bytes() == value for path, value in before.items())


def test_build_report_rejects_output_in_input_tree(tmp_path):
    from evaluation.issue3_report import build_issue3_report
    v1, v2 = tmp_path / 'v1', tmp_path / 'v2'
    write_experiment(v1, 'v1')
    bank = write_experiment(v2, 'v2')
    with pytest.raises(ValueError, match='separate'):
        build_issue3_report(v1, v2, v1 / 'reports', bank_dir=bank)


def test_data_audit_detects_heldout_probability_change(tmp_path):
    from evaluation.issue3_report import audit_banks
    from policy.feature_bank import load_feature_bank
    old = load_feature_bank(write_experiment(tmp_path / 'v1', 'v1'))
    new = load_feature_bank(write_experiment(tmp_path / 'v2', 'v2'))
    new.probabilities = new.probabilities.copy()
    new.probabilities[6, 0] = [.8, .04, .04, .04, .04, .04]
    result = audit_banks(old, new)
    assert not result['passed']
    assert result['validation_probabilities_identical'] is False


def test_report_rejects_identical_but_wrong_truth_in_both_versions(tmp_path):
    from evaluation.issue3_report import build_issue3_report
    v1, v2 = tmp_path / 'v1', tmp_path / 'v2'
    write_experiment(v1, 'v1')
    bank = write_experiment(v2, 'v2')
    for root in (v1, v2):
        path = root / 'episodes.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[0]['class_index'] = 5
        path.write_text(''.join(json.dumps(row) + '\n' for row in records))
    with pytest.raises(ValueError, match='bank.*truth'):
        build_issue3_report(v1, v2, tmp_path / 'review', bank_dir=bank)


def test_trace_audit_checks_total_cost_against_observed_movements():
    from evaluation.issue3_report import audit_traces
    record = episode()
    record['total_cost_m'] = 12
    assert not audit_traces([record])['passed']
