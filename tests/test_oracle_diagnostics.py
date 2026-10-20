"""Diagnose the actual entropy teacher, including cases where accuracy worsens."""
import json

import numpy as np
import pytest

from policy.feature_bank import ARRAY_SHAPES, FeatureBank, _canonical_hash
from policy.offline import EpisodeProtocol, OfflineEpisode, generate_demonstrations
from vision.dataset import CLASS_NAMES, VIEW_IDS, file_sha256


def bank_with_probabilities(probabilities, *, distance=0., split='train'):
    group = dict(group_id=split + '_scene', instance_id=split + '_object',
                 class_index=0, class_name=CLASS_NAMES[0], split=split,
                 condition='iid_normal', start_index=0, seed=42, source_root='fixture',
                 images=[f'{split}/{view}.png' for view in VIEW_IDS])
    positions = np.zeros((1, 6, 3), np.float32)
    positions[0, 1:, 0] = distance
    return FeatureBank([group], np.asarray([probabilities], np.float32),
                       np.arange(6 * 512, dtype=np.float32).reshape(1, 6, 512),
                       positions, np.ones(1, np.float32), dict(fingerprint='fixture'))


def test_entropy_teacher_can_turn_a_correct_prediction_wrong():
    from evaluation.oracle_diagnostics import diagnose_state
    before = [.36, .35, .29, 0, 0, 0]
    bank = bank_with_probabilities([before, [0, 1, 0, 0, 0, 0], *([before] * 4)])
    env = OfflineEpisode(bank, 0, EpisodeProtocol(.7))
    env.reset()
    row = diagnose_state(env)
    assert row['teacher_action'] == 'LEFT'
    assert row['teacher_transition'] == 'right_to_wrong'
    assert row['teacher_entropy_gain'] > 0
    assert row['teacher_after_true_probability'] < row['before_true_probability']
    assert row['label_best_action'] == 'STOP'
    assert row['label_best_after_correct'] is True


def test_cost_can_stop_an_entropy_improving_repair():
    from evaluation.oracle_diagnostics import diagnose_state
    before = [.4, .45, .15, 0, 0, 0]
    bank = bank_with_probabilities([before, [.8, .1, .1, 0, 0, 0], *([before] * 4)], distance=10)
    env = OfflineEpisode(bank, 0, EpisodeProtocol(.7))
    env.reset()
    row = diagnose_state(env)
    assert row['teacher_action'] == 'STOP'
    assert row['stop_reason'] == 'positive_entropy_gain_blocked_by_cost'
    assert row['stop_wrong_repairable'] is True
    assert row['repair_actions'] == ['LEFT']
    assert row['no_cost_action'] == 'LEFT'
    assert row['no_cost_transition'] == 'wrong_to_right'
    assert row['no_cost_net_score'] == row['no_cost_entropy_gain']
    assert row['no_cost_cost_penalty'] == 0
    assert row['no_cost_original_objective_net_score'] < 0
    assert row['label_best_accuracy_gain'] == 1
    candidate = next(c for c in row['candidates'] if c['action'] == 'LEFT')
    assert 0 < candidate['entropy_gain'] < candidate['cost_penalty']
    assert candidate['net_score'] < 0


def test_no_entropy_improvement_is_distinct_from_cost_blocking():
    from evaluation.oracle_diagnostics import diagnose_state
    before = [.4, .45, .15, 0, 0, 0]
    env = OfflineEpisode(bank_with_probabilities([before] * 6), 0, EpisodeProtocol(.7))
    env.reset()
    row = diagnose_state(env)
    assert row['teacher_action'] == row['no_cost_action'] == 'STOP'
    assert row['stop_reason'] == 'all_moves_nonpositive_entropy_gain'
    assert row['stop_wrong_repairable'] is False


def test_reconstruction_preserves_current_view_and_rejects_changed_teacher():
    from evaluation.oracle_diagnostics import diagnose_archive
    bank = bank_with_probabilities([[1 / 6] * 6] * 6)
    protocol = EpisodeProtocol(.7)
    data = generate_demonstrations(bank, protocol)
    rows = diagnose_archive(bank, data, protocol, version='v1', split='train')
    chosen = next(r for r in rows if r['current_view'] == 'LEFT' and r['history_views'] == ['FRONT', 'LEFT', 'RIGHT'])
    assert chosen['reconstruction_views'] == ['FRONT', 'RIGHT', 'LEFT']
    assert chosen['teacher_action'] == 'STOP'
    changed = {key: value.copy() for key, value in data.items()}
    changed['actions'][0] = 0
    with pytest.raises(ValueError, match='teacher'):
        diagnose_archive(bank, changed, protocol, version='v1', split='train')


def write_experiment(root, *, bank_subdir):
    bank_dir = root / bank_subdir
    bank_dir.mkdir(parents=True)
    banks = [bank_with_probabilities([[1 / 6] * 6] * 6, split=split) for split in ('train', 'val', 'test')]
    groups = [b.groups[0] for b in banks]
    arrays = {name: np.concatenate([getattr(b, name) for b in banks]) for name in ARRAY_SHAPES}
    recipe = {'fixture': True}
    manifest = dict(schema_version=1, state='COMPLETE', recipe=recipe, fingerprint=_canonical_hash(recipe),
                    class_names=list(CLASS_NAMES), view_ids=list(VIEW_IDS), group_count=3,
                    counts=dict(train=1, val=1, test=1), files={})
    for name, array in arrays.items():
        path = bank_dir / f'{name}.npy'
        np.save(path, array)
        manifest['files'][name] = dict(path=path.name, sha256=file_sha256(path), dtype='float32', shape=list(array.shape))
    path = bank_dir / 'groups.json'
    path.write_text(json.dumps(groups), encoding='utf-8')
    manifest['files']['groups'] = dict(path=path.name, sha256=file_sha256(path))
    (bank_dir / 'feature_bank_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    experiment = root if bank_subdir == 'feature_bank' else root / 'experiment'
    experiment.mkdir(exist_ok=True)
    protocol = dict(stop_threshold=.7, cost_weight=.05, max_views=4, fusion='arithmetic_mean',
                    bank_fingerprint=manifest['fingerprint'])
    (experiment / 'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')
    for split, bank in zip(('train', 'val'), banks):
        data = generate_demonstrations(bank, EpisodeProtocol(.7))
        np.savez_compressed(experiment / f'{split}_demonstrations.npz', **data)
    from evaluation.oracle_diagnostics import POLICY_CODE_FILES, ROOT
    policy_recipe = dict(code_sha256={name: file_sha256(ROOT / name) for name in POLICY_CODE_FILES})
    (experiment / 'pipeline_recipe.json').write_text(json.dumps(policy_recipe), encoding='utf-8')
    paths = ['protocol.json', 'pipeline_recipe.json', 'train_demonstrations.npz', 'val_demonstrations.npz']
    (experiment / 'complete.json').write_text(json.dumps(dict(artifacts_sha256={
        name: file_sha256(experiment / name) for name in paths})), encoding='utf-8')
    return root


def test_public_run_limits_splits_preserves_sources_and_verifies_resume(tmp_path):
    from evaluation.oracle_diagnostics import run_oracle_diagnostics
    v1 = write_experiment(tmp_path / 'v1', bank_subdir='feature_bank')
    v2 = write_experiment(tmp_path / 'v2', bank_subdir='oof_bank')
    before = {p: p.read_bytes() for root in (v1, v2) for p in root.rglob('*') if p.is_file()}
    output = tmp_path / 'diagnostics'
    summary = run_oracle_diagnostics(v1, v2, output)
    assert summary['state'] == 'COMPLETE'
    assert summary['splits'] == ['train', 'val']
    rows = [json.loads(line) for line in (output / 'states.jsonl').read_text().splitlines()]
    assert {r['split'] for r in rows} == {'train', 'val'}
    assert all(r['teacher_action'] == 'STOP' for r in rows)
    assert sum(r['states'] for r in summary['by_version_split']) == len(rows)
    assert all(p.read_bytes() == value for p, value in before.items())
    assert run_oracle_diagnostics(v1, v2, output) == summary
    (output / 'states.csv').write_text('corrupt', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum'):
        run_oracle_diagnostics(v1, v2, output)


def test_output_cannot_overlap_archived_inputs(tmp_path):
    from evaluation.oracle_diagnostics import run_oracle_diagnostics
    with pytest.raises(ValueError, match='separate'):
        run_oracle_diagnostics(tmp_path / 'v1', tmp_path / 'v2', tmp_path / 'v1' / 'review')
