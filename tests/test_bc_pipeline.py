"""The actual small pipeline must freeze settings before touching test results."""
import json
from types import SimpleNamespace

import numpy as np
import pytest


class TinyBank:
    fingerprint = 'synthetic-pipeline-fixture'
    manifest = {'fingerprint': fingerprint}

    def __init__(self, groups=None):
        self.groups = groups or [dict(group_id=f'{split}_{condition}', instance_id=split,
            split=split, condition=condition, start_index=0, seed=1,
            class_index=0, class_name='mug', camera_orientations_wxyz=[[1,0,0,0]]*6,
            camera_intrinsics={'focal_length_mm':20}, scene_parameters={
                'object_world_matrix':np.eye(4).tolist(), 'object_center_m':[0,0,0],
                'object_rotation_xyz_degrees':[0,0,0], 'normalization_scale':1,
                'resolution_hw':[512,512]}) for split in ('train', 'val', 'test')
            for condition in (('iid_normal', 'low_light', 'partial_occlusion') if split == 'test' else ('iid_normal',))]
        self.probabilities = np.tile([.55, .09, .09, .09, .09, .09], (len(self.groups), 6, 1)).astype('float32')
        self.probabilities[:, 3] = [.995, .001, .001, .001, .001, .001]
        self.embeddings = np.ones((len(self.groups), 6, 512), dtype='float32')
        self.positions = np.tile([[0,-1,0],[-1,0,0],[1,0,0],[0,0,1],[0,1,0],[0,-.5,0]],
                                 (len(self.groups), 1, 1)).astype('float32')
        self.radii = np.ones(len(self.groups), dtype='float32')

    def for_split(self, split):
        return TinyBank([g for g in self.groups if g['split'] == split])


def test_real_pipeline_freezes_before_test_and_reuses_completed_runs(tmp_path, monkeypatch):
    import policy.pipeline as pipeline
    original = pipeline.run_episode

    def checked_run(env, policy, **kwargs):
        if env.bank.groups[env.index]['split'] == 'test':
            frozen = json.loads((tmp_path / 'selection_frozen.json').read_text())
            assert len(frozen['checkpoints']) == 4
        return original(env, policy, **kwargs)

    monkeypatch.setattr(pipeline, 'run_episode', checked_run)
    config = dict(training_seeds=[11], random_seeds=[1],
                  training=dict(epochs=2, patience=2, batch_size=16))
    result = pipeline.run_pipeline(TinyBank(), tmp_path, config, previews=False)
    assert result['test_groups'] == 3
    assert len(result['training_runs']) == 4
    assert result['evaluated_episodes'] == 32
    outputs = {p: p.read_bytes() for p in tmp_path.rglob('best.pt')}
    pipeline.run_pipeline(TinyBank(), tmp_path, config, previews=False)
    assert all(p.read_bytes() == content for p, content in outputs.items())
    with pytest.raises(ValueError, match='recipe'):
        pipeline.run_pipeline(TinyBank(), tmp_path, dict(config, cost_weight=.1), previews=False)


def test_paired_geometry_checks_optics_and_object_pose():
    from policy.pipeline import _check_pairs
    bank = TinyBank().for_split('test')
    bank.groups[1]['camera_intrinsics']['focal_length_mm'] = 50
    with pytest.raises(ValueError, match='paired|Paired'):
        _check_pairs(bank)
    bank = TinyBank().for_split('test')
    bank.groups[2]['scene_parameters']['object_rotation_xyz_degrees'] = [90,0,0]
    with pytest.raises(ValueError, match='paired|Paired'):
        _check_pairs(bank)
