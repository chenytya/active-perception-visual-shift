import json
import sys
import numpy as np
import pytest
from PIL import Image
from integration.live_policy import (FusedRecognizer, ObservedPolicyWorker, MatchedLiveEnvironment,
                                     JsonWorkerBridge, run_live_episode)
from policy.actions import Action
from vision.inference import RecognitionOutput


class Recognizer:
    def __init__(self, probabilities): self.probabilities = iter(probabilities); self.calls = 0
    def predict(self, image):
        self.calls += 1
        return RecognitionOutput(np.array(next(self.probabilities)), np.full(512,self.calls), 99)


class Policy:
    def __init__(self, action=Action.STOP): self.calls = []; self.action = action
    def select(self, state): self.calls.append(state); return self.action


def request(tmp_path):
    path = tmp_path / 'rgb.png'
    Image.fromarray(np.zeros((512,512,3),dtype=np.uint8)).save(path)
    return dict(operation='observe',image_path=str(path),current_view=[1,0,0,0,0,0],
                history_mask=[1,0,0,0,0,0],legal_action_mask=[True]*6)


def test_fusion_uses_only_observed_probs_and_latest_embedding():
    a,b = [1,0,0,0,0,0],[0,1,0,0,0,0]
    fused = FusedRecognizer(Recognizer([a,b,a]))
    fused.predict(None)
    out = fused.predict(None)
    assert out.class_probabilities.tolist() == [.5,.5,0,0,0,0]
    assert out.uncertainty == pytest.approx(np.log(2))
    assert (out.visual_embedding == 2).all()
    fused.reset()
    assert fused.predict(None).class_probabilities.tolist() == a


CONFIDENT = [1,0,0,0,0,0]


def test_confident_front_and_learned_stop_ends_as_policy_stop_with_one_view(tmp_path):
    policy = Policy(Action.STOP)
    result = ObservedPolicyWorker(Recognizer([CONFIDENT]),policy).handle(request(tmp_path))
    assert result['termination_reason'] == 'policy_stop' and result['num_views'] == 1 and len(policy.calls) == 1


def test_confident_front_never_auto_stops_and_the_second_view_may(tmp_path):
    policy = Policy(Action.LEFT)
    worker = ObservedPolicyWorker(Recognizer([CONFIDENT, CONFIDENT]),policy)
    first = worker.handle(request(tmp_path))
    assert first['termination_reason'] is None and first['action'] == 'LEFT' and len(policy.calls) == 1
    second = worker.handle(request(tmp_path))
    assert second['termination_reason'] == 'confidence_threshold' and second['num_views'] == 2
    assert len(policy.calls) == 1                     # the automatic stop fires before the policy is asked


def test_budget_precedes_the_confidence_stop(tmp_path):
    policy = Policy(Action.LEFT)
    worker = ObservedPolicyWorker(Recognizer([CONFIDENT]),policy,max_views=1)
    assert worker.handle(request(tmp_path))['termination_reason'] == 'budget_exhausted'
    assert not policy.calls
    worker = ObservedPolicyWorker(Recognizer([CONFIDENT, CONFIDENT]),policy,max_views=2)
    worker.handle(request(tmp_path))
    assert worker.handle(request(tmp_path))['termination_reason'] == 'budget_exhausted'


def test_worker_rejects_ground_truth_and_policy_receives_fused_entropy(tmp_path):
    policy = Policy(Action.LEFT)
    worker = ObservedPolicyWorker(Recognizer([[1/6]*6,[1,0,0,0,0,0]]),policy)
    req = request(tmp_path)
    with pytest.raises(ValueError,match='Only observed'):
        worker.handle(dict(req,class_index=0))
    worker.handle(req)
    result = worker.handle(req)
    assert result['entropy'] == pytest.approx(policy.calls[-1].uncertainty)
    assert result['entropy'] > .7
    assert policy.calls[-1].visual_embedding[0] == 2


class Camera:
    radius = 2
    scene_parameters = {'actual':True}
    def __init__(self): self.captures=[]
    def capture_view(self, view):
        self.captures.append(view)
        return np.full((512,512,3),len(self.captures),dtype=np.uint8)
    @property
    def actual_camera_pose(self): return (0,-2,0),(1,0,0,0)


def test_stop_has_no_movement_or_extra_image(tmp_path):
    camera = Camera()
    env = MatchedLiveEnvironment(camera)
    engine = ObservedPolicyWorker(Recognizer([[1/6]*6]),Policy())
    class Bridge:
        request = staticmethod(engine.handle)
    result = run_live_episode(env,Bridge(),tmp_path/'episode')
    assert camera.captures == ['FRONT']
    assert result['termination_reason'] == 'policy_stop'
    assert result['total_cost_m'] == 0
    assert len(list((tmp_path/'episode').glob('*.png'))) == 1
    with pytest.raises(ValueError,match='STOP'):
        env.step(Action.STOP)


def test_matched_top_captures_selected_view_only():
    camera = Camera(); env = MatchedLiveEnvironment(camera)
    env.reset(); env.step(Action.TOP)
    assert camera.captures == ['FRONT','TOP']
    assert env.history_mask.tolist() == [1,0,0,1,0,0]


def test_json_bridge_line_protocol(tmp_path):
    code = "import sys,json; print(json.dumps({'ready':True}),flush=True)\nfor line in sys.stdin: print(json.dumps({'echo':json.loads(line)}),flush=True)"
    with (tmp_path/'worker.log').open('w') as log:
        bridge = JsonWorkerBridge([sys.executable,'-u','-c',code],log)
        try:
            assert bridge.request({'operation':'reset'}) == {'echo':{'operation':'reset'}}
        finally:
            bridge.close()


def test_cleanup_stops_child_first_and_continues_after_failure():
    from scripts.run_live_policy_pilot import cleanup_owned
    calls = []
    class Resource:
        def __init__(self,name,fail=False): self.name,self.fail=name,fail
        def close(self):
            calls.append(self.name)
            if self.fail: raise RuntimeError('cleanup failed')
    errors = cleanup_owned(Resource('worker',True),Resource('environment'),Resource('app'))
    assert calls == ['worker','environment','app']
    assert len(errors) == 1 and 'cleanup failed' in errors[0]


def test_output_guard_rejects_source_children_and_parent(tmp_path):
    from scripts.run_live_policy_pilot import validate_output_path
    source = tmp_path/'models'
    for output in (source,source/'pilot',tmp_path):
        with pytest.raises(ValueError,match='protected'):
            validate_output_path(output,[source])
    validate_output_path(tmp_path/'outputs'/'pilot',[source])
