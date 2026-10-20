"""Observed RGB fusion and deterministic IDENTIFY policy bridge (no labels)."""
from __future__ import annotations
import json
import subprocess
import numpy as np
from policy.actions import ACTIONS, Action
from policy.inference import PolicyState
from policy.offline import CONFIDENCE_STOP_MIN_VIEWS, ShiftProtocol
from vision.inference import RecognitionOutput
from vision.uncertainty import predictive_entropy

THRESHOLD = 0.7000000000000001


class MatchedLiveEnvironment:
    """Own online history while preserving the collection's six authored poses."""
    def __init__(self, environment):
        from simulation.camera_views import CameraViewPlanner
        self.environment = environment
        self.planner = CameraViewPlanner()

    def __getattr__(self, name):
        return getattr(self.environment, name)

    @property
    def current_view_id(self): return self.planner.current_view_id
    @property
    def current_view(self): return np.asarray(self.planner.current_view, dtype=np.float32)
    @property
    def history_mask(self): return np.asarray(self.planner.history_mask, dtype=np.float32)
    @property
    def legal_action_mask(self): return np.asarray(self.planner.legal_action_mask, dtype=bool)

    def reset(self):
        self.planner.reset()
        return self.environment.capture_view(self.current_view_id)

    def step(self, action):
        if action == Action.STOP:
            raise ValueError('STOP cannot capture a new image')
        self.planner.step(action)
        return self.environment.capture_view(self.current_view_id)


class FusedRecognizer:
    """Mean observed probabilities; retain the latest image's embedding."""
    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.reset()

    def reset(self):
        self.observed = []

    def predict(self, image):
        output = self.recognizer.predict(image)
        p = np.asarray(output.class_probabilities, dtype=np.float64)
        if p.shape != (6,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
            raise ValueError('Recognizer must return six finite probabilities')
        if np.asarray(output.visual_embedding).shape != (512,):
            raise ValueError('Recognizer must return a 512 dimensional embedding')
        self.observed.append(p.copy())
        fused = np.mean(self.observed, axis=0)
        return RecognitionOutput(fused, output.visual_embedding.copy(), predictive_entropy(fused))


class ObservedPolicyWorker:
    def __init__(self, recognizer, policy, max_views=4, threshold=THRESHOLD, min_views=CONFIDENCE_STOP_MIN_VIEWS):
        if max_views < 1:
            raise ValueError('max_views must be positive')
        self.recognizer = FusedRecognizer(recognizer)
        self.policy, self.max_views, self.threshold = policy, max_views, threshold
        # The offline replay's rule: the confidence stop needs min_views views; learned STOP after FRONT stays legal.
        self.rule = ShiftProtocol(threshold, max_views=max_views, min_views=min(min_views, max_views))

    def handle(self, request):
        if request == {'operation': 'reset'}:
            self.recognizer.reset()
            return {'reset': True}
        allowed = {'operation', 'image_path', 'current_view', 'history_mask', 'legal_action_mask'}
        if set(request) != allowed or request['operation'] != 'observe':
            raise ValueError('Only observed RGB and camera state may enter the worker')
        from PIL import Image
        with Image.open(request['image_path']) as image:
            rgb = np.asarray(image.convert('RGB'))
        output = self.recognizer.predict(rgb)
        legal = np.asarray(request['legal_action_mask'], dtype=bool)
        count = len(self.recognizer.observed)
        reason, action = None, None
        if count >= self.max_views:
            reason = 'budget_exhausted'
        elif self.rule.may_stop(count, output.uncertainty):
            reason = 'confidence_threshold'
        elif not legal.any():
            reason = 'no_legal_action'
        else:
            state = PolicyState(output.visual_embedding, output.uncertainty,
                                np.asarray(request['current_view'], dtype=np.float32),
                                np.asarray(request['history_mask'], dtype=np.float32), legal,
                                np.asarray(output.class_probabilities, dtype=np.float32))
            selected = self.policy.select(state)
            if selected not in ACTIONS or not legal[ACTIONS.index(selected)]:
                raise ValueError('Illegal policy action')
            action = selected.value
            if selected == Action.STOP:
                reason = 'policy_stop'
        return dict(probabilities=output.class_probabilities.tolist(), entropy=float(output.uncertainty),
                    prediction=int(output.class_probabilities.argmax()), num_views=count,
                    unresolved=bool(output.uncertainty > self.threshold), action=action, termination_reason=reason)


class JsonWorkerBridge:
    def __init__(self, command, stderr):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=stderr, text=True, encoding='utf-8', bufsize=1)
        ready = json.loads(self.process.stdout.readline())
        if ready.get('ready') is not True:
            raise RuntimeError('Policy worker failed initialization')

    def request(self, payload):
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Policy worker exited; inspect worker.log')
        result = json.loads(line)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)


def run_live_episode(env, bridge, directory):
    """Capture only reset/selected movements; STOP never moves or renders."""
    from pathlib import Path
    from PIL import Image
    import hashlib
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    bridge.request({'operation': 'reset'})
    image = env.reset()
    trace, cost = [], 0.0
    previous = None
    while True:
        position, orientation = env.actual_camera_pose
        position = np.asarray(position)
        if previous is not None:
            cost += float(np.linalg.norm(position - previous))
        previous = position.copy()
        rgb = np.asarray(image)
        if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
            raise ValueError('Actual camera RGB must be 512 x 512 uint8')
        path = directory / f'{len(trace):02d}_{env.current_view_id}.png'
        Image.fromarray(rgb).save(path)
        result = bridge.request(dict(operation='observe', image_path=str(path.resolve()),
                                     current_view=env.current_view.tolist(), history_mask=env.history_mask.tolist(),
                                     legal_action_mask=env.legal_action_mask.tolist()))
        trace.append(dict(result, image_path=str(path), rgb_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          rgb_shape=list(rgb.shape), view_id=env.current_view_id, camera_position_m=position.tolist(),
                          camera_orientation_wxyz=list(orientation), cumulative_cost_m=cost))
        if result['termination_reason']:
            break
        image = env.step(Action(result['action']))
    return dict(trace=trace, num_views=len(trace), total_cost_m=cost,
                total_cost_normalized=cost / env.radius, scene_parameters=env.scene_parameters,
                **{key: result[key] for key in ('prediction', 'unresolved', 'termination_reason')})
