# Research questions

**Course framing:** How do non-learning, imitation-learning, and reinforcement-learning viewpoint-selection policies perform under visual distribution shift?

## RQ1 — Policy comparison (Phase 1)

With the same visual backbone, uncertainty estimator, discrete action space, starts, and view budget, how do random and heuristic policies compare with Behavioral Cloning for closed-set active object recognition? Measure final accuracy, Success@K, views, information gain, and camera movement cost. A simulation-only one-step lookahead oracle provides BC demonstrations and an expert or upper-bound reference, not a deployable policy.

## RQ2 — Robustness and uncertainty (Phase 1)

How do those policies perform under IID conditions versus low light, partial occlusion, and unseen 3D object instances? Measure OOD performance drop and confidence calibration in addition to recognition and cost metrics. Test unseen instances with instance-disjoint data splits.

## RQ3 — Learning paradigm comparison (Phase 2 stretch)

Under exactly the same observation and action spaces, backbone, uncertainty, and evaluation protocol, how do BC and PPO compare in recognition performance, views, movement cost, OOD robustness, sample efficiency, and training cost? This question does not claim PPO-based next-best-view selection is new.

## RQ4 — Task conditioning (Phase 3 future)

For `IDENTIFY` and `INSPECT_FEATURE`, does conditioning viewpoint choice on the task improve performance over a task-agnostic policy? The task changes the visual evidence sought, not robot manipulation or grasp execution.

Ablate only proposed or changed components. For BC, compare vanilla BC, BC + uncertainty, BC + view history, and BC + uncertainty + view history, especially under distribution shift.
