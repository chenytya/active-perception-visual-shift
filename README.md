# Learning Next-Best-View Policies under Visual Distribution Shift

*A comparison of heuristic, imitation-learning, and reinforcement-learning approaches for uncertainty-aware active object recognition*

This is our ECE 780T Robot Learning project and the research core for a possible OpenCV AI Competition 2026 submission. Our question is: **How do non-learning, imitation-learning, and reinforcement-learning viewpoint-selection policies perform under visual distribution shift?** The project contributes a controlled comparison, robustness analysis, and tested method improvements.

## Plan

| Phase | Work | Priority |
| --- | --- | --- |
| 1 — Core system | Random and heuristic policies, one-step lookahead oracle for demonstrations, Behavioral Cloning (BC), IID and shift evaluation | Main project |
| 2 — RL comparison | PPO versus BC with the same observations, actions, visual backbone, uncertainty, and evaluation protocol | Stretch after Phase 1 works |
| 3 — Task-aware views | Compare task-agnostic and task-conditioned policies for `IDENTIFY` and `INSPECT_FEATURE` | Future, after Phases 1 and 2 |

**Research questions:** (1) Do BC-selected views improve recognition, view efficiency, and movement cost relative to random and heuristic policies? (2) How do these methods and their uncertainty estimates hold up under low light, partial occlusion, and unseen object instances? (3) Later, how does PPO compare with BC in performance, robustness, sample efficiency, and training cost? (4) Later, does task conditioning change which views are useful? Phase 3 focuses on task-specific visual evidence for recognition and feature inspection.

## Planned system

One movable RGB camera in Isaac Sim → multi-view images → OpenCV 5 preprocessing and visual-quality cues → pretrained ResNet18 fine-tuned for closed-set object classification → class probabilities and visual embedding → uncertainty estimate → next-best-view action → camera move and new observation → `STOP` when sufficiently confident or the view budget is exhausted. Start with discrete `LEFT`, `RIGHT`, `TOP`, `BACK`, `CLOSER`, `STOP` actions.

| Component | Role |
| --- | --- |
| Recognizer and uncertainty estimator | Produce class probabilities, embedding, and uncertainty from current and past observations; calibrate on validation instances |
| One-step lookahead oracle | Inspect candidate future views in simulation, choosing expected uncertainty reduction minus movement cost; provide BC demonstrations and an expert reference |
| BC policy | Learn actions from oracle demonstrations using visual representation, uncertainty, and view history |
| PPO policy | Phase 2 comparison using the same inputs and action interface |
| Evaluation | Apply shared scenes, starts, budgets, classifier, uncertainty, and cost definition to each policy |

Isaac Sim is accessed through an environment adapter. Record remaining uncertainty when an episode reaches its view budget.

## Evaluation

Split rendered data by **3D object instance**. Train, validation, and unseen-test instances are disjoint. Compare policies on the same object set, starting viewpoints, discrete actions, view budget, classifier, uncertainty estimator, and movement-cost definition. Evaluate IID, low light, partial occlusion, and unseen instances over multiple instances, starts, and seeds; report mean ± standard deviation where appropriate.

Measure final recognition accuracy, average views, Success@K, total movement cost, uncertainty reduction per view, OOD performance drop, calibration such as Expected Calibration Error, and oracle regret or expert-action agreement where applicable. Use policy comparisons and robustness tests across the project. The BC ablation compares vanilla BC, BC + uncertainty, BC + view history, and BC + both. Definitions and split details live in [the experiment plan](docs/experiment_plan.md).

## Current state and workstreams

The existing synthetic demo is a **binary defect-inspection control-flow fixture** with numeric view IDs and a deterministic placeholder expert. The current fixture demonstrates the observation and decision interfaces. Phase 1 adds Isaac Sim, multiclass ResNet18, camera actions, a one-step oracle, and trained BC; PPO follows in Phase 2.

The four workstreams are Simulation & Data (`simulation/`), Vision & Uncertainty (`vision/`), Active Perception / Imitation Learning (`policy/`), and Evaluation & Integration (`evaluation/`, `integration/`).

```bash
python -m pip install -r requirements.txt
python -m integration.demo
python -m pytest -q
```

For the hackathon, the same core can be presented as an agentic active-vision system that chooses another view when the current image is ambiguous. The hackathon presentation may include substantive OpenCV 5 use, meaningful AWS integration, a polished visual demo, a concrete application, quantitative comparisons, and failure-case visualizations.
