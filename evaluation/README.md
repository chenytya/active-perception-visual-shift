# Evaluation & Integration

Phase 1 compares random, heuristic, and BC under matched object instances, starting viewpoints, legal actions, view budgets, classifier, uncertainty estimator, and movement costs. The existing fixed-view helper can remain an optional diagnostic control. Evaluate IID, low light, partial occlusion, and unseen 3D instances using instance-disjoint splits and repeated seeds. Report final recognition accuracy, average views, Success@K, movement cost, information gain, OOD drop, calibration (for example Expected Calibration Error), and oracle regret or expert-action agreement when relevant. Specify treatment of uncertain decisions and exhausted budgets. Report mean ± standard deviation where appropriate.

Phase 2 adds PPO to the same protocol with sample efficiency and training cost. Phase 3 adds task-agnostic versus task-conditioned comparisons once earlier phases are stable. Ablations apply only to components explicitly changed, including the planned four-way BC input ablation. See `docs/experiment_plan.md` for definitions and controls.

Current metric helpers and baseline functions are partial scaffolds for the older binary synthetic demo. They do not implement the full planned multiclass evaluation, calibration, action transitions, or PPO comparison.
