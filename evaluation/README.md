# Evaluation & Integration

Phase 1 compares random, heuristic, and BC across matched IID and shift episodes. Metrics and controls are defined in [the experiment plan](../docs/experiment_plan.md), with interfaces and defaults in [the Phase 1 specification](../docs/phase1_spec.md).

`recognition_accuracy` supports multiclass labels. `inspection_accuracy` and `defect_recall` are retained legacy binary-fixture helpers. Baseline functions in `baselines/` still use legacy numeric view IDs; Phase 1 policies will use the shared named-action contract. The exact heuristic rule is TBD. `run_experiment.py` currently runs the CPU fixture, and the full metric suite is upcoming work.
