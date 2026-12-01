# Evaluation & Integration

Phase 1 compares FRONT-only, random, the coverage heuristic, the privileged one-step oracle and four BC variants across matched normal, low-light and occlusion episodes on unseen instances. Metrics and controls are defined in [the experiment plan](../docs/experiment_plan.md), interfaces and executed defaults in [the Phase 1 specification](../docs/phase1_spec.md), and the final numbers in [the Phase 1 results](../docs/phase1_results.md).

`bc_report.py` derives per-episode metrics, Success@K, ECE and paired shift drops from replay traces; `robustness.py` runs the frozen full benchmark with resumable, hash-verified journals; `phase1_report.py` extracts the compact Phase 1 evidence under `docs/results/phase1/`; `stop_diagnostics.py`, `oracle_diagnostics.py`, `data_diagnostics.py` and `issue3_report.py` are the Issue 3 analyses; `roadmap_reports.py`, `task_report.py` and `live_report.py` post-process completed runs without touching their receipts.

`recognition_accuracy` in `metrics.py` supports multiclass labels. `inspection_accuracy`, `defect_recall`, the functions in `baselines/` and `run_experiment.py` are retained legacy binary-fixture helpers with numeric view IDs; the real Phase 1 baselines are `RandomPolicy`, `CoveragePolicy` and `OraclePolicy` in `policy/offline.py`.
