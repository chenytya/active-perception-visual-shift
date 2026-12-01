# R2 Phase 3 stage 3D: results

Main report: [`docs/r2_phase3_stage3d_final_evaluation.md`](../../r2_phase3_stage3d_final_evaluation.md).
Consolidated R2 report: [`docs/r2_phase3_final_report.md`](../../r2_phase3_final_report.md).

Closed-loop Panda episodes in the stage-2 scenes. The development check ran on policy_val; the final evaluation
ran once on the 30 final-test objects after `final_manifest.json` was frozen and committed.

## Files

| File | Content |
| --- | --- |
| `dataset_provenance.json` | Final-test audit: counts, ids, identity overlap with other splits, earlier use, where every model and parameter was fitted or selected. Written before any final-test image was read |
| `matrix_logged_decisions.json` | The cost matrix against stored stage-3C PPO reranking decisions (same state, no replay): cost error, same chosen view, same ranking, same STOP decision; policy_val (used) and dev_test (reported only) |
| `matrix_validation.json` | The 54 development episodes, the acceptance rule recorded beforehand, each check, the decision and the resulting F3 method |
| `final_manifest.json` | Frozen before the final run: methods and roles, comparisons, hashes of the checkpoint, recognizer, risk model, cost matrix and source files, weight, STOP rules, the 30 object ids, orientation, conditions, 360 scheduled episodes, limitations |
| `episode_results.csv` | One row per robot episode (`development_check`: 54, `final_evaluation`: 360) |
| `method_condition_summary.csv` | Task success, mean motion time, cost per successful task, views, wrong stops, budget-exhausted errors per stage, method and condition, with object-clustered 95% intervals |
| `paired_comparisons.csv` | Same-scene differences. Development: matrix against online reranking, both against original PPO. Final: the comparisons of the manifest |
| `stop_and_reranking_diagnostics.csv` | Termination reasons, wrong stops, recovery from a wrong FRONT prediction, views changed by reranking, fallbacks |
| `overhead_and_safety.csv` | Planner calls before the move, wall time by component, motion failures, contacts, minimum clearance |
| `reliability_reference.csv` | Task success per condition against the reference (Normal ≥ 0.95, shifted conditions within 5 points of Normal) |
| `task_success_motion_cost.png`, `motion_views_overhead.png` | Figures (final evaluation) |
| `provenance.json` | Fingerprints, episode counts and invocations of both stages |

Stages in the tables:

| `stage` | Objects | What it is |
| --- | --- | --- |
| `development_check` | 6 policy_val, start 0 | Three PPO methods, 18 scenes each. **Used for the matrix decision** |
| `final_evaluation` | 30 final_test, start 0 | F0 to F3, 90 scenes each, one run. **Final result** |

Methods:

| Role | Name | Selector | STOP |
| --- | --- | --- | --- |
| F0 | `fixed_risk_cost` | Fixed Sequence (CLOSER, TOP, BACK, LEFT, RIGHT) | Risk-Cost, 0.10 per planned second |
| F1 | `ppo_entropy` | Frozen v3 PPO-BC-NoSTOP | Entropy ≤ 0.70 |
| F2 | `ppo_risk_cost` | Frozen v3 PPO-BC-NoSTOP | Risk-Cost |
| F3 | `ppo_online_rerank` | PPO-BC-NoSTOP + robot-time reranking, 1.0 per second, planned seconds of every candidate (stage 3C's `c5_ppo_w1.00`) | Risk-Cost |
| — | `ppo_matrix_rerank` | The same reranking with the stage-3C matrix as ranking cost. Development only; rejected | Risk-Cost |

Both STOP rules apply from the second view on. `fixed_risk_cost` and `ppo_risk_cost` are stage 3C's `c0_fixed`
and `c4_ppo`; `ppo_entropy` is stage 3B's `control_ppo_entropy`.

## Reproduce

```
python scripts\r2_phase3_stage3d_final_evaluation.py audit
python scripts\r2_phase3_stage3d_final_evaluation.py logcheck
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3d_final_evaluation.py run --stage smoke
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3d_final_evaluation.py run --stage dev --conditions normal
python scripts\r2_phase3_stage3d_final_evaluation.py decide
python scripts\r2_phase3_stage3d_final_evaluation.py freeze
git add docs\results\r2_phase3_stage3d\final_manifest.json && git commit
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3d_final_evaluation.py run --stage eval --conditions normal
python scripts\r2_phase3_stage3d_analysis.py
python -m pytest -q tests\test_r2_phase3_stage3d.py
```

Each robot stage is run once per condition (`normal`, `low_light`, `partial_occlusion`), one Isaac Sim process
each, one after the other. `logcheck` needs the stage-3C episode logs in `outputs/r2_phase3_stage3c/`. `freeze`
refuses to overwrite an existing manifest, and `run --stage eval` refuses to start unless the manifest is frozen,
matches the configuration and is committed. Episode logs and images are in `outputs/r2_phase3_stage3d/<stage>/`
(not in git).

Configuration: `configs/r2_phase3_stage3d_final_evaluation.yaml`.

Rendering is not bit-reproducible: a new run gives slightly different images, and a decision near a threshold
can change. The final evaluation was run once and was not repeated.
