# R2 Phase 3 stage 3C: results

Main report: [`docs/r2_phase3_stage3c_cost_aware_selection.md`](../../r2_phase3_stage3c_cost_aware_selection.md).

Closed-loop Panda episodes in the stage-2 scenes. Every method is a view selector with the stage-3B endpoint
feasibility mask and the frozen stage-3B risk-cost STOP (0.10 per second, from the second view). The final
test was not read.

## Files

| File | Content |
| --- | --- |
| `experiment_manifest.json` | Frozen before the evaluation: selected weights, relative screening, the PPO training gate and its inputs, the cost matrix, checkpoint hashes, the list of methods run, budgets |
| `pilot_screening.json`, `pilot_grid.csv` | Pilot (108 development scenes): every grid weight, which weights went on, C7 promotion |
| `development_selection.csv` | The methods that have all 216 development scenes, with the selection and screening columns |
| `checkpoint_audit.json` | PR #17 Robot-Cost BC checkpoint: hash, compatibility checks, bit-identical retraining |
| `ppo_training.json` | The conditional PPO experiment: reward change, calibration, both runs, offline policy_val metrics |
| `episode_results.csv` | One row per robot episode of every stage |
| `method_condition_summary.csv` | Task success, mean motion time, cost per successful task and secondary metrics per stage, method and condition, with object-clustered 95% intervals |
| `paired_comparisons.csv` | Same-scene differences: reranking against the frozen selector, Robot-Cost BC and PPO against the originals and against reranking, every selector against Fixed Sequence and against the cheapest view, repeat run against first run, this session against the stage-3B session (historical) |
| `rerank_stop_diagnostics.csv` | Changed actions, changed STOP decisions on the same state, what followed when a cheaper view kept an episode going, wrong stops, budget-exhausted errors |
| `overhead_and_safety.csv` | Wall time by component, planning added by cost estimation against motion saved, motion failures, contacts, clearances, fallbacks |
| `cost_estimator_diagnostics.csv` | Planned against executed duration, preview against executed plan, the training-object matrix and the PR #17 matrix against the planned durations |
| `cost_matrix_training_objects.csv` | Mean planned seconds per directed view pair on 12 training objects (planning only) |
| `task_success_motion_cost.png`, `cost_per_successful_task.png` | Figures (evaluation) |
| `provenance.json` | Fingerprints, episode counts and invocations of every stage |

Stages in the tables:

| `stage` | Objects | What it is |
| --- | --- | --- |
| `development_pilot` | 18 policy_val, starts 0-1 | All 15 pilot methods, 108 scenes each |
| `development_extension` | 18 policy_val, starts 2-3 | Survivors and controls, 108 scenes each (episode table only) |
| `development_c6` | 18 policy_val, starts 0-3 | Robot-Cost PPO after training (a later session than its controls) |
| `development_216` | 18 policy_val, starts 0-3 | The three above combined, for methods with all 216 scenes. **Used for every decision** |
| `evaluation` | 12 dev_test, starts 0-3 | The frozen methods, 144 scenes each, one session. **Primary result, exploratory objects** |
| `evaluation_repeat` | 12 dev_test, starts 0-1 | The same methods a second time, 72 scenes each |

Methods:

| Name | Selector |
| --- | --- |
| `c0_fixed` | Fixed Sequence (CLOSER, TOP, BACK, LEFT, RIGHT) |
| `c1_bc` | Frozen v3 BC, learned STOP masked |
| `c2_bc_w<λ>` | `c1_bc` with robot-time reranking, weight λ per second |
| `c3_robot_cost_bc` | PR #17 BC trained on the robot-time teacher, learned STOP masked |
| `c4_ppo` | Frozen v3 PPO-BC-NoSTOP |
| `c5_ppo_w<λ>` | `c4_ppo` with robot-time reranking |
| `c6_ppo_robot_cost` | PPO-BC-NoSTOP retrained with the robot-time reward (this stage, one seed) |
| `c7_cheapest` | The feasible unvisited view with the shortest planned move |

## Reproduce

```
python scripts\r2_phase3_stage3c_cost_aware_selection.py audit
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage smoke
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage matrix --conditions normal
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage pilot --conditions normal
python scripts\r2_phase3_stage3c_cost_aware_selection.py screen
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage extend --conditions normal
python scripts\r2_phase3_stage3c_cost_aware_selection.py select
python scripts\r2_phase3_stage3c_train_ppo.py --reward original
python scripts\r2_phase3_stage3c_train_ppo.py --reward robot_cost
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage c6dev --conditions normal
python scripts\r2_phase3_stage3c_cost_aware_selection.py select
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage eval --conditions normal
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3c_cost_aware_selection.py run --stage repeat --conditions normal
python scripts\r2_phase3_stage3c_analysis.py
python -m pytest -q tests\test_r2_phase3_stage3c.py
```

Each robot stage is run once per condition (`normal`, `low_light`, `partial_occlusion`), one Isaac Sim process
each; start only one process per stage and condition. The two training commands are needed only when the first
`select` records the gate as `train`; the second `select` then freezes the manifest. `audit` takes
`--reproduction <path>` to compare a retrained copy of the PR #17 checkpoint (retrain it with
`scripts/run_r2_cost_rsi.py` on `feature/r2-cost-rsi`). Episode logs and images are in
`outputs/r2_phase3_stage3c/<stage>/` (not in git); the Robot-Cost BC and Robot-Cost PPO checkpoints are in
`outputs/` too and are identified by the SHA-256 in the manifest.

Configuration: `configs/r2_phase3_stage3c_cost_aware_selection.yaml` (grids, scene subsets, budgets, screening,
selection, the training gate and its budget, evaluation and repeat schedule; fixed before the pilot).

Rendering is not bit-reproducible. A new run gives slightly different images and decisions near a threshold can
change; the report quantifies this with the repeat run.
