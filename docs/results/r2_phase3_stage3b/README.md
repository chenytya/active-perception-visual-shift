# R2 Phase 3 stage 3B: results

Main report: [`docs/r2_phase3_stage3b_adaptive_stop.md`](../../r2_phase3_stage3b_adaptive_stop.md).

Closed-loop Panda episodes in the stage-2 scenes with an endpoint feasibility mask and several stopping
mechanisms around the frozen view selectors. No model was trained. The final test was not read.

## Files

| File | Content |
| --- | --- |
| `selected_stop_config.json` | Frozen before the evaluation: selected parameters, every method's configuration, the development replay of every method, screening decisions, list of methods run |
| `development_selection.csv` | Every grid value of every candidate family on the development rollouts (pooled and per condition), with the selected value marked |
| `episode_results.csv` | One row per robot episode: development rollouts, development closed-loop check, evaluation (first run), evaluation repeat |
| `method_condition_summary.csv` | Task success, mean motion time, cost per successful task and secondary metrics per stage, method and condition, with object-clustered 95% intervals |
| `paired_comparisons.csv` | Same-scene differences: candidate against its matched control, selectors under the shared stop, repeat run against first run, closed loop against replay, controls against stage 2 (historical) |
| `stop_diagnostics.csv` | How episodes ended, wrong learned and external stops, what followed a refused learned STOP |
| `feasibility_diagnostics.csv` | Scenes with an unreachable view, decisions where the mask removed a view or changed the choice, motion failures |
| `risk_calibration.csv` | The R3 risk estimate against observed errors on robot states |
| `task_success_motion_cost.png`, `cost_per_successful_task.png` | Figures |
| `provenance.json` | Fingerprints of every run, model and configuration hashes |

Stages in the tables:

| `stage` | Objects | What it is |
| --- | --- | --- |
| `development_rollout` | 18 policy_val | Move-only rollouts to the budget, one per selector and scene (robot) |
| `development_replay` | 18 policy_val | Each method replayed on those rollouts (no robot run; used for selection) |
| `development_closed_loop` | 18 policy_val, start 0 | The frozen methods run for real (check of the replay) |
| `evaluation` | 12 dev_test | The frozen methods, first run. **Primary result, exploratory objects** |
| `evaluation_repeat` | 12 dev_test | The same schedule run a second time |
| `stage2_reference` | 12 dev_test | Stage-2 episodes of the same selectors (no mask, earlier session). Historical only |

## Reproduce

```
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3b_adaptive_stop.py run --stage smoke
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3b_adaptive_stop.py run --stage dev --conditions normal
python scripts\r2_phase3_stage3b_adaptive_stop.py select
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3b_adaptive_stop.py run --stage eval --conditions normal
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3b_adaptive_stop.py run --stage repeat --conditions normal
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage3b_adaptive_stop.py run --stage devcheck --conditions normal
python scripts\r2_phase3_stage3b_analysis.py
python -m pytest -q tests\test_r2_phase3_stage3b.py tests\test_stop_rules.py
```

Each robot stage is run once per condition (`normal`, `low_light`, `partial_occlusion`), one Isaac Sim process
each. Start only one process per stage and condition: two processes writing the same stage folder mix their
files. Episode logs and images are in `outputs/r2_phase3_stage3b/<stage>/` (not in git).

Configuration: `configs/r2_phase3_stage3b_adaptive_stop.yaml` (grids, selection rule, screening rule,
reliability reference and tolerances, fixed before the development pilot).
Risk model: `configs/r2_phase3_stage3b_r3_risk_model.json` (R3's file, unchanged).

Rendering is not bit-reproducible. A new run gives slightly different images, and decisions near a
threshold can change; the report quantifies this with the repeat run.
