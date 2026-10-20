# Issue 3 diagnosis: stopping, expert quality and effective data size

User approved 2026-10-08: diagnose why BC v2 regressed before PPO, including
STOP attribution, an always-STOP baseline, teacher correctness and whether the
dataset is too small. This investigation retains all earlier experimental
settings and artifacts. It does not tune against test outcomes or replace a
deployed model.

## Questions and fixed probes

1. On training and validation, where do mistakes terminate: initial confidence,
   later confidence, policy STOP, or four-view exhaustion? Compare full BC seeds
   11/23/37 against always-STOP, the oracle, coverage and random. On validation
   failures that stop early, check whether a remaining legal one-step view could
   repair recognition. This is privileged diagnosis, not policy input.
2. Across archived train/val decision states, does the teacher's selected movement
   improve correctness or only entropy? Count wrong->right, right->wrong,
   wrong->wrong and right->right transitions. For STOP, separate no positive
   entropy gain from gains offset by movement cost. Compare hypothetical
   zero-cost entropy selection and label-aware best one-step views; neither is
   deployed or used to retune this experiment.
3. Measure independent instances, active scenes and action/class concentration;
   compare full BC to always-STOP on exactly the same fixed validation states.
   Inspect fit and validation losses. Probe BC sample scaling using nested
   2/4/6 training instances per class (12/24/36 overall), paired sampling seeds
   101/202/303 with BC seeds 11/23/37. Only six new subset models are needed;
   reuse the original 36-instance models. Keep recognizer, calibration, policy
   architecture/optimizer, validation instances and stop protocol fixed.

The learning curve probes BC demonstration quantity inside the current object
pool. The OOF recognizer stays fixed, so this does not estimate what training a
recognizer on newly collected instances would do. Three paired samples are
descriptive evidence, not independent-population confidence intervals. Do not
resample empty/poor subsets or select a new deployment model after inspection.

## Files and outputs

- `evaluation/stop_diagnostics.py`, `tests/test_stop_diagnostics.py`
- `evaluation/oracle_diagnostics.py`, `tests/test_oracle_diagnostics.py`
- `evaluation/data_diagnostics.py`, `tests/test_data_diagnostics.py`
- `scripts/run_issue3_diagnostics.py`: unified launcher and review artifacts.
- Runtime output: `D:\robot_rl\YCB_Camera_Demo\outputs\issue3_diagnostics_20261008`
  with `stop/`, `oracle/`, `data/`, `overview/` and checked receipts.
- Separate feature branch: `feature/issue3-stop-diagnostics`.

Checks: hand-computable toy transitions and denominators; instance-disjoint
nested subsets; source/checkpoint hashes; no test rollout; independently review
actual aggregate numbers and visual failure examples. Existing v1/v2 source
files remain untouched so their completed runs can still be verified and reused.

## Initial evidence, before diagnostic runs

Validation FRONT has 84/120 groups under the shared entropy threshold. Decision
demonstrations contain 787 states from 36 groups and five objects. Therefore
state/image counts alone substantially overstate independent decision diversity.
This does not yet establish whether object count is the main causal problem.

## Completed evidence

All three probes completed. See [the diagnosis](issue3_diagnosis_zh.md) and
[compact evidence](results/issue3_diagnostics/README.md). Actual combined
launcher reuse preserved all 101 recorded artifact hashes and modification times.
The full local suite passed 219 tests. The final GitHub run is recorded separately
in the runtime directory under `verification/github_ci.json` after pushing.
