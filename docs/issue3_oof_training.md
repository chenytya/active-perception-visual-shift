# Issue #3 — BC v2 with instance-disjoint out-of-fold demonstrations

The v1 classifier recognizes its own training objects confidently, leaving only
29 training scenes / 351 policy decision states. BC v2 replaces TRAIN probabilities
with predictions made by heads that have not seen the corresponding object.
Evaluation continues to use the original full-training ResNet18. The same 512
embedding coordinates are valid because the entire non-FC backbone, including
BatchNorm buffers, is verified identical to the original ImageNet model.

## Fixed experiment

Three outer folds split each class's six training instances into four fitted and
two held-out. Every outer head fits 24 objects and predicts 12. For calibration,
two inner heads fit on one half of those 24 and predict the other half, then swap.
Fit the outer temperature from these inner out-of-fold predictions only. None of
the outer 12 held-out objects participate in training, calibration or selection.
Nine linear heads are trained for a fixed five epochs. No new image collection.

Changing classifier training-set size and calibration can change uncertainty;
the report describes the complete OOF recipe, not a controlled change of one
factor. Outer-held raw/calibrated metrics are post-training diagnostics only.
Validation/test feature/probability arrays are bitwise unchanged. All four BC
variants retain the same optimizer, capacity, seeds, data and action masks.

The first experiment's test set has already been evaluated. All subsequent
selection uses validation; test results are labeled repeated benchmark results.
State counts, starting viewpoints and random seeds do not create extra independent
objects: there are still 36 train, 12 validation and 12 test instances.

## Run and inspect

Double-click `D:\robot_rl\YCB_Camera_Demo\RUN_ISSUE3_OOF.bat`. It calls versioned
source at `D:\robot_rl\ycb-camera-pilot\scripts\run_issue3_oof.py` with
`configs/issue3_oof.yaml`. The launcher uses the existing Python environment and
CPU feature-head training; Isaac Sim does not need to be restarted.

Output root:
`D:\robot_rl\YCB_Camera_Demo\outputs\issue3_bc_oof_v2_20261008`.

- `console.log`, `status.json`: current stage and progress.
- `oof_bank/`: frozen source proof, folds, nine classifier heads, calibration,
  new train probabilities and unchanged validation/test candidates.
- `experiment/`: 12 BC models, best/last checkpoints, demonstrations, complete
  trajectories and shared evaluation summaries. Same shape as the v1 experiment.
- `review/`: scene metadata joins, coverage by class, old/new comparisons,
  confident-error rates, matched baselines and Issue #3 acceptance evidence.
- `issue3_recipe.json`, `delivery.json`, `delivery_complete.json`: settings,
  delivery summary and checked review-artifact receipt.

Same-config reruns validate completed artifacts and reuse them. Changed recipes
need a new output directory. Corrupt completed heads/cache/checkpoints are errors,
not permission to overwrite old results. The v1 output directory remains intact.
The launcher rejects changed BC settings/protected code before evaluation. On
Windows PowerShell 5.1, stderr training logs are displayed as text and process
exit status determines success. A killed run resumes completed heads and durable
BC epochs. Completed reruns validate delivery, cache and pipeline receipts.

Actual v2 results and acceptance: [Chinese completion report](issue3_oof_result_zh.md).

## Issue scope

This completes the offline one-step simulation oracle, demonstrator, four BC
ablations and held-out diagnostics required by Issue #3. The source six-view
images were rendered in Isaac Sim; policy experiments use their deterministic
offline replay. `policy/expert_policy.py::ExpertPolicy` remains explicitly a
legacy numeric-view placeholder; the real oracle is `policy/offline.py::OraclePolicy`.
PPO, live camera motion safety and real-time Isaac performance remain later work.
