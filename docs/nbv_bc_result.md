# First BC experiment — 2026-10-08

## Completed run

Source branch: `feature/nbv-behavioral-cloning`, based on the trained ResNet branch.
Outputs: `D:\robot_rl\YCB_Camera_Demo\outputs\nbv_bc_seedset_v1`.
This is Phase 1 behavioral cloning. PPO is not implemented.

- Frozen cache: 1200 groups / 7200 views; train 720, validation 120, test 360.
- Four BC variants, seeds 11/23/37: all 12 runs completed.
- Evaluation: 12000 episodes (3000 validation, 9000 test), from 25 method/seed
  combinations. Repeated episodes are not new independent object instances.
- Validation-selected entropy threshold: 0.7 nats. It accepts 524/720 individual
  validation views at empirical accuracy 95.42%. This does not establish a
  confidence guarantee under shift or after multi-view fusion.
- Settings and checkpoint hashes were frozen before test evaluation.

## Test results

Full BC, mean across three training seeds; error is sample standard deviation:

- Normal, unseen instances: **91.94% +/- 0.48 pp**, **1.37 views**, Success@4 81.39%.
- Low light: **79.17% +/- 1.67 pp**, **1.34 views**, Success@4 71.39%.
- Occlusion: **77.78% +/- 1.73 pp**, **2.01 views**, Success@4 54.17%.

Random (10 seeds): 91.42%, 77.58%, 80.83% accuracy in the same condition order.
Coverage: 90.83%, 77.50%, 81.67%. FRONT only: 91.67%, 73.33%, 58.33%.
Entropy oracle: 91.67%, 77.50%, 70.00%. It optimizes entropy and movement, so it
is not an accuracy upper bound. Full BC reduces views but does not dominate
baseline accuracy, especially with occlusion. Do not choose a variant using these
test results and present a later result on this set as untouched final testing.

## Training limitation

Only **29/720 training groups** require an action under the shared confidence
rule: **351 decision states**, covering **12/36 training instances** and four
classes (mug, can, camera, laptop). All training bottle/bowl groups stop at FRONT.
Validation has 787 states from 36 groups / five instances. ResNet is much more
confident on its own training instances, producing a sparse, shifted BC dataset.

Training action counts: LEFT 65, RIGHT 59, TOP 25, BACK 12, CLOSER 150, STOP 40.
Validation STOP occurs 347/787 times. Minimum validation cross entropy selects
epoch 1 for eleven models and epoch 2 for full seed 37; later epochs overfit.
Full BC validation expert agreement by seed: 40.79%, 32.40%, 26.05%.

This is a reproducible initial baseline. Before a strong PPO comparison, improve
decision-state coverage using training/validation data and specify reward/STOP
incentives. Preserve this baseline and disclose that the test set was evaluated.

## Verification and artifacts

- **150 local tests passed**, including the CUDA recognizer regression.
- Tiny real pipeline verifies selection is frozen before test rollouts.
- Resuming after a durable epoch matches uninterrupted weights exactly.
- Missing last checkpoint with prior artifacts is rejected without overwriting.
- Relaunching the actual completed run verified all hashes and reused 12 models.
- Pair checks cover position, radius, orientation, intrinsics, object transform
  and resolution. Budget is four observations; STOP adds no image.
- Comparison and real trajectory previews were visually inspected.
- `reports/metrics.csv/json`, `seed_summary.csv/json`, `per_instance.csv/json`,
  `paired_shift_drops.csv/json`, plus `episodes.jsonl` preserve the full evidence.
  Post-action oracle diagnostics never enter policy inputs.
- `reports/policy_comparison.png`, `bc_learning_curves.png`, `episode_previews.png`
  show comparisons, learning curves and actual success/failure trajectories.

Pipeline elapsed time was about 8.67 seconds once the frozen cache was available;
feature extraction and verification are separate. Training is short because the
MLP sees only 351 decision states. Timing does not establish data sufficiency.

See [architecture and launch instructions](nbv_bc_training.md).
