# Issue 3 completion: instance-disjoint OOF demonstrations and BC v2

Approved 2026-10-08: user requested the proposed three-fold BC v2 experiment and
completion of Issue #3. Continue autonomously; preserve all v1 outputs and code.

## Objective and fixed design

Address sparse in-sample policy supervision by generating out-of-fold (OOF)
recognizer predictions for the 36 training objects only. Same frozen ImageNet
backbone, observed embeddings, candidate poses, fusion, oracle objective, actions
and four-image budget as v1. Four BC variants x three training seeds. No PPO.

Outer folds: deterministically shuffle each class's six train instance IDs with
seed 20261008, distribute two per fold. Each outer classifier fits 24 instances
(four per class) and predicts the remaining 12 (two per class). Never train,
early-stop or calibrate that classifier using its outer held-out objects.

Calibration uses nested two-fold predictions inside the outer 24 training
instances: split each class's four into two plus two; fit two 12-instance heads,
predict their disjoint inner calibration halves, fit one temperature from those
pooled logits/labels. Fit the outer head on all 24 and apply this temperature to
its 12 held-out objects. This needs nine tiny heads, without rerendering images.
Nested heads see fewer instances than outer heads; report this calibration
distribution mismatch using outer-held training raw/calibrated NLL/ECE/entropy
and confident-error rates as diagnostics only, after head/temperature freezing.
Unchanged validation recognizer probabilities cannot measure this transfer;
episode-final validation ECE can still change with policy-selected views.

Heads are 512->6 Linear, initialized deterministically, AdamW lr=.001, wd=.0001,
batch64, fixed five epochs (no head selection against outer holdout/val/test),
CPU threads4. Reuse raw frozen 512-vectors. Confirm every backbone tensor of the
original selected checkpoint exactly equals the official cached ImageNet weights;
otherwise reject reuse because an instance-trained backbone would leak information.
Record both file hashes and all fitted/held/calibration instance IDs.

Build a new complete FeatureBank: only train probabilities change to OOF results;
all embeddings, camera arrays, ordering, and val/test probabilities stay bitwise
identical to v1. Add per-training-group fold/head provenance. Persist using the
existing feature bank schema and load validation, with a new fingerprint binding
the source bank, OOF code/settings/folds, proof of frozen backbone and artifacts.

Reuse `policy.pipeline.run_pipeline` unchanged on this new bank. Threshold still
selected by the declared validation precision rule (v1 yields 0.7); cost=.05;
same BC optimizer, capacity, epochs, seed set. All baselines and BC evaluation
use the original full-training recognizer. OOF affects training demonstrations
only. Freeze all selected checkpoints before test. Do not tune after viewing test.
The already evaluated test set is a repeated benchmark, not a new untouched test.

## Files and interfaces

- New `policy/oof.py`: `make_instance_folds(groups, seed=20261008)`;
  `verify_frozen_backbone(checkpoint_path, imagenet_path)`;
  `build_oof_bank(source_bank_dir, checkpoint_path, imagenet_path, output_dir,
  config=None) -> FeatureBank`. Public config defaults `seed=20261008,
  head_seed=42, epochs=5, lr=.001, weight_decay=.0001, batch_size=64,
  cpu_threads=4`. No new ML dependencies.
- New `scripts/run_issue3_oof.py`, configs/issue3_oof.yaml and runtime launchers.
- New `evaluation/issue3_report.py`: compare v1/v2, decision-state coverage,
  action distribution, false-confident stops, matched episode deltas, acceptance.
- New focused tests, docs result/acceptance and launch instructions.
- Keep `policy/feature_bank.py`, `policy/pipeline.py`, `policy/train_bc.py` and v1
  data/model artifacts unchanged, so the original launcher remains reproducible.

Runtime root: `D:\robot_rl\YCB_Camera_Demo\outputs\issue3_bc_oof_v2_20261008`.
Subdirectories: `oof_bank/` (folds/heads/cache), `experiment/` (existing full BC
pipeline outputs), `review/` (v1/v2 comparison and acceptance receipts).

OOF checkpoints save model state, fitted IDs, calibration IDs, logits-source IDs,
normalization and temperature, config and hashes. Save per-head metrics/logs.
Cache resume verifies every artifact; completed heads can be reused during
recovery; incompatible recipes and corrupted checkpoints fail without overwriting.

## Test/implementation ledger

- [x] Inspect current Issue #3 and verify clean starting branch.
- [x] Tests first: instance stratification, no target/inner calibration leakage,
  backbone mismatch rejection, val/test bitwise preservation, changed recipes,
  corrupt cache/checkpoint detection and completed/interrupted reuse.
- [x] Implement head fitting, nested calibration, OOF cache and launch command.
- [x] Run real OOF generation; inspect active groups/classes/instances and STOP
  distribution in the completed experiment; report whether coverage improved.
  The launcher proceeded directly into BC after deterministic demonstration generation.
- [x] Run 12 BC jobs and matched evaluation; compare v1/v2 on validation and
  repeated test with costs/Success@K/stop/held-out agreement/regret and ablations.
- [x] Verify demonstrations retain scene/split metadata (joined from group index
  and archived bank), policy observation excludes labels/future information.
- [x] Independent code review, full tests, actual reload/resume, inspect plots.
- [x] Record Issue #3 acceptance evidence and commit/push the feature branch.

GitHub CPU verification runs after push. The final local delivery record in
`verification/github_ci.json` records the exact checked commit, run and result.

## Issue #3 acceptance

Explicit privileged one-step objective; reproducible expert demonstrations with
scene/split provenance; legal observation-only BC actions including STOP; four
matched variants; held-out agreement/regret and normal/shift ablations; legacy
numeric ExpertPolicy documented as a placeholder. Offline bank comes from real
Isaac renders. Live Isaac latency/collision handling and PPO are outside #3.
Do not claim implementation is merged or the GitHub issue closed merely because
the local acceptance checks pass.
