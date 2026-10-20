# Diversity v3 — object-diversity expansion plan (2026-10-19)

Goal: test whether more unique 3D objects improve unseen-instance recognition and change
the ranking of the fixed sequence, Full BC and PPO, with a final test set that no
decision has touched.

## Target composition

| Split | Objects per class | Objects | Source |
| --- | ---: | ---: | --- |
| train | 12 | 72 | 36 v2 train + 36 new |
| validation | 3 | 18 | 12 v2 validation + 6 new |
| development benchmark | 2 | 12 | the v2 test objects, unchanged (repeated benchmark) |
| final test | 5 | 30 | new, untouched until every selection is frozen |
| **total** | 22 | **132** | 60 v2 + 72 new |

The v2 manifests, renders and results are not modified. The new manifest is
`assets/frozen_assets_diversity_v3.json` (copy in `data/manifests/diversity_v3/`).

## Asset acquisition (approved by the user)

- Pool: the local Objaverse-LVIS annotation pool (`objaverse_catalog/candidate_annotations.json`),
  excluding the 80 v2 candidates. Only CC BY 4.0 and CC0 models (the dataset is CC BY 4.0),
  static, not age-restricted.
- 107 shortlisted GLBs (374 MB, approved as about 250 MB plus about 125 MB for bowls) were
  downloaded to a separate folder `assets/objaverse_diversity_v3/` with SHA-256 receipts,
  converted with the unchanged v2 converter settings to `assets/usd_diversity_v3/`, and
  previewed with the unchanged v2 preview mode.
- Automatic screening: an identical geometry signature to any v2 candidate rejects the new
  model (retexture leakage); identical signatures within the new pool keep one; malformed USD
  (empty meshes) is rejected.
- Visual review of six-view previews with the v2 acceptance checks: correct category, single
  object, upright pose, valid material, complete target visible, view-dependent features, laptop
  lid fixed. Plain white or transparent models that are almost invisible against the grey
  background are rejected unless their silhouette is clearly distinct, to avoid many
  near-identical low-contrast objects.

## Families and splits

`family_id` groups objects that must not be split: identical geometry signature, the same
author (conservative: one author's models often share a style or a capture pipeline), and
explicit links for course-assignment series with the same title. New objects whose author or
family already exists in v2 inherit that v2 object's split constraint. Splits are assigned per
class by family with a fixed seed, filling final test (5), validation (1) and train (6).

## Protocol (frozen, user decision)

The v4 rule is reused without re-selection: mean fusion of calibrated probabilities,
0.7 nat entropy threshold, two observations before the confidence stop, four-view budget,
FRONT first, oracle cost weight 0.05, BC teacher cost 0, utility cost weight 0.02. Only the
temperature is refitted, on validation, for the retrained recognizer.

## Compatibility changes (not protocol changes)

- `policy.oof.make_instance_folds` accepted exactly six training objects per class; it now
  accepts any multiple of three (6 per class reproduces the old folds exactly).
- Paired-shift metrics only paired the `test` split; they take the split to pair.
- Training and the bank accept several prepared supplements, and a supplement may contain
  normal-light images of new objects (it may never duplicate a primary image).
- A `final_test` split exists in prepared caches and banks, behind an explicit guard.

## Final-test protection

- Final-test renders go to their own output folder and prepared cache.
- `PreparedImageDataset(..., "final_test")` and `FeatureBank.for_split("final_test")` raise
  unless `allow_final_test=True`.
- Training, calibration, protocol, BC and PPO stages assert that no group or row belongs to a
  final-test object (by split label and by instance ID from the manifest).
- The final evaluation runs only through `run_shift_pipeline.py --stage final --allow-final-test`,
  and only if the development benchmark has written `selection_frozen.json`; it re-hashes the
  recognizer, calibration, protocol and every policy checkpoint against that receipt.

## Retraining (only what matters)

ResNet18 recognizer (same augmentation, two-stage recipe, validation-only temperature), Full BC
only (three seeds), PPO with the v4 configuration (200 updates, three seeds). No historical BC
ablations, no PPO hyperparameter search.

## Evaluation

Methods: FRONT only, random (3 seeds), coverage, fixed CLOSER→TOP→BACK, one-step oracle,
Full BC (3 seeds), PPO (3 seeds). Same scenes, starts, recognizer, budget, stop rule, cost and
seeds for all methods.

- A. Development benchmark: the 12 v2 test objects (repeated benchmark; compared with v4).
- B. Final test: the 30 new objects, run once after everything is frozen.

Reported: accuracy, macro-F1, per-class accuracy, views, Success@1/2/4, normalized cost,
unresolved rate, ECE, NLL, Full BC expert agreement, oracle regret, PPO-vs-BC utility,
mean ± sample SD, per-instance accuracy distribution, objects wrong from every view, objects
correct from at least one view, and the six-view ceiling.
