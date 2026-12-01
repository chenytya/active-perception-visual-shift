# Diversity v3 — results (2026-10-19)

The development plan is archived outside this public release. Output tree:
`D:\robot_rl\YCB_Camera_Demo\outputs\diversity_v3_run_20261019`; new renders in
`outputs\diversity_v3_trainval_20261019` and `outputs\diversity_v3_final_test_20261019`.
Compact evidence: [docs/results/diversity_v3/](results/diversity_v3/README.md).

The development benchmark (the 12 v2 test objects) has been evaluated many times before and is a
repeated benchmark. The 30 final-test objects were rendered for this experiment, never used for
any decision, and evaluated once, after `benchmark/selection_frozen.json` was written.

## Bottom line

- **More object diversity improves recognition of unseen objects.** On the same 30 untouched
  objects, the v4 models reach 83.2 / 85.6 / 80.6% single-view accuracy (normal / low light /
  occlusion) and the diversity-v3 models reach 90.1 / 90.7 / 89.8%. Every method gains 4.0 to
  10.3 points of episode accuracy. All 21 method × condition differences are positive, and 9
  have object-bootstrap 95% intervals that exclude zero. The six-view ceiling rises to 100% on
  both test sets.
- **On the development benchmark the ranking is unchanged from v4.** The fixed
  CLOSER→TOP→BACK sequence is the most accurate method (99.2 / 100 / 100%). It also has
  significantly higher utility than Full BC in all three conditions.
- **On the 30-object final test, Fixed, Full BC and PPO cannot be separated.** BC is 1.6 and
  1.3 points more accurate than Fixed under normal light and occlusion. Fixed has the higher
  utility under low light. No BC − Fixed interval excludes zero. Random view selection is the
  most accurate method in every condition (95.2–95.6%); it costs more movement, and it beats BC
  significantly only under occlusion.
- **PPO did not beat Full BC.** Retrained PPO learned to stop after the first view, which cost
  7–8 points of validation accuracy. Validation utility fell on every seed, from about 0.95 at
  update 0 to 0.91 by update 200. Validation selection therefore kept update 0, the BC
  initialization, for all three seeds, so PPO is identical to BC in every episode.
- **Learned view selection did not become more useful with more diversity.** The gain came
  through the recognizer. Compared with the scene-blind fixed sequence, BC is no better than
  it was with the v4 models.

## Data

### Composition (132 objects)

| Split | Per class | Objects | Source | Starts per object |
| --- | ---: | ---: | --- | ---: |
| train | 12 | 72 | 36 v2 train + 36 new | 20 |
| validation | 3 | 18 | 12 v2 validation + 6 new | 10 |
| development benchmark | 2 | 12 | the v2 test objects, unchanged | 10 |
| final test | 5 | 30 | new | 10 |

- **Manifest.** `YCB_Camera_Demo/assets/frozen_assets_diversity_v3.json`, copied into
  [data/manifests/diversity_v3/](../data/manifests/diversity_v3/). The v2 manifests, renders
  and results are unchanged.
- **New objects.** All 72 come from the local Objaverse-LVIS annotation pool (CC BY 4.0 or CC0)
  and exclude every v2 candidate.
- **Download.** 107 GLBs, 374 MB, downloaded with the user's approval and kept with SHA-256
  receipts.
- **Review.** 111 records were reviewed and 72 accepted, 12 per class, in
  [qa_review.json](../data/manifests/diversity_v3/qa_review.json). Of the 39 rejections, 5 were
  automatic:
  - three shared a geometry signature with a v2 model;
  - one duplicated another new model's geometry;
  - one had a malformed USD with an empty mesh.

  The other 34 were rejected on visual review for these reasons:
  - near-invisible white or transparent models, or redundant plain low-contrast variants;
  - multi-object scenes;
  - untextured archaeology scans;
  - wrong category or broken shapes;
  - tilted poses;
  - one wrong scale;
  - one re-upload of unclear provenance.

### Families and splits

- **Families.** 128 `family_id`s. Families unite identical geometry signatures, models by the
  same author (any pair involving a new object), and one explicit link for a course-assignment
  series.
- **Multi-member families.** The three such families (two bottles, three bowls, two cameras)
  were all forced into train. Every validation and final-test object is therefore an
  independent singleton.
- **Split seed.** New objects were assigned per class by family with seed 20261019.
- **Validator.** `validate_manifest` checks class balance, v2 roles, and disjointness of
  identity fields and families across splits.
- **One documented exception.** Author rla-archaeology has one v2 validation object and one v2
  test object. This predates this experiment, and the v2 roles were kept.

### Renders and quality checks (Isaac Sim 6.1.0, unchanged v2 renderer)

- **Pilot.** One train object per class, two starts, all three conditions. It passed scale,
  labels, pairing, leakage and six-view visibility (216/216 views) before full collection.
- **Rendering.** One Isaac session per class, because a single session runs out of RTX
  descriptors after about 55 assets.

| Group | Objects | Groups | Images | Labels correct | Scale errors | Split leakage | Pairs (low light / occlusion) | Views without visible object |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| new train + validation | 42 | 2,340 | 14,040 | 14,040 | 0 | 0 | 780 / 780 | 6 |
| final test | 30 | 900 | 5,400 | 5,400 | 0 | 0 | 300 / 300 | 0 |

The six flagged views are all from training objects under normal light: five views of a clear
glass beer mug and one of a wine bottle. In each, the object covers less than 0.05% of pixels
against the grey background. They were kept, because they are valid but low-contrast training
views.

Totals used by this experiment:

| Images | Groups | Of which |
| --- | --- | --- |
| 36,720 | 6,120 | v2: 7,200 (all normal-light train / val / dev views + paired dev shifts); v4 real shifts of v2 train/val: 10,080; new: 19,440 |
| recognizer training | 25,920 images | 72 objects × 20 starts × 3 conditions × 6 views |
| recognizer validation | 3,240 images | 18 objects × 10 starts × 3 conditions × 6 views |
| development benchmark | 360 groups | 12 objects × 10 starts × 3 conditions |
| final test | 900 groups | 30 objects × 10 starts × 3 conditions |

## Final-test protection (what was enforced)

1. **Separate storage.** Final-test renders live in their own output folder. They are prepared
   into `final_test_cache` only by the final stage.
2. **Access guards.** `PreparedImageDataset(..., "final_test")` and
   `FeatureBank.for_split("final_test")` raise `FinalTestAccessError` unless they are called with
   `allow_final_test=True`. Recognizer training refuses any final-test instance ID. Its recipe
   records the 30 excluded IDs. The protocol, BC and PPO stages assert, by split label and by
   manifest ID, that no final-test object is present.
3. **Freeze before access.** The development benchmark wrote `selection_frozen.json` first. It
   records the recognizer checkpoint, the calibration, the protocol and all policy checkpoint
   hashes, plus `final_test_evaluated: false`. Freeze SHA-256: `a5e3657a…`.
4. **Deliberate single run.** `run_shift_pipeline.py --stage final --allow-final-test`
   re-hashed everything against the freeze and ran once: 7 methods, 900 groups, 11,700 episodes.
   `--stage all` never includes the final stage. The command line rejects `--stage final`
   without the flag, and rejects the flag with any other stage.
5. **Reference afterwards, no selection.**
   [`eval_reference_on_final_test.py`](../scripts/eval_reference_on_final_test.py) evaluated the
   frozen v4 run on the same final test as a reference, only after step 4. Nothing was trained
   or selected from it.

## Training (selected on validation only)

| Item | Result |
| --- | --- |
| Recognizer | ResNet18, unchanged recipe and augmentation. Early stop at epoch 16, best epoch 9. Validation single-view accuracy 90.19% on 3,240 mixed-condition images (macro-F1 90.18). Temperature 2.20 (NLL 0.450 → 0.327, ECE 0.048 → 0.022). No test image evaluated. |
| Protocol | The v4 rule, frozen and not re-selected: mean fusion, 0.7-nat stop, two views before the confidence stop, four-view budget, FRONT first. Only the temperature was refitted. |
| Full BC | 3 seeds. 7,213 train and 3,815 validation decision states from instance-disjoint OOF teachers. Validation agreement with the teacher is 0.33 / 0.28 / 0.27, with best epochs 2 / 1 / 1. |
| PPO | v4 configuration: 200 updates × 256 episodes, three seeds trained in parallel processes. Validation utility at update 0 was 0.956 / 0.946 / 0.955. The best later evaluation was 0.938 / 0.923 / 0.921, and update 200 reached 0.911 / 0.914 / 0.911. The policy drifted toward stopping after the first view: validation views 2.3 → 1.0–1.15, wrong policy stops 1–8 → 44–58, accuracy 97.8–98.9% → 91.1–91.7%. Selected update 0 for every seed. |

The v4 validation accuracy (87.18% on 2,160 images) came from a different, smaller validation
set and is not comparable.

## A. Development benchmark (12 v2 test objects, repeated), v4 → diversity v3

Accuracy in %. Three-seed methods show mean ± sample SD. Same 120 paired scenes per condition.

| Method | Normal | Low light | Occlusion | Utility v3 (N / L / O) |
| --- | --- | --- | --- | --- |
| FRONT only | 91.67 → 95.83 | 88.33 → 95.83 | 86.67 → 95.83 | .958 / .958 / .958 |
| Random | 91.94 → 98.61 ± 0.96 | 94.72 → 99.17 ± 0.00 | 91.94 → 98.33 ± 0.83 | .955 / .960 / .951 |
| Coverage | 91.67 → 95.83 | 90.00 → 98.33 | 91.67 → 97.50 | .915 / .940 / .930 |
| **Fixed CLOSER→TOP→BACK** | 92.50 → **99.17** | 95.83 → **100.00** | 93.33 → **100.00** | **.979 / .988 / .987** |
| One-step oracle | 91.67 → 96.67 | 90.00 → 97.50 | 90.00 → 95.83 | .963 / .973 / .954 |
| Full BC | 91.67 → 96.67 ± 0.83 | 93.33 → 99.44 ± 0.96 | 90.28 → 98.61 ± 0.48 | .935 / .967 / .947 |
| PPO | 91.67 → 96.67 ± 0.83 | 94.17 → 99.44 ± 0.96 | 91.11 → 98.61 ± 0.48 | .935 / .967 / .947 |

- **Recognizer.** Single-view accuracy rose from 88.9 / 90.6 / 87.6% to 95.1 / 95.8 / 95.0%. The
  six-view ceiling rose from 99.2 / 100 / 96.7% to 100% in every condition. No object is wrong
  from all six views.
- **Fixed vs BC.** Object-bootstrap differences in utility are −4.5 [−10.2, −1.2], −2.2
  [−3.4, −1.0] and −4.1 [−7.1, −2.2] points (×100), all significant. BC also has a lower
  normal-light utility than FRONT only (−2.4 [−3.5, −1.2]), because it moves at a cost while
  FRONT is already right 95.8% of the time.

## B. Final test (30 untouched objects)

Accuracy in %, with mean views, normalized movement cost and utility. Random, BC and PPO show
mean ± sample SD over three seeds.

| Method | Normal | Low light | Occlusion | Views (N/L/O) | Cost (N/L/O) | Utility (N/L/O) |
| --- | --- | --- | --- | --- | --- | --- |
| FRONT only | 90.67 | 91.67 | 86.67 | 1.00 | 0 | .907 / .917 / .867 |
| **Random** | **95.33 ± 0.33** | **95.22 ± 0.96** | **95.56 ± 1.35** | 2.34 / 2.29 / 2.45 | 1.82 / 1.75 / 1.96 | .917 / .917 / **.916** |
| Coverage | 92.33 | 94.33 | 94.00 | 2.28 / 2.24 / 2.35 | 2.46 / 2.40 / 2.59 | .874 / .895 / .888 |
| Fixed CLOSER→TOP→BACK | 92.67 | 94.67 | 93.00 | 2.24 / 2.20 / 2.45 | 0.80 / 0.75 / 1.06 | .911 / **.932** / .909 |
| One-step oracle | 91.67 | 93.33 | 90.00 | 1.42 / 1.36 / 1.60 | 0.38 / 0.37 / 0.68 | .909 / .926 / .886 |
| Full BC | 94.22 ± 0.84 | 94.44 ± 0.38 | 94.33 ± 0.88 | 2.20 / 2.18 / 2.35 | 1.45 / 1.23 / 2.01 | .913 / .920 / .903 |
| PPO (= Full BC) | 94.22 ± 0.84 | 94.44 ± 0.38 | 94.33 ± 0.88 | 2.20 / 2.18 / 2.35 | 1.45 / 1.23 / 2.01 | .913 / .920 / .903 |

- **Recognizer on the final test.** Single-view accuracy 90.1 / 90.7 / 89.8%. The six-view
  ceiling is 100% in every condition: 30 of 30 objects are correct from at least one view, and
  none is wrong from all six.
- **One-step oracle.** It uses privileged access to future views and a cost weight of 0.05, so
  its stop is greedy and not an upper bound.
- **Full metrics.** Macro-F1, Success@1/2/4, unresolved rate, ECE, NLL, agreement with the
  one-step oracle and oracle regret appear in the tables at the end of this document and in
  `final_test_conditions.csv`.

### Same 30 objects: v4 models against diversity-v3 models

Each run uses its own frozen recognizer, temperature, rule and policies. Values are the
diversity v3 − v4 accuracy difference in points, with an object-level paired bootstrap 95%
interval (* excludes zero).

| Method | v4 accuracy (N / L / O) | Normal | Low light | Occlusion |
| --- | --- | --- | --- | --- |
| FRONT only | 84.00 / 86.00 / 76.33 | +6.67 [+0.33, +14.00] * | +5.67 [−0.34, +13.33] | +10.33 [+2.67, +19.33] * |
| Random | 86.78 / 89.78 / 87.56 | +8.56 [+0.44, +18.00] * | +5.44 [−1.56, +13.67] | +8.00 [+0.56, +16.56] * |
| Coverage | 84.67 / 89.00 / 85.33 | +7.67 [−3.67, +19.67] | +5.33 [−3.00, +15.00] | +8.67 [−0.67, +19.00] |
| Fixed | 88.67 / 87.67 / 84.67 | +4.00 [−1.67, +10.00] | +7.00 [+1.00, +14.00] * | +8.33 [+1.33, +16.67] * |
| One-step oracle | 85.67 / 86.67 / 81.00 | +6.00 [+0.67, +12.00] * | +6.67 [−0.33, +15.00] | +9.00 [+1.67, +17.33] * |
| Full BC | 88.22 / 88.56 / 85.67 | +6.00 [−0.34, +13.44] | +5.89 [−2.33, +15.78] | +8.67 [+1.56, +17.11] * |
| PPO | 88.56 / 89.22 / 86.44 | +5.67 [−0.44, +12.78] | +5.22 [−3.78, +15.22] | +7.89 [−0.00, +16.44] |

- **Recognizer.** The v4 six-view ceiling on these objects is 96.3 / 99.0 / 96.3%. One mug is
  wrong from all views under occlusion, against 100% for diversity v3.
- **Where the gain is concentrated.** Most objects are already perfect in both runs, so the gain
  comes from a few hard objects and the intervals are wide.
- **The clearest single change.** The "Айс Tea" bottle went from 0–20% under every v4 method and
  condition to at least 50% in 17 of 21 v3 method × condition cells.

### Paired comparisons within the final test

A − B in points: accuracy, and utility × 100. Object-level paired bootstrap: seed-averaged
per-object values, 10,000 resamples of the 30 objects, percentile 95% interval, no
multiple-comparison correction. `final_test_method_bootstrap.csv` holds the full set.

| A − B | Accuracy N | Accuracy L | Accuracy O | Utility N | Utility L | Utility O |
| --- | --- | --- | --- | --- | --- | --- |
| BC − Fixed | +1.56 [−0.67, +4.67] | −0.22 [−4.11, +3.67] | +1.33 [−2.11, +5.67] | +0.24 [−1.99, +3.35] | −1.17 [−5.16, +2.88] | −0.57 [−4.01, +3.60] |
| PPO − BC | 0 (identical) | 0 | 0 | 0 | 0 | 0 |
| Random − BC | +1.11 [−0.33, +2.89] | +0.78 [−0.44, +2.44] | **+1.22 [+0.22, +2.89]** | +0.37 [−1.09, +2.05] | −0.27 [−1.58, +1.42] | **+1.32 [+0.25, +2.91]** |
| Random − Fixed | +2.67 [−0.11, +6.45] | +0.56 [−2.89, +4.33] | +2.56 [−0.33, +6.78] | +0.61 [−2.07, +4.51] | −1.44 [−4.86, +2.32] | +0.75 [−2.02, +4.93] |
| BC − Coverage | +1.89 [−2.00, +7.00] | +0.11 [−2.22, +2.33] | +0.33 [−1.00, +2.00] | **+3.91 [+0.05, +9.17]** | **+2.47 [+0.22, +4.59]** | **+1.49 [+0.16, +3.28]** |
| BC − FRONT | **+3.56 [+1.44, +6.00]** | +2.78 [−0.44, +6.67] | **+7.67 [+3.67, +12.33]** | +0.65 [−1.32, +2.95] | +0.32 [−3.02, +4.29] | +3.64 [−0.32, +8.19] |
| Fixed − FRONT | +2.00 [−1.33, +5.33] | +3.00 [−1.33, +7.33] | **+6.33 [+1.33, +11.67]** | +0.41 [−2.73, +3.38] | +1.50 [−2.90, +5.69] | +4.21 [−0.51, +9.11] |

The v4 models on the same 30 objects give a useful contrast:

- Fixed has higher utility than BC under normal light, −1.71 [−2.90, −0.72] for BC − Fixed.
- PPO has higher utility than BC under normal light and low light: +0.83 [+0.17, +1.68] and
  +0.88 [+0.20, +1.97].

`final_test_reference_method_bootstrap.csv` holds these.

### Hard objects and per-object distribution

- **Objects that drag accuracy down.** In the final test, four objects fall below 50% accuracy
  for some method and condition:
  - a coffee mug: 10–47% under normal light, for every method;
  - a "Dharma" tin can: 20% for BC under low light and occlusion, 0% for coverage everywhere;
  - a cyberpunk laptop: 37–40% under low light;
  - the "Айс Tea" bottle: 0% for the fixed sequence under occlusion.
- **Comparison with v4.** With the v4 models, eight final-test objects fall below 50%. Two of
  them, the "Айс Tea" bottle and the coffee mug, are at 0–30% for every method and condition.
- **Weakest classes on the final test.** Mug (BC 84.7% under normal light), can (84.0% under low
  light and occlusion) and laptop (87.3% under low light). Bowl and camera are at 98–100%.
- **Single-object influence.** This is the largest change in condition accuracy from leaving
  one object out. It is up to 4.17 points on the 12-object development benchmark (BC 3.33) and
  1.7–3.3 points on the 30-object final test (BC 2.2–2.6). Each object weighs 8.3% versus 3.3%.

### PPO vs Full BC

| | Development (seed-paired utility PPO − BC) | Final test | Validation |
| --- | --- | --- | --- |
| Diversity v3 | 0 / 0 / 0 (identical checkpoints) | 0 / 0 / 0 | 0 |
| v4 models (same final test) | — | +0.8 / +0.9 / +1.3 (object bootstrap; the first two exclude zero) | — |

- **v4 PPO.** It had selected updates 0, 10 and 20.
- **Diversity-v3 PPO.** Every evaluated update after 0 had lower validation utility. The cause
  is not extra movement: PPO learned to stop after the first view and save the movement cost.
  On this validation set, which is near ceiling (BC 98.5 / 96.5 / 98.5%), the policy loses
  7–8 points of accuracy that way.
- **Likely cause.** PPO trains on the training-split bank. Its probabilities come from
  instance-disjoint out-of-fold heads, but those heads sit on embeddings from a backbone trained
  on the same objects. There, the FRONT view alone is correct for 97.3% of groups, at a
  mean entropy of 0.07 nats. On validation the same figures are 88.9% and 0.37 nats. Stopping
  after one view therefore looks almost free during training. No PPO hyperparameter search or
  reward change was run, as the spec says.
- **Evidence.** `ppo_validation_curve.csv` holds all 21 evaluations per seed.
- **Verdict.** PPO is reported as not better than BC.

## Research questions

1. **Does increased object diversity improve unseen-instance recognition?** Yes. On the 30
   untouched objects, single-view accuracy rises by 5.2–9.2 points. The six-view ceiling reaches
   100%, and every method's episode accuracy rises by 4.0–10.3 points. Development-benchmark
   results move the same way. The improvement is clearest under occlusion. Two caveats apply:
   - more objects also meant more training images (25,920 against 12,960), and the experiment
     does not separate the two;
   - the bootstrap intervals are wide, because most objects are already correct in both runs.
2. **Does the ranking between Fixed Sequence, Full BC and PPO change?** On the repeated
   development benchmark, no: Fixed is first, and significantly so on utility, while PPO equals
   BC. On the untouched final test the clear ranking disappears. BC and Fixed are within noise
   in both directions: BC is slightly more accurate under normal light and occlusion, and Fixed
   has slightly better utility under low light. PPO equals BC. The fixed sequence does not
   significantly beat BC on new objects. Neither do the learned policies beat it.
3. **Does learned next-best-view selection become more useful with higher object diversity?**
   No evidence of that.
   - Against Fixed, BC's utility difference on the final test moves from −1.7 / +0.4 / −0.7 with
     v4 to +0.2 / −1.2 / −0.6 with v3, both inside noise.
   - BC's gain over FRONT only is about the same: +4.2 / +2.6 / +9.3 accuracy points with v4,
     +3.6 / +2.8 / +7.7 with v3. A better recognizer leaves less for extra views to fix.
   - PPO lost its small v4 edge over BC.
   - BC still agrees with its teacher on only 27–33% of validation decisions.
4. **How do results change under normal light, low light and occlusion?**
   - With diversity v3, low light is no harder than normal light: every method's final accuracy
     under low light is equal to or up to 2 points higher, and paired drops are at most 2 points.
   - Occlusion still hurts single views: FRONT only loses 4.0 paired points, to 86.7%.
   - Extra views help most under occlusion: BC +7.7 and Fixed +6.3 over FRONT only, both
     significant.
   - Occlusion is also where diversity helped most (+7.9 to +10.3 points against v4), and where
     random view selection significantly beats BC.
   - Under low light the fixed sequence has the best utility (.932).
5. **Does a larger final test reduce the influence of single hard objects?** Yes, partly.
   - Leaving one object out moves accuracy by at most 1.7–3.3 points on 30 objects, against up
     to 4.2 points on 12.
   - Single hard objects still exist: four objects are below 50% for some method and condition.
   - Between-method intervals are still ±1.5–4 points wide, so differences of 1–2 points between
     Fixed, BC and Random are not resolved.

## Limitations

- The development benchmark is a repeated benchmark. Its 12 objects are now near ceiling
  (Fixed 99–100%), which leaves little room to rank methods.
- Validation (18 objects) is reused for the temperature, BC checkpoint and PPO checkpoint
  selection. Validation is near ceiling (BC 96.5–98.5%), a weak signal for PPO checkpoint
  selection.
- The final-test objects are new, but they come from the same Objaverse-LVIS pool, renderer,
  backgrounds, camera poses and shift generators as training. This is a same-distribution test
  on synthetic renders, not a real-world test.
- More unique objects came together with twice the recognizer training images. Object count and
  image count are confounded.
- FRONT only, coverage, the fixed sequence and the oracle are one deterministic run each. Random,
  BC and PPO use three seeds, and their dispersion is sample SD, not a confidence interval. The
  recognizer was trained once (seed 42). The object bootstrap covers object sampling only and
  is not corrected for multiple comparisons.
- The final test has now been used once by the diversity-v3 run and once by the v4 reference.
  Any model chosen after reading these results would turn it into a repeated benchmark.
- Asset review was visual, by one reviewer, on preview renders. Six low-visibility training
  views of transparent or glass objects were kept.
- The three PPO seeds ran in parallel processes. Equivalence to sequential training follows from
  per-seed RNG and thread pinning; it was not checked by retraining sequentially. It does not
  affect the reported result, because update 0 was selected.
- "Expert agreement" in the tables is agreement with the one-step oracle's action, and the
  oracle has privileged access to future views. BC's agreement with its own OOF teacher is
  reported in the Training table.

## Reproduce

```powershell
# renders (Isaac Sim, one session per class; --Pilot first)
D:\robot_rl\YCB_Camera_Demo\run_diversity_v3.ps1 -Group trainval
D:\robot_rl\YCB_Camera_Demo\run_diversity_v3.ps1 -Group final_test
# recognizer, bank, protocol, BC, PPO, development benchmark (never the final test)
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\diversity_v3.yaml --output-root <dir>
# the untouched final test, once, after the freeze
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\diversity_v3.yaml --output-root <dir> --stage final --allow-final-test
.venv\Scripts\python.exe scripts\eval_reference_on_final_test.py --diversity-root <dir> --allow-final-test
.venv\Scripts\python.exe -m evaluation.diversity_report --root <dir> --output-dir docs\results\diversity_v3 --include-final-test
```

## Full metric tables

Expert agreement is agreement with the one-step oracle's action per decision. Cost is movement
normalized by camera radius. Utility = accuracy − 0.02 × cost.

<details><summary>Development benchmark (12 objects, 120 scenes per condition)</summary>

Normal:

| Method | Accuracy % | Macro-F1 % | Views | S@1 | S@2 | S@4 | Cost | Unresolved % | ECE | NLL | Expert agr. | Oracle regret | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | 95.83 | 95.77 | 1.00 | 93.3 | 93.3 | 93.3 | 0.00 | 3.3 | 0.030 | 0.110 | 0.817 | 0.017 | 0.958 |
| Random | 98.61 ± 0.96 | 98.61 | 2.14 | 93.3 | 94.4 | 94.7 | 1.57 | 5.8 | 0.035 | 0.078 | 0.049 | 0.127 | 0.955 ± 0.010 |
| Coverage | 95.83 | 95.77 | 2.10 | 93.3 | 93.3 | 93.3 | 2.17 | 5.0 | 0.022 | 0.111 | 0.015 | 0.130 | 0.915 |
| Fixed CLOSER→TOP→BACK | 99.17 | 99.17 | 2.09 | 93.3 | 95.8 | 96.7 | 0.61 | 3.3 | 0.031 | 0.047 | 0.130 | 0.069 | 0.979 |
| One-step oracle | 96.67 | 96.63 | 1.19 | 93.3 | 95.8 | 95.8 | 0.19 | 0.8 | 0.020 | 0.102 | 1.000 | 0.000 | 0.963 |
| Full BC | 96.67 ± 0.83 | 96.63 | 2.23 | 93.3 | 93.3 | 93.9 | 1.60 | 13.1 | 0.053 | 0.095 | 0.098 | 0.165 | 0.935 ± 0.008 |
| PPO | 96.67 ± 0.83 | 96.63 | 2.23 | 93.3 | 93.3 | 93.9 | 1.60 | 13.1 | 0.053 | 0.095 | 0.098 | 0.165 | 0.935 ± 0.008 |

Low light:

| Method | Accuracy % | Macro-F1 % | Views | S@1 | S@2 | S@4 | Cost | Unresolved % | ECE | NLL | Expert agr. | Oracle regret | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | 95.83 | 95.82 | 1.00 | 93.3 | 93.3 | 93.3 | 0.00 | 4.2 | 0.051 | 0.091 | 0.808 | 0.017 | 0.958 |
| Random | 99.17 ± 0.00 | 99.17 | 2.14 | 93.3 | 95.3 | 96.7 | 1.56 | 4.7 | 0.040 | 0.064 | 0.063 | 0.121 | 0.960 ± 0.000 |
| Coverage | 98.33 | 98.33 | 2.11 | 93.3 | 94.2 | 95.8 | 2.18 | 4.2 | 0.033 | 0.065 | 0.000 | 0.124 | 0.940 |
| Fixed CLOSER→TOP→BACK | 100.00 | 100.00 | 2.07 | 93.3 | 96.7 | 99.2 | 0.58 | 0.8 | 0.034 | 0.037 | 0.195 | 0.050 | 0.988 |
| One-step oracle | 97.50 | 97.50 | 1.19 | 93.3 | 97.5 | 97.5 | 0.12 | 0.0 | 0.027 | 0.069 | 1.000 | 0.000 | 0.973 |
| Full BC | 99.44 ± 0.96 | 99.44 | 2.21 | 93.3 | 95.8 | 98.3 | 1.38 | 4.4 | 0.053 | 0.066 | 0.143 | 0.127 | 0.967 ± 0.011 |
| PPO | 99.44 ± 0.96 | 99.44 | 2.21 | 93.3 | 95.8 | 98.3 | 1.38 | 4.4 | 0.053 | 0.066 | 0.143 | 0.127 | 0.967 ± 0.011 |

Occlusion:

| Method | Accuracy % | Macro-F1 % | Views | S@1 | S@2 | S@4 | Cost | Unresolved % | ECE | NLL | Expert agr. | Oracle regret | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | 95.83 | 95.82 | 1.00 | 93.3 | 93.3 | 93.3 | 0.00 | 3.3 | 0.049 | 0.122 | 0.808 | 0.016 | 0.958 |
| Random | 98.33 ± 0.83 | 98.33 | 2.19 | 93.3 | 93.6 | 95.3 | 1.63 | 6.9 | 0.043 | 0.082 | 0.059 | 0.141 | 0.951 ± 0.008 |
| Coverage | 97.50 | 97.49 | 2.15 | 93.3 | 93.3 | 95.0 | 2.25 | 6.7 | 0.038 | 0.089 | 0.022 | 0.132 | 0.930 |
| Fixed CLOSER→TOP→BACK | 100.00 | 100.00 | 2.11 | 93.3 | 94.2 | 96.7 | 0.63 | 3.3 | 0.052 | 0.059 | 0.113 | 0.107 | 0.987 |
| One-step oracle | 95.83 | 95.82 | 1.19 | 93.3 | 95.8 | 95.8 | 0.20 | 0.0 | 0.043 | 0.118 | 1.000 | 0.000 | 0.954 |
| Full BC | 98.61 ± 0.48 | 98.61 | 2.26 | 93.3 | 95.0 | 96.4 | 1.97 | 11.9 | 0.060 | 0.095 | 0.061 | 0.180 | 0.947 ± 0.006 |
| PPO | 98.61 ± 0.48 | 98.61 | 2.26 | 93.3 | 95.0 | 96.4 | 1.97 | 11.9 | 0.060 | 0.095 | 0.061 | 0.180 | 0.947 ± 0.006 |

</details>

<details><summary>Final test (30 objects, 300 scenes per condition)</summary>

Normal:

| Method | Accuracy % | Macro-F1 % | Views | S@1 | S@2 | S@4 | Cost | Unresolved % | ECE | NLL | Expert agr. | Oracle regret | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | 90.67 | 90.69 | 1.00 | 82.0 | 82.0 | 82.0 | 0.00 | 13.0 | 0.044 | 0.254 | 0.617 | 0.042 | 0.907 |
| Random | 95.33 ± 0.33 | 95.38 | 2.34 | 82.0 | 84.6 | 86.9 | 1.82 | 13.8 | 0.070 | 0.187 | 0.106 | 0.156 | 0.917 ± 0.002 |
| Coverage | 92.33 | 92.39 | 2.28 | 82.0 | 85.0 | 87.7 | 2.46 | 11.0 | 0.059 | 0.205 | 0.031 | 0.172 | 0.874 |
| Fixed CLOSER→TOP→BACK | 92.67 | 92.81 | 2.24 | 82.0 | 84.7 | 86.3 | 0.80 | 10.0 | 0.036 | 0.194 | 0.235 | 0.084 | 0.911 |
| One-step oracle | 91.67 | 91.76 | 1.42 | 82.0 | 86.7 | 88.0 | 0.38 | 5.7 | 0.040 | 0.232 | 1.000 | 0.000 | 0.909 |
| Full BC | 94.22 ± 0.84 | 94.28 | 2.20 | 82.0 | 85.3 | 87.7 | 1.45 | 10.0 | 0.047 | 0.186 | 0.144 | 0.119 | 0.913 ± 0.009 |
| PPO | 94.22 ± 0.84 | 94.28 | 2.20 | 82.0 | 85.3 | 87.7 | 1.45 | 10.0 | 0.047 | 0.186 | 0.144 | 0.119 | 0.913 ± 0.009 |

Low light:

| Method | Accuracy % | Macro-F1 % | Views | S@1 | S@2 | S@4 | Cost | Unresolved % | ECE | NLL | Expert agr. | Oracle regret | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | 91.67 | 91.73 | 1.00 | 84.0 | 84.0 | 84.0 | 0.00 | 12.7 | 0.037 | 0.265 | 0.663 | 0.033 | 0.917 |
| Random | 95.22 ± 0.96 | 95.24 | 2.29 | 84.0 | 86.8 | 89.7 | 1.75 | 10.3 | 0.063 | 0.170 | 0.114 | 0.149 | 0.917 ± 0.010 |
| Coverage | 94.33 | 94.34 | 2.24 | 84.0 | 86.7 | 89.3 | 2.40 | 9.3 | 0.040 | 0.187 | 0.051 | 0.152 | 0.895 |
| Fixed CLOSER→TOP→BACK | 94.67 | 94.66 | 2.20 | 84.0 | 88.0 | 90.3 | 0.75 | 7.3 | 0.043 | 0.190 | 0.188 | 0.093 | 0.932 |
| One-step oracle | 93.33 | 93.36 | 1.36 | 84.0 | 90.0 | 91.7 | 0.37 | 5.0 | 0.047 | 0.229 | 1.000 | 0.000 | 0.926 |
| Full BC | 94.44 ± 0.38 | 94.44 | 2.18 | 84.0 | 88.0 | 89.6 | 1.23 | 9.3 | 0.049 | 0.181 | 0.162 | 0.116 | 0.920 ± 0.005 |
| PPO | 94.44 ± 0.38 | 94.44 | 2.18 | 84.0 | 88.0 | 89.6 | 1.23 | 9.3 | 0.049 | 0.181 | 0.162 | 0.116 | 0.920 ± 0.005 |

Occlusion:

| Method | Accuracy % | Macro-F1 % | Views | S@1 | S@2 | S@4 | Cost | Unresolved % | ECE | NLL | Expert agr. | Oracle regret | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | 86.67 | 86.85 | 1.00 | 74.0 | 74.0 | 74.0 | 0.00 | 19.7 | 0.042 | 0.346 | 0.470 | 0.059 | 0.867 |
| Random | 95.56 ± 1.35 | 95.59 | 2.45 | 74.0 | 80.6 | 85.7 | 1.96 | 16.6 | 0.100 | 0.209 | 0.137 | 0.148 | 0.916 ± 0.014 |
| Coverage | 94.00 | 94.04 | 2.35 | 74.0 | 82.0 | 87.7 | 2.59 | 12.0 | 0.073 | 0.218 | 0.047 | 0.158 | 0.888 |
| Fixed CLOSER→TOP→BACK | 93.00 | 93.06 | 2.45 | 74.0 | 76.3 | 80.3 | 1.06 | 18.7 | 0.064 | 0.236 | 0.221 | 0.108 | 0.909 |
| One-step oracle | 90.00 | 90.10 | 1.60 | 74.0 | 83.0 | 86.3 | 0.68 | 7.0 | 0.033 | 0.284 | 1.000 | 0.000 | 0.886 |
| Full BC | 94.33 ± 0.88 | 94.35 | 2.35 | 74.0 | 81.4 | 84.2 | 2.01 | 15.3 | 0.082 | 0.215 | 0.118 | 0.139 | 0.903 ± 0.010 |
| PPO | 94.33 ± 0.88 | 94.35 | 2.35 | 74.0 | 81.4 | 84.2 | 2.01 | 15.3 | 0.082 | 0.215 | 0.118 | 0.139 | 0.903 ± 0.010 |

</details>

<details><summary>Per-class accuracy and per-object distribution</summary>

**Per-class accuracy, final test (%)**

| Method | Condition | mug | bottle | can | bowl | camera | laptop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FRONT only | Normal | 74.0 | 92.0 | 90.0 | 98.0 | 98.0 | 92.0 |
| FRONT only | Low light | 86.0 | 98.0 | 88.0 | 98.0 | 92.0 | 88.0 |
| FRONT only | Occlusion | 76.0 | 86.0 | 84.0 | 96.0 | 84.0 | 94.0 |
| Random | Normal | 88.7 | 94.7 | 91.3 | 99.3 | 100.0 | 98.0 |
| Random | Low light | 98.7 | 98.0 | 85.3 | 98.7 | 99.3 | 91.3 |
| Random | Occlusion | 95.3 | 90.7 | 88.0 | 100.0 | 100.0 | 99.3 |
| Coverage | Normal | 80.0 | 94.0 | 80.0 | 100.0 | 100.0 | 100.0 |
| Coverage | Low light | 98.0 | 98.0 | 80.0 | 98.0 | 100.0 | 92.0 |
| Coverage | Occlusion | 94.0 | 90.0 | 80.0 | 100.0 | 100.0 | 100.0 |
| Fixed CLOSER→TOP→BACK | Normal | 88.0 | 86.0 | 92.0 | 98.0 | 100.0 | 92.0 |
| Fixed CLOSER→TOP→BACK | Low light | 98.0 | 90.0 | 92.0 | 100.0 | 100.0 | 88.0 |
| Fixed CLOSER→TOP→BACK | Occlusion | 92.0 | 80.0 | 90.0 | 100.0 | 100.0 | 96.0 |
| One-step oracle | Normal | 78.0 | 90.0 | 92.0 | 98.0 | 100.0 | 92.0 |
| One-step oracle | Low light | 90.0 | 98.0 | 84.0 | 100.0 | 96.0 | 92.0 |
| One-step oracle | Occlusion | 84.0 | 86.0 | 84.0 | 100.0 | 90.0 | 96.0 |
| Full BC | Normal | 84.7 | 93.3 | 92.7 | 100.0 | 100.0 | 94.7 |
| Full BC | Low light | 99.3 | 98.0 | 84.0 | 100.0 | 98.0 | 87.3 |
| Full BC | Occlusion | 94.0 | 90.0 | 84.0 | 100.0 | 100.0 | 98.0 |
| PPO | Normal | 84.7 | 93.3 | 92.7 | 100.0 | 100.0 | 94.7 |
| PPO | Low light | 99.3 | 98.0 | 84.0 | 100.0 | 98.0 | 87.3 |
| PPO | Occlusion | 94.0 | 90.0 | 84.0 | 100.0 | 100.0 | 98.0 |

**Per-object accuracy distribution (seed-averaged, %)**

| Method | Condition | Dev min / q25 / median | Dev objects < 50% | Final min / q25 / median | Final objects < 50% | Final objects at 0% |
| --- | --- | --- | ---: | --- | ---: | ---: |
| FRONT only | Normal | 50 / 100 / 100 | 0 | 30 / 90 / 100 | 1 | 0 |
| FRONT only | Low light | 70 / 100 / 100 | 0 | 40 / 90 / 100 | 2 | 0 |
| FRONT only | Occlusion | 70 / 100 / 100 | 0 | 20 / 80 / 100 | 2 | 0 |
| Random | Normal | 83 / 100 / 100 | 0 | 47 / 100 / 100 | 1 | 0 |
| Random | Low light | 93 / 100 / 100 | 0 | 27 / 100 / 100 | 1 | 0 |
| Random | Occlusion | 80 / 100 / 100 | 0 | 40 / 100 / 100 | 1 | 0 |
| Coverage | Normal | 50 / 100 / 100 | 0 | 0 / 100 / 100 | 2 | 1 |
| Coverage | Low light | 90 / 100 / 100 | 0 | 0 / 100 / 100 | 1 | 1 |
| Coverage | Occlusion | 70 / 100 / 100 | 0 | 0 / 100 / 100 | 1 | 1 |
| Fixed CLOSER→TOP→BACK | Normal | 90 / 100 / 100 | 0 | 30 / 100 / 100 | 2 | 0 |
| Fixed CLOSER→TOP→BACK | Low light | 100 / 100 / 100 | 0 | 40 / 100 / 100 | 1 | 0 |
| Fixed CLOSER→TOP→BACK | Occlusion | 100 / 100 / 100 | 0 | 0 / 100 / 100 | 1 | 1 |
| One-step oracle | Normal | 60 / 100 / 100 | 0 | 30 / 92 / 100 | 1 | 0 |
| One-step oracle | Low light | 80 / 100 / 100 | 0 | 20 / 100 / 100 | 1 | 0 |
| One-step oracle | Occlusion | 70 / 100 / 100 | 0 | 20 / 82 / 100 | 2 | 0 |
| Full BC | Normal | 60 / 100 / 100 | 0 | 30 / 100 / 100 | 1 | 0 |
| Full BC | Low light | 97 / 100 / 100 | 0 | 20 / 100 / 100 | 2 | 0 |
| Full BC | Occlusion | 83 / 100 / 100 | 0 | 20 / 100 / 100 | 1 | 0 |
| PPO | Normal | 60 / 100 / 100 | 0 | 30 / 100 / 100 | 1 | 0 |
| PPO | Low light | 97 / 100 / 100 | 0 | 20 / 100 / 100 | 2 | 0 |
| PPO | Occlusion | 83 / 100 / 100 | 0 | 20 / 100 / 100 | 1 | 0 |

</details>
