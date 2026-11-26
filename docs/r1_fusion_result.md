# R1 reliability-aware multi-view evidence fusion: results (2026-11-26)

Design and pre-registration: [r1_fusion.md](r1_fusion.md). Plan: [r1_implementation_plan.md](r1_implementation_plan.md).
Compact evidence (every number below comes from it): [docs/results/r1/](results/r1/README.md), with
sha256 hashes in `evidence.json`. `dev_test` is a repeated benchmark of 12 objects (two per class), and
the final test was not used.

**Summary.** On `dev_test`, reliability-weighted fusion clearly beats the v3 equal-weight mean in
**probability quality**: NLL falls by 0.11 to 0.15 nats under Normal light, low light and occlusion,
and all six pre-registered NLL intervals exclude 0. The two shifts were never seen during development.
It does **not** show an accuracy gain: none of the six accuracy intervals excludes 0. The selected
non-softmax uncertainty score (cross-view disagreement) detects errors **worse** than entropy under
Normal light. The reliability model gives occluded views less weight than the unoccluded view, so no
Track B trigger fires. A large part of the NLL gain comes from correcting the mean posterior, which is
underconfident (section D.3). The evidential fuser is the strongest method under occlusion in every
table, but that is a post-hoc observation, not a pre-registered claim.

## A. Protocol facts

- **Frozen system**: `methodology_v3_formal_20261020`: production ResNet18 (T = 1.330), the three fold
  recognizers, the BC and PPO checkpoints, six views, four-view budget, utility = correct − 0.02 ×
  normalized cost. R1 trained no backbone and no policy.
- **R1's fitted parts**, all on Normal strict out-of-fold train (72 objects, 1,440 scenes, 116,640 rows):
  three reliability models (prob / img / all features), three EDL heads (KL annealing 10 / 20 / 40) and
  the Mahalanobis / kNN statistics.
- **Selection** on Normal `policy_val` (18 objects, 180 scenes) only, frozen in `selection_frozen.json`
  (`test_evaluated: false`) before any `dev_test` access. Every evaluation output records
  `code_matches_freeze: true` (freeze `aa089a7b…`).
- **Order** (as pre-registered): sanity gate → headroom recorded → reliability and select → E1–E4 on
  `dev_test` → report.
- **Sanity gate (Step 1): pass.** Banks match the v3 record (production `f268201d…`, strict `8ae62e62…`).
  - Logit recovery max difference 2.0e-7.
  - Fold backbones are bit-identical to production. Embedding gap 3.7e-5.
  - The fixed sequence reproduces every published v3 number: 180 + 360 episodes, 0 mismatches, cost gap
    1.2e-7 (cross-platform floating-point noise).
  - Mean re-fusion of all 11,880 recorded episodes: 0 prediction mismatches.
  - The first run failed on scope and tolerance only. The production head was also checked on train rows
    that hold out-of-fold probabilities, and the embedding and cost tolerances were too tight. The fix
    (`f373c47`) was made before any `dev_test` access and changes no pre-registered item.
- **Main statistic**: per scene, the difference averaged over k = 2..4 on the fixed sequence FRONT →
  CLOSER → TOP → BACK with no early stop, then its mean over scenes. The 95% interval comes from 10,000
  object-level bootstrap resamples (12 objects, seed 0). A gain counts only if the interval excludes 0
  on the favourable side. An interval that ends exactly at 0 does not exclude it.

## B. Headroom (Step 2, recorded before E1)

Outcome **`accuracy_lead`**. On `policy_val` (Normal, k = 2..4 pooled), the gap between "any observed
view correct" and mean fusion accuracy is **+6.47 points**, with a 95% object interval of [+0.56, +14.02].
On strict train it is +7.69 [+4.71, +11.04]. The headroom sits in conflict scenes: when the views
disagree (28.8% of scenes), mean is right on 72.8% and at least one view is right on 95.3%. When they
agree, mean is right on 95.8%. Details and the decision rule are in [r1_fusion.md](r1_fusion.md#headroom-step-2).

On `dev_test` the headroom is smaller than on `policy_val`. Mean fusion is already at 97.2% / 95.6% /
92.5% (Normal / low light / occlusion, k = 2..4), against 90.7% on `policy_val`.

## C. E1: uncertainty scores (H1)

### C.1 Pre-registered C3: `disagreement` − `entropy` (fused, k = 2..4 pooled)

`disagreement` won the `policy_val` selection with AUROC 0.876 (energy 0.832, MI 0.799, vacuity 0.767,
kNN 0.707, Mahalanobis 0.655).

| Condition | AUROC difference [95% CI] | AURC difference [95% CI] |
| --- | --- | --- |
| Normal | **−0.144 [−0.189, −0.105]** (unfavourable) | +0.0075 [+0.0000, +0.0218] |
| Low light | +0.015 [−0.077, +0.084] | +0.0021 [−0.0013, +0.0141] |
| Occlusion | −0.028 [−0.081, +0.048] | +0.0058 [−0.0017, +0.0189] |

**C3 does not support a better non-softmax error detector.** Under Normal light, disagreement is
significantly worse than entropy, and under the shifts the two cannot be told apart. Disagreement is a
coarse score: at k views it takes at most k + 1 values, so it cannot rank errors made when every view
agrees. The pooled fused rows contain few errors (about 10 / 16 / 27 of 360 rows per condition), so
every AUROC here is noisy.

### C.2 Descriptive: how the ranking moves with the condition

Fused error-detection AUROC, k = 2..4 pooled (`e1_shift_response.csv`):

| Score | Normal | Low light | Occlusion |
| --- | ---: | ---: | ---: |
| entropy | 0.967 | 0.860 | 0.911 |
| MSP | 0.972 | 0.917 | 0.968 |
| margin | 0.973 | **0.937** | **0.969** |
| energy | 0.971 | 0.834 | 0.951 |
| mutual information | 0.671 | 0.824 | 0.615 |
| disagreement | 0.823 | 0.876 | 0.883 |
| Mahalanobis | 0.887 | **0.485** | 0.737 |
| kNN | 0.925 | 0.670 | 0.803 |
| EDL vacuity | 0.963 | 0.766 | 0.951 |

- **H1 is supported descriptively.** The ranking changes with the condition. Feature-space scores
  collapse under low light: Mahalanobis drops to chance and kNN loses 0.26. The cross-view scores
  (disagreement, mutual information) improve under low light. Margin and MSP are the most stable
  scores, losing at most 0.06.
- At the single-view level the same pattern holds: Mahalanobis falls from 0.803 to 0.579 and kNN from
  0.783 to 0.593 under low light, while softmax scores stay at 0.77 to 0.81.
- **Temperature at the fused level.** The v3 temperature (1.330) is fitted per view. After mean fusion,
  the raw (T = 1) posterior has lower NLL and ECE than the calibrated one at every k in every
  condition. For example, at Normal k = 4 the NLL is 0.199 raw against 0.257 calibrated, and the ECE
  0.145 against 0.183.

## D. E2: fusion (H2)

### D.1 Pre-registered C1 and C2 (`dev_test`, fixed sequence, k = 2..4)

Selected on `policy_val`: `quality_all` with γ = 4 and log pool (val NLL 0.299, mean 0.406), and
`conf_lin` with β = 8 (val NLL 0.292). Neither equals `mean` by construction.

| # | Condition | Accuracy difference [95% CI] | NLL difference [95% CI] |
| --- | --- | --- | --- |
| C1 `quality_all` − `mean` | Normal | +0.000 [−0.008, +0.008] | **−0.110 [−0.159, −0.063]** |
| | Low light | +0.019 [+0.000, +0.047] | **−0.152 [−0.237, −0.084]** |
| | Occlusion | +0.006 [+0.000, +0.017] | **−0.154 [−0.199, −0.107]** |
| C2 `conf_lin` − `mean` | Normal | +0.006 [+0.000, +0.017] | **−0.133 [−0.189, −0.078]** |
| | Low light | +0.019 [+0.000, +0.047] | **−0.138 [−0.216, −0.075]** |
| | Occlusion | −0.008 [−0.031, +0.008] | **−0.154 [−0.197, −0.109]** |

- **NLL: a gain in all six intervals**, including both unseen shifts.
- **Accuracy: no gain claimed.** Four intervals touch 0 at their lower end and two straddle it. The
  point estimates are small: at most +1.9 points, which is about 2 of 120 scenes, under low light.
- Across C1–C3, 6 of 18 intervals are favourable (all NLL) and 1 is unfavourable (C3 AUROC, Normal).
  No multiple-comparison correction is applied.

### D.2 All methods (descriptive, k = 2..4 averaged)

| Method (selected setting) | Normal acc / NLL / ECE | Low light acc / NLL / ECE | Occlusion acc / NLL / ECE |
| --- | --- | --- | --- |
| `mean` (v3) | 0.972 / 0.239 / 0.155 | 0.956 / 0.295 / 0.180 | 0.925 / 0.473 / 0.280 |
| `geo` | 0.961 / 0.180 / 0.103 | 0.950 / 0.247 / 0.133 | 0.925 / 0.395 / 0.211 |
| `conf_lin` (β = 8) | 0.978 / **0.106** / 0.061 | 0.975 / 0.157 / 0.091 | 0.917 / 0.320 / 0.135 |
| `conf_log` (β = 4) | 0.978 / 0.112 / 0.064 | 0.967 / 0.166 / 0.090 | 0.928 / 0.306 / 0.150 |
| `quality_prob` (γ = 4, log) | 0.972 / 0.128 / 0.072 | 0.967 / 0.179 / 0.104 | 0.925 / 0.317 / 0.152 |
| `quality_img` (γ = 4, log) | 0.964 / 0.174 / 0.098 | 0.958 / 0.239 / 0.141 | 0.922 / 0.391 / 0.200 |
| `quality_all` (γ = 4, log) | 0.972 / 0.129 / 0.071 | 0.975 / **0.143** / **0.082** | 0.931 / 0.320 / 0.162 |
| `evidential` (anneal 40) | **0.981** / 0.135 / 0.076 | 0.975 / 0.175 / 0.107 | **0.975** / **0.225** / 0.151 |
| `oracle_weight` (uses label) | 0.992 / 0.168 / 0.131 | 0.994 / 0.221 / 0.177 | 0.975 / 0.362 / 0.256 |

Figures: [accuracy vs views](results/r1/e2_accuracy_vs_views.png), [NLL vs views](results/r1/e2_nll_vs_views.png).
On all 26 FRONT-first subsets (`e2_subsets.csv`, k = 2..4), every method has lower NLL than `mean` in
every condition. `evidential` has the lowest NLL under low light and occlusion, and accuracy differences
from `mean` stay within 1.2 points (oracle excluded). With all views (`e2_all_views.csv`), at k = 6,
mean reaches 0.967 / 0.917 / 0.983, `conf_lin` 0.992 / 0.983 / 0.967 and `quality_all`
0.983 / 0.958 / 0.983.

### D.3 What the NLL gain is made of

- **The mean posterior is underconfident.** With T-calibrated views, the mean-fused `dev_test` scenes
  at k = 2..4 whose confidence is 0.73 or higher (mean bin confidence 0.76 to 0.97) are 100% correct in
  all three conditions (`e1_reliability_bins.csv`). The mean's ECE is 0.155 / 0.180 / 0.280 at
  k = 2..4, against 0.116 / 0.126 / 0.198 at k = 1. Any rule that sharpens the fused posterior
  therefore lowers NLL.
- **A learned-weight-free rule already recovers part of it.** `geo` (normalized geometric mean, no
  weights) lowers NLL by 0.059 / 0.048 / 0.078. `quality_img` behaves like `geo`: its reliability model
  is at chance (CV AUROC 0.54) and its weights are near uniform (0.23 to 0.28 per view).
- **Weights add to that, descriptively.** `quality_all` (log pool) improves on `geo` (log pool) by a
  further 0.051 / 0.104 / 0.075 NLL. This comparison was not pre-registered and has no interval.
- `oracle_weight`, which keeps only the correct views, has higher NLL than `conf_lin` despite 99%
  accuracy. On this data NLL mostly rewards sharpness, not view choice.
- The design has no "mean + refitted fused temperature" baseline, so this study cannot say how much of
  C1/C2 a single fused temperature would also give.

### D.4 Where the gain sits: conflict and uneven-quality scenes (H2, descriptive)

On k = 2..4 rows (360 per condition). Rescue: the method is right where mean is wrong. Harm: the reverse.

| Subset (rows) | `mean` acc | `conf_lin` acc (rescue / harm) | `quality_all` acc (rescue / harm) | `evidential` acc (rescue / harm) |
| --- | ---: | --- | --- | --- |
| Normal, conflict (80) | 0.900 | 0.925 (2.5% / 0%) | 0.900 (1.3% / 1.3%) | 0.925 (3.7% / 1.3%) |
| Low light, conflict (77) | 0.818 | 0.909 (9.1% / 0%) | 0.909 (9.1% / 0%) | 0.896 (9.1% / 1.3%) |
| Occlusion, conflict (133) | 0.812 | 0.789 (2.3% / 4.5%) | 0.827 (3.0% / 1.5%) | **0.940 (12.8% / 0%)** |
| Uneven quality, any condition (47–79) | 0.979–1.000 | 0.987–1.000 | 0.987–1.000 | 0.987–1.000 |

- The accuracy changes are concentrated in conflict scenes, as H2 predicts. The low-light conflict
  subset gains 9 points with no harm.
- Uneven-quality scenes have no accuracy headroom, since mean is already at 98% to 100%. They show the
  largest relative NLL gains, for example 0.463 → 0.054 for `quality_all` under low light.
- Under occlusion, confidence weighting (`conf_lin`) harms as often as it helps. An occluded view can
  be confidently wrong.
- `evidential` rescues 12.8% of occluded conflict scenes with no harm.

### D.5 Per class and recorded sequences

- **Per class.** Mug is still the main error source, as in v3. Its accuracy is 0.83 under Normal and
  0.68 under occlusion with `mean`; 0.72 under occlusion with `conf_lin` and `quality_all`; 0.88 / 0.85
  with `evidential`. Camera under low light: 0.80 with `mean`, 0.85 to 0.90 with the others. One class
  has 20 scenes per condition, so one object is half of them.
- **Recorded sequences of the frozen policies** (only the final fusion swapped, three seeds each):
  - `conf_lin` matches or beats `mean` in all 12 policy × condition cells under Normal and low light,
    by +0.0 to +3.9 points.
  - Under occlusion it is mixed: 3 gains and 3 losses, each within 1.4 points.
  - Under occlusion, `evidential` is the best non-oracle fuser, alone or tied, for all 6 policy
    families, and the sole best for 3 of them. See `e2_recorded.csv` / `e4_level1.csv`.

## E. E3: robustness to the unseen shifts and Track B

### E.1 Track B triggers: none fires, so Track B is not run

| Trigger | Result |
| --- | --- |
| T1: C1 shows no gain under both shifts | does not fire. The C1 NLL intervals are favourable under both shifts |
| T2: occluded views not down-weighted | does not fire. `quality_all` mean weight FRONT/CLOSER 0.207 against BACK 0.358 |
| T3: every score loses AUROC > 0.1 with little uncertainty rise | does not fire. Margin loses 0.036 under low light and 0.003 under occlusion |

### E.2 Descriptive

- **Weights by view** (`e3_weights_by_view.csv`, `quality_all`). Normal: 0.26 / 0.30 / 0.17 / 0.27
  (FRONT / CLOSER / TOP / BACK). Occlusion: 0.19 / 0.23 / 0.23 / 0.36, so weight moves from the
  occluded views to BACK. Low light: 0.06 / **0.77** / 0.12 / 0.06, so almost all weight goes to the
  close-up view.
  - The image-quality features change low-light behaviour only in combination: `quality_prob` gives
    CLOSER 0.34 and has NLL 0.179 under low light, against 0.143 for `quality_all`.
  - On their own the image features predict view correctness at chance on Normal train (CV AUROC 0.54,
    against 0.87 for the probability features).
- **OOD drop** (`e3_ood.csv`). Accuracy drop from Normal to low light / occlusion:
  - `mean`: 1.7 / 4.7 points (NLL rise 0.056 / 0.234)
  - `quality_all`: −0.3 / 4.2 points (NLL rise 0.014 / 0.191)
  - `evidential`: 0.6 / 0.6 points
  - `conf_lin`: 0.3 / 6.1 points. The occlusion drop is the largest of all methods.
- **The uncertainty response** is in C.2. Under occlusion every softmax score rises by 0.9 Normal
  standard deviations. Under low light the rise is only 0.18 to 0.37 standard deviations.

## F. E4: fusion inside the active-perception loop (descriptive)

**Level 1** (decision-level swap: views and stop times as recorded, only the final fusion changes):
`e4_level1.csv`. These are the same numbers as the recorded-sequence results in D.5. Mean accuracy over
the 15 BC/PPO runs and 3 Random runs:

| Fuser | Normal | Low light | Occlusion |
| --- | ---: | ---: | ---: |
| `mean` | 0.942 | 0.925 | 0.938 |
| `conf_lin` | 0.955 | 0.948 | 0.939 |
| `quality_all` | 0.945 | 0.941 | 0.928 |
| `evidential` | 0.945 | 0.930 | 0.962 |

**Level 2** (the fuser also feeds the policy state and the confidence stop; frozen policies):
`e4_level2.csv`. The threshold is either the v3 value (0.7) or the per-fuser value selected on
`policy_val` (1.0 for `mean`, `conf_log` and `quality_prob`; 1.1 for the others).

Fixed sequence with threshold 0.7 (accuracy / views / utility):

| Fuser | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| `mean` (= v3) | 0.983 / 2.33 / 0.965 | 0.933 / 2.76 / 0.904 | 0.958 / 3.45 / 0.912 |
| `conf_lin` | 0.992 / 2.23 / 0.976 | 0.983 / 2.36 / 0.964 | 0.958 / 2.95 / 0.925 |
| `quality_all` | 0.983 / 2.23 / 0.967 | 0.983 / 2.36 / 0.964 | 0.958 / 3.04 / 0.922 |
| `evidential` | 0.983 / 2.28 / 0.966 | 0.967 / 2.57 / 0.942 | 0.967 / 2.91 / 0.934 |

Mean over the 15 BC/PPO runs with threshold 0.7:

| Fuser | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| `mean` | 0.937 / 2.03 / 0.922 | 0.927 / 2.27 / 0.904 | 0.933 / 2.77 / 0.899 |
| `conf_lin` | 0.950 / 1.96 / 0.936 | 0.947 / 2.01 / 0.931 | 0.931 / 2.43 / 0.907 |
| `quality_all` | 0.941 / 1.97 / 0.927 | 0.944 / 2.00 / 0.928 | 0.919 / 2.51 / 0.892 |
| `evidential` | 0.941 / 2.00 / 0.926 | 0.932 / 2.11 / 0.914 | 0.961 / 2.42 / 0.937 |

- **Sharper fusers make the confidence stop fire earlier.** Episodes use up to 0.5 fewer views, so
  utility rises in Normal and low light. On the fixed sequence under low light, `conf_lin` reaches
  98.3% with 2.36 views, against 93.3% with 2.76 for `mean`: 6 more scenes of 120.
- Under occlusion `conf_lin` and `quality_all` stop earlier at equal or slightly lower accuracy.
  `evidential` gains accuracy (+2.8 points over the BC/PPO runs) and saves views.
- The reselected thresholds (1.0 to 1.1 for every fuser, `mean` included) stop earlier still. The
  ordering between fusers is the same.
- A threshold in nats does not mean the same thing for differently calibrated fusers, so these rows
  compare full protocols, not fusers alone. E4 has no intervals.
- **Level 3** (retrained BC / PPO) was not run. It is optional and not implemented.

## G. Interpretation and limitations

**Answer to the question.** Weighting views by an estimate of their reliability gives better probabilities
than the v3 mean, and this holds under low light and occlusion that were never used for development.
It does not give demonstrably better predictions on this benchmark. Against the hypotheses:

- **H1, supported descriptively.** Softmax scores (margin, MSP) are the most robust error detectors.
  Feature-space scores fail under low light. The pre-registered C3 test (disagreement against entropy)
  goes the wrong way under Normal light.
- **H2, half supported.** The NLL gain is robust (C1/C2). The accuracy gain is not shown, although the
  accuracy changes that do occur sit in conflict scenes as predicted. Part of the NLL gain is
  correction of the underconfident mean posterior, which the design cannot separate from reliability
  weighting (D.3).
- **H3: the evidential method was not assumed to win, and it was the best method under occlusion** in
  every table, with 12.8% rescue and no harm in occluded conflict scenes. It was not a pre-registered
  comparison, and it was chosen on `policy_val` with a middling NLL (0.315). It is a candidate for a
  future pre-registered test, not a result.
- **The reliability model behaves as intended.** It down-weights occluded views (T2) and concentrates on
  CLOSER under low light, while trained on Normal data only. Its signal comes from the probability
  features. The image-quality features are uninformative alone and only matter in combination under
  low light.
- **For R3 / R4.** If a downstream module consumes fused probabilities (R3's stop rule, R4's confusable
  pairs), `conf_lin` or `quality_all` gives better-calibrated posteriors than `mean`. Any comparison of
  stop thresholds then has to be reselected per fuser (F). For error signals under shift, R3 should
  prefer margin or MSP over feature-space distances.

**Limitations.**
- `dev_test` has 12 objects, has been used by every earlier experiment, and leaves little accuracy
  headroom (mean is at 92.5% to 97.2%). One object moves a class by half and a condition by up to about 8
  points.
- The fused rows have 10 to 27 errors per condition, so the AUROC, AURC and C3 results are noisy.
- `policy_val` (18 objects, Normal only) is reused for every selection, including the E4 thresholds.
- There is no multiple-comparison correction across the 18 C1–C3 intervals. Everything outside C1–C3
  (geo comparison, subsets, evidential, E4) is descriptive and has no intervals.
- There is no fused-temperature baseline (D.3).
- ECE on 120 scenes per condition is unstable. NLL and Brier are reported with it.
- The sanity tolerances were adjusted after the first run, before any `dev_test` access (A).
- Track B was not triggered, so the shift-aware variant is untested. E4 level 3 was not run. The final
  test was not used.

## Reproduce

On the machine with the v3 formal run, from the repository root (details in
[r1_implementation_plan.md](r1_implementation_plan.md), section 5):

```powershell
$v3Root = 'D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020'
$r1Args = @('--config', 'configs/r1_fusion.yaml', '--formal-run', $v3Root, '--output-dir', 'docs/results/r1')
python scripts/r1_sanity.py @r1Args
python scripts/r1_headroom.py @r1Args
python scripts/r1_quality_bank.py --config configs/r1_fusion.yaml --formal-run $v3Root --output docs/results/r1/quality_bank.npz
python scripts/run_r1.py @r1Args --stage reliability
python scripts/run_r1.py @r1Args --stage select
python scripts/run_r1.py @r1Args --stage evaluate
python scripts/report_r1.py --output-dir docs/results/r1
```

`select` writes `selection_frozen.json` once and never overwrites it. Every stage after it refuses to
run without a passed sanity gate, and no stage can load the final test.
