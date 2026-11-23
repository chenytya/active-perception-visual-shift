# R1 reliability-aware multi-view evidence fusion (design and pre-registration)

Design of the R1 study on top of the frozen methodology-v3 system. Step-by-step plan and status:
[r1_implementation_plan.md](r1_implementation_plan.md). Config: `configs/r1_fusion.yaml`.

**Pre-registration v1, 2026-11-23.** Everything under "Pre-registered" below is fixed by this commit,
which precedes any R1 access to `dev_test`. The headroom conclusion (Step 2) is added later without
changing any pre-registered item. Any later change to a pre-registered item is appended under
"Amendments" with its date and reason, and results affected by it are reported as exploratory.

## Question

When several views of one object have been observed, can a fusion rule that weights each view by an
estimate of its reliability give better predictions and better-calibrated probabilities than the
equal-weight mean used by v3, especially when views conflict or differ in quality, and does that hold
under low light and occlusion that were never seen during development?

- **H1 (uncertainty).** Uncertainty signals from different sources (softmax, cross-view
  disagreement, feature space) detect errors differently, and their ranking changes between
  conditions.
- **H2 (fusion).** Reliability-weighted fusion beats the mean, and the gain concentrates on scenes
  where the observed views conflict or differ in quality.
- **H3 (evidential).** An evidential (EDL) head and evidential fusion are evaluated as one more
  method; they are not assumed to beat the simpler methods.

R1 does not decide when to stop (R3) or which view to take next (R4).

## What is frozen

Everything trained in `methodology_v3_formal_20261020`: the production ResNet18 and its temperature
(1.330), the three fold recognizers, the strict out-of-fold assignment, the BC and PPO checkpoints,
the six named views, the four-view budget, the cost definition (utility = correct − 0.02 × normalized
cost) and the object split. R1 trains no recognizer backbone and no policy (E4 level 3 is optional and
reported separately). Its fitted components are a per-view reliability model, optional EDL head,
Mahalanobis statistics and fusion hyperparameters, all on Normal data.

The R1 code runs where the v3 tree is (`--formal-run`); Step 1 (`scripts/r1_sanity.py`) checks that
the banks reproduce the recorded v3 probabilities, embeddings and benchmark episodes before anything
else is run.

## Data roles (Track A: Normal only)

| Role | Objects | Conditions | Use |
| --- | ---: | --- | --- |
| strict OOF `train` | 72 | Normal | Reliability model, EDL head and Mahalanobis / kNN statistics, on strict out-of-fold features; object-grouped CV for regularization |
| `calibration` | 12 | Normal | Temperature scaling only (inherited; a new head fits its own temperature here) |
| `policy_val` (split `val`) | 18 | Normal | Every R1 selection: fusion hyperparameters, the best non-softmax score of E1, E4 thresholds |
| `dev_test` (split `test`) | 12 | Normal, low light, occlusion | The only evaluation set; low light and occlusion appear only here |
| `recognizer_val` | 12 | Normal | Not used |
| `final_test` | 30 | all three | Not used; no R1 code path loads it |

Unlike R3, the shifted train and `policy_val` renders are **not** used in Track A, so both shifts stay
unseen at selection. Track B (shift-aware, R3-style) starts only if a trigger below fires.

## Uncertainty scores (E1)

Larger means more uncertain (`vision/reliability.py`).

| Family | Scores | Level |
| --- | --- | --- |
| softmax | entropy, MSP (1 − max p), margin (1 − top-1 + top-2), Gini | single view, fused |
| logit space | energy −T·logsumexp(z/T), z = fc(embedding), T = 1.330 | single view |
| cross-view disagreement | mutual information H(p̄) − mean H(pᵢ); disagreement (share of views whose argmax differs from the fused argmax) | fused, k ≥ 2 |
| feature space | squared Mahalanobis distance to the nearest class mean (shared covariance, relative ridge 1e-3); kNN cosine distance (k = 10) | single view |
| evidential (optional) | vacuity u = K/S | single view, fused |

Statistics of the feature-space scores are fitted on Normal strict-train embeddings only. Fused scores
are computed along the fixed sequence FRONT → CLOSER → TOP → BACK at k = 1..4 with no early stop; k = 1
is reported separately because the disagreement scores are undefined there. At the fused level, a
single-view score (energy, Mahalanobis, kNN) is the mean of its values over the observed views.

## Fusion methods (E2) and hyperparameter grids

All fusers are causal (they read only the observed views) and order-invariant (`policy/r1_fusion.py`).

| Method | Rule | Grid (selected on `policy_val`) |
| --- | --- | --- |
| `mean` | p̄ = mean pᵢ (v3) | — |
| `geo` | normalized geometric mean | — |
| `conf_lin` | linear pool, wᵢ ∝ exp(−β Hᵢ) | β ∈ {0, 0.5, 1, 2, 4, 8} |
| `conf_log` | log pool, same weights | β ∈ {0, 0.5, 1, 2, 4, 8} |
| `quality_prob` | wᵢ ∝ r̂ᵢ^γ, r̂ from the reliability model on probability features | γ ∈ {0, 0.5, 1, 2, 4}; pool ∈ {linear, log} |
| `quality_img` | same, image-quality features | same |
| `quality_all` | same, both feature groups | same |
| `evidential` (optional) | per-view Dirichlet from the EDL head, reduced Dempster combination (TMC) | KL annealing epochs ∈ {10, 20, 40} |
| `oracle_weight` | weights only the views that are right (uses the label) | diagnostic only, never compared or selected |

β = 0 and γ = 0 reproduce `mean` / `geo` bit for bit (tested), so every weighted method contains its
baseline in its grid.

## Reliability model

- **Label**: yᵢ = 1 if view i alone predicts the true class. Strict out-of-fold probabilities only.
- **Probability features**: entropy, MSP, margin, energy, view one-hot (6), Jensen–Shannon divergence
  to the mean of the other observed views (0 at k = 1) and a k = 1 indicator.
- **Image features** (computed once from the renders on the data machine and cached): mean brightness,
  dark-pixel ratio (< 30/255), RMS contrast, Laplacian variance, Canny edge density, mean HSV
  saturation, foreground–background contrast.
- **Model**: L2-regularized logistic regression on standardized features; L2 weight ∈ {0.001, 0.01,
  0.1, 1, 10} chosen by object-grouped 3-fold CV on strict train (log loss). Fitted once on all of strict
  train and frozen with its hash before any selection.
- **Training rows**: one row per (Normal train scene, FRONT-first subset with k = 1..4, view in that
  subset), i.e. 1,440 scenes × 26 subsets × k views. The label depends only on the view; the context
  features (JS divergence, k = 1 indicator) depend on which other views were observed, as they will at
  fusion time. Rows of one object share its CV fold.

## Selection and freeze

For each method, the grid point with the lowest mean NLL on Normal `policy_val` over the fixed sequence
at k = 2, 3, 4; ties within 1e-4 go to the higher accuracy, then to the simpler setting (smaller β or
γ, linear before log). The best non-softmax uncertainty score for E1 is the one with the highest fused
error-detection AUROC on Normal `policy_val` at k = 2..4 pooled. All choices, grids and input hashes are
written to `docs/results/r1/selection_frozen.json` with `test_evaluated: false` before any `dev_test`
evaluation; the evaluation stage refuses to run without it.

## Pre-registered

### Main comparisons (the only results called conclusions)

| # | Comparison | Where | Metrics |
| --- | --- | --- | --- |
| C1 | `quality_all` − `mean` | `dev_test`, each of Normal, low light, occlusion | accuracy, NLL |
| C2 | `conf_lin` − `mean` | same | accuracy, NLL |
| C3 | best non-softmax score − entropy (fused) | same | error-detection AUROC, AURC |

- **Sequence**: fixed sequence FRONT → CLOSER → TOP → BACK, no early stop; every method sees exactly the
  same views (asserted).
- **Statistic**: per scene, the difference averaged over k = 2, 3, 4 (C3: the AUROC / AURC over the
  pooled k = 2..4 rows of the resampled scenes); its mean over scenes, with a 95% percentile interval
  from 10,000 object-level bootstrap resamples (12 objects drawn with replacement, seed 0).
- **Reading**: a gain is claimed only when the interval excludes 0 in the favourable direction
  (higher accuracy, lower NLL, higher AUROC, lower AURC). C1–C3 give 18 intervals (3 comparisons ×
  3 conditions × 2 metrics); no multiple-comparison correction is applied, and this is stated with the
  results. If selection picks β = 0 or γ = 0, that method equals `mean` and its comparison is reported
  as "no difference by construction".
- **C3 candidates**: energy, mutual information, disagreement, Mahalanobis, kNN, and EDL vacuity if the
  EDL head is trained; the one compared is fixed by the `policy_val` selection above.

### Subsets for H2

Defined on the observed views' calibrated rows, without labels, for k ≥ 2:

- **conflict**: the observed views' argmaxes are not all equal;
- **uneven quality**: max − min of the observed views' MSP ≥ 0.4.

On these subsets accuracy, NLL and the rescue / harm rates relative to `mean` (new method right while
`mean` is wrong, and the reverse) are reported for every method; they are descriptive.

### H1 metrics

Error-detection AUROC (positive = wrong) and AURC, per condition, at the single-view and fused levels.

### Track B triggers

After Track A's E2 and E3 are frozen, Track B starts if any of these holds:

- **T1**: under both low light and occlusion, the C1 intervals for accuracy and NLL both include 0 or lie
  on the unfavourable side.
- **T2**: under occlusion, the reliability model's mean weight of the occluded views (FRONT, CLOSER) is
  not lower than that of the unoccluded view (BACK).
- **T3**: for every E1 score at the fused level (k = 2..4 pooled), under both shifts, the error-detection
  AUROC drops by more than 0.1 from Normal, and the mean score rises by less than 0.2 of its Normal
  standard deviation (a scale-free version of the uncertainty response: the model gets more wrong
  without becoming more uncertain).

Track B retrains the reliability model and reselects hyperparameters on strict train and `policy_val`
with real low light and occlusion added (R3's shifted banks), everything else unchanged. Its results
are exploratory: the shifts are no longer unseen and `dev_test` is reused after Track A's results.

## Descriptive results (no claims)

- E1: every score × level × k × condition with AUROC, AUPR-Error, FPR@95%TPR, AURC, E-AURC, selective
  accuracy at 80% / 90% coverage, NLL, ECE, adaptive ECE, Brier and high-confidence error rate (errors
  with MSP ≥ 0.9); raw (T = 1) versus calibrated (T = 1.330); risk–coverage curves and reliability
  diagrams.
- E2: all methods on the fixed sequence (k = 1..4), on all 26 FRONT-first subsets averaged by k, on the
  recorded view sequences of Full BC, the PPO variants and Random, and all-view fusion (k = 5, 6); OOD
  drop; per-class accuracy.
- E3: OOD drop per method; reliability weights by view under occlusion and their change under low light
  relative to Normal; uncertainty response under shift.
- E4: level 1 (final prediction only), level 2 (fused posterior in the policy state and the automatic
  stop, threshold 0.7 and threshold reselected on `policy_val` from {0.3, …, 1.3}), optional level 3
  (retrained BC and PPO-Scratch-NoSTOP), each with accuracy, views, cost, utility and termination shares.

## Headroom (Step 2)

Pre-registered rule: policy_val gap any-correct − mean over k = 2..4 ≥ 3 points → accuracy stays the lead
metric; < 2 points → the main conclusion moves to probability reliability (NLL, calibration, error
detection); in between → decided with the published v3 shift results. The outcome, the gap with its
object-level interval, and the decision are recorded here before E1 is run.

**Outcome (recorded 2026-11-23): `accuracy_lead`. Accuracy stays the lead metric of C1 and C2.**

Source: `docs/results/r1/headroom.json` (`scripts/r1_headroom.py`, run on the v3 tree after the Step 1 gate
passed; production bank `f268201d…` and strict bank `8ae62e62…` match the v3 record). Recorded after the
`select` stage froze the `policy_val` settings and before any R1 access to `dev_test`.

| Fixed-sequence subsets, k = 2..4 pooled (Normal) | policy_val (18 objects, 180 scenes) | strict train (72 objects, 1,440 scenes) |
| --- | ---: | ---: |
| `mean` fusion accuracy | 89.16% | 84.59% |
| any observed view correct | 95.62% | 92.28% |
| **gap any-correct − mean** | **6.47 pts** | 7.69 pts |
| 95% object-level interval (2,000 resamples, seed 0) | [0.56, 14.02] | [4.71, 11.04] |
| oracle weighting on the 0.1 simplex grid, linear / log pool | 95.84% / 96.11% | 92.76% / 93.06% |
| views disagree (conflict share) | 28.8% | 33.2% |
| `mean` accuracy: views agree / conflict | 95.76% / 72.82% | 93.24% / 67.17% |
| any-correct accuracy on conflict scenes | 95.29% | 90.36% |

- The policy_val point estimate (6.47 points) is above the 3-point threshold, so the rule gives
  `accuracy_lead` without consulting the shift results.
- The rule is applied to the point estimate, as pre-registered. The policy_val interval is wide (18
  objects) and its lower end lies below 2 points, so the size of the accuracy headroom is uncertain.
  The strict-train interval, on 72 objects, lies wholly above 3 points.
- The headroom sits in the conflict scenes: when the views disagree, `mean` is right on 73% of policy_val
  scenes, whereas at least one view is right on 95%. When the views agree there is almost no headroom.
- Both any-correct and the grid weighting are oracles (they use the label), so they bound what a
  label-free reliability weighting can recover from above; they are not achievable accuracies.
- NLL, calibration and error detection are still reported for every comparison (C1 and C2 already
  include NLL; C3 is error detection). Only the lead metric is set here.

## Interfaces

- **R3** reads `EvidenceState.per_view_probs` instead of inverting a mean fusion, and may use E1's
  AUROC / AURC tables to choose its risk signals.
- **R4** uses `EvidenceState.fused_probs` for confusable class pairs.
- In integration ablations R1's switch is `fuser="mean"` versus the selected fuser; view policy, stop
  rule and R2's reachability mask and cost stay fixed.

## Pipeline

| Script | Step | Reads | Writes (under `docs/results/r1/`) |
| --- | --- | --- | --- |
| `scripts/r1_sanity.py` | 1 | all six v3 artifacts | `sanity.json` |
| `scripts/r1_headroom.py` | 2 | Normal policy_val, strict train | `headroom*.csv`, `headroom.json` |
| `scripts/r1_quality_bank.py` | 7 (optional) | the renders of every bank view | `quality_bank.npz` |
| `scripts/run_r1.py --stage reliability` | 7 | strict train | `models/`, `reliability_model.json` |
| `scripts/run_r1.py --stage select` | 8 | policy_val (+ frozen policies for E4) | `selection_frozen.json`, `selection_*.csv` |
| `scripts/run_r1.py --stage e1 … e4` | 5, 9, 10, 11 | dev_test (refused without the freeze) | `e1_*`, `e2_*`, `e3_*`, `e4_*` |
| `scripts/report_r1.py` | 12 | the files above | figures, `README.md`, `evidence.json` |

Every `run_r1.py` stage refuses to run unless `sanity.json` reports a pass, and no R1 code path can load
the final test. Modules: `vision/reliability.py`, `vision/quality_features.py`, `policy/r1_fusion.py`,
`policy/r1_reliability_model.py`, `policy/r1_edl.py`, `evaluation/r1_data.py`, `evaluation/r1_methods.py`,
`evaluation/r1_stages.py`. E4 level 3 (retraining) is not implemented.

## Limitations stated up front

- `dev_test` has 12 objects (two per class) and has been used by every earlier experiment; a single
  object moves accuracy by several points.
- `policy_val` (18 objects, Normal only) is reused for every R1 selection.
- The reliability model learns from Normal data, which contains few low-quality views; whether it
  down-weights occluded or dark views is what E3 tests.
- Strict out-of-fold features are less confident than production features (mean entropy 0.739 versus
  0.480); fusion uses only the relative size of r̂, and γ is selected on production features.
- ECE on 120 scenes per condition is unstable; NLL and Brier are reported with it.
- No multiple-comparison correction is applied to C1–C3.

## Amendments

**A1 (2026-11-23, before any R1 access to real data).** Implementation details the text above left open,
fixed while writing the pipeline; no pre-registered comparison, grid or decision rule changes.

- E1 fused level: the posterior is the v3 mean fusion of the fixed-sequence prefix; the C3 score is chosen
  on that posterior.
- Reliability-model CV folds are the three strict outer folds (objects never straddle folds); L2 ties go to
  the stronger penalty.
- Image-quality features: the seven listed plus the foreground fraction (eight in total).
- EDL head: 60 epochs, Adam lr 1e-3, weight decay 1e-4, batch 256, seed 0, trained on every Normal
  strict-train view. The banks hold no `calibration`-split embeddings, so it is not temperature-scaled.
- E4 level 2 thresholds are chosen in the `select` stage, before any `dev_test` access: one threshold per
  fusion method, the highest mean utility on Normal `policy_val` pooled over the fixed sequence and every
  frozen BC / PPO checkpoint (Random excluded), ties → higher accuracy → fewer views.
- T3: a score whose AUROC is undefined under a condition (no errors) cannot show the drop, so it does not
  satisfy T3.
