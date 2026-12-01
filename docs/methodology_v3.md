# Methodology v3: the standardized protocol for the final study (2026-10-20)

This document defines the protocol of the next complete experiment. The main analysis compares
methods within this protocol only. It defines the protocol; the formal run and its results are
in [methodology_v3_result.md](methodology_v3_result.md).

- **Config:** `configs/methodology_v3.yaml`.
- **Manifest:** `data/manifests/methodology_v3/`, also at
  `YCB_Camera_Demo/assets/frozen_assets_methodology_v3.json`.
- **Tests:** `tests/test_methodology_v3.py`.

**Motivation.** Preliminary experiments revealed two methodological concerns: recognizer-state
leakage from a shared backbone, and confounding between BC initialization and learned stopping.
These motivated the strict OOF protocol and the 2×2 PPO design used here. Earlier runs (diversity
v3, methodology v2) are historical evidence, not baselines for this study.

## Object roles

| Role | Objects | Per class | Conditions | Used for |
| --- | ---: | ---: | --- | --- |
| `train` | 72 | 12 | Normal | Recognizer training; the policy-training pool (strict OOF states, BC demonstrations, PPO rollouts) |
| `recognizer_val` | 12 (new) | 2 | Normal | Recognizer early stopping and checkpoint selection only |
| `calibration` | 12 (new) | 2 | Normal | Recognizer temperature scaling only |
| `policy_val` | 18 | 3 | Normal | BC checkpoint selection and checkpoint/update selection within each PPO variant only |
| `dev_test` | 12 | 2 | Normal, low light, partial occlusion | Evaluation (a repeated development benchmark) |
| `final_test` | 30 | 5 | Normal, low light, partial occlusion | Evaluation only, through `--stage final --allow-final-test`; already used three times |

- **Disjoint roles.** All six roles are object-instance disjoint: no shared instance, uid,
  source checksum, geometry signature or family.
- **Unchanged objects.** The 72 `train` objects and the 18 `policy_val` objects are exactly the
  diversity-v3 train and val objects, unchanged.
- **Data split labels.** Rendered and prepared data keep each object's historical split label.
  `policy_val` objects are `val`, and `dev_test` objects are `test` (the `DATA_SPLIT` mapping in
  `simulation/methodology_v3.py`).

### The 24 development objects

- **Sources.** Two pools, both outside every frozen manifest:
  - 20 Objaverse-LVIS candidates that v2 downloaded, converted and previewed but never used
    (4 of them had since entered diversity v3 and were excluded);
  - new CC BY / CC0 downloads approved for this pass: 31 GLBs (432 MB), then a top-up of 12
    Objaverse metadata shards (43 MB) and 9 GLBs (31 MB) for mug and bowl.
- **Review.** Every candidate was converted with the unchanged v2 converter and previewed in the
  unchanged six-view preview mode, then reviewed against the existing acceptance standard:
  - correct category, single object, upright pose, valid material, complete target visible,
    view-dependent features;
  - near-invisible white or transparent models rejected.

  Of 56 candidates, 24 were accepted (4 per class), 16 kept as reserves and 16 rejected, with the
  reasons in `qa_review.json`. Within each class the four were chosen to differ in shape and
  appearance; for example, the four cameras are a rangefinder, a folding bellows camera, a
  twin-lens reflex and an SLR.
- **Independence**, enforced by `scripts/build_methodology_v3_manifest.py` and the tests: no
  accepted object shares a uid, source checksum, geometry signature or author with any of the 132
  existing objects or with another new object. Each is its own family.
- **Split.** Each accepted object's role and subtype are recorded in `qa_review.json`, and the
  manifest builder honors and checks that assignment.
  - In the classes with two subtype pairs, each role gets one object of each subtype, the lower
    uid going to `recognizer_val`: can (aerosol vs conventional drink/food can), bottle (wine vs
    non-wine) and bowl (unglazed earthenware vs glazed ceramic).
  - Mug, camera and laptop keep the original seed-20261020 assignment.
  - This correction was made once, before the formal run, after the first smoke run showed both
    aerosol cans in `recognizer_val`; it was not searched against recognizer performance.
- **Renders.** `scripts/collect_methodology_v3.py` reuses the diversity-v3 render loop unchanged:
  - the v2 renderer: same six views, FRONT definition, LEFT/RIGHT/TOP/BACK/CLOSER geometry,
    camera-distance convention, 0.25 m normalization, 512×512 resolution, background, Normal
    lighting and exposure, and seeding;
  - Normal only, 10 starts per object.

  Result: 240 groups and 1,440 images, all labels correct, no scale error, no role leakage,
  every view visible. The current renders are
  `outputs/methodology_v3_development_balanced_20261020/` (same protocol, corrected role labels);
  the first renders under the original split remain in `outputs/methodology_v3_development_20261020/`.

## Normal-only data flow

Training and every model-selection step use Normal renders only (`normal_only: true`):

| Data | Content |
| --- | --- |
| Recognizer training | Normal rows of the 72 train objects: v2 primary cache plus the diversity-v3 train/val supplement, condition-filtered (`run_training(train_conditions=("iid_normal",))`); 8,640 images. The v4 real-shift supplement (low light and occlusion only) is not used. |
| `recognizer_val` and `calibration` | The development cache (prepared with `development=True`), which accepts Normal rows only. |
| Policy bank | `build_shift_bank(train_val_conditions=("iid_normal",))` keeps Normal train and val groups only; dev_test keeps all three conditions for evaluation. |
| Strict OOF, BC, PPO, protocol replay, BC and PPO selection | All read Normal train or `policy_val` groups only. |

The pipeline refuses any shifted train or val group, and any recognizer_val or calibration object,
in a policy path (`_assert_selection_clean`).

Low light and partial occlusion appear only in evaluation, with Normal kept as the
in-distribution reference.

## Recognizer augmentation

`vision.train.AUGMENTATION_DEFAULTS` enables everything when the config says `augmentation: {}`.
The v3 config sets the following explicitly:

| Operation | v3 | Why |
| --- | --- | --- |
| Brightness scaling (0.08–1.0) | **off** (`brightness_probability: 0`) | Simulates the low-light shift |
| Gamma / exposure (0.8–1.25) | **off** (`gamma_probability: 0`) | Simulates exposure shift |
| Random erasing with a flat colour | **off** (`erase_probability: 0`) | Simulates occlusion |
| Horizontal flip | **on** (`flip_probability: 0.5`) | Geometric, not a target shift |
| 8-bit requantization | on | Rounds pixels back to 8 bits; no visual change |

A test checks that the configured augmentation only ever returns each image or its mirror.

## Separate selection responsibilities

| Selection | Uses | Never uses |
| --- | --- | --- |
| Recognizer early stopping and best checkpoint | `recognizer_val` (`run_training(development_dir=...)`) | `policy_val`, `calibration` |
| Recognizer temperature | `calibration` only (`calibration.json` records `fitted_on: calibration` and its instance IDs) | `recognizer_val`, `policy_val` |
| BC checkpoint (early stopping); checkpoint/update selection within each PPO variant | `policy_val` (prepared label `val`) | the recognizer's sets |

`policy_val` is used for BC checkpoint selection and for checkpoint/update selection within each
PPO variant. All four PPO variants are retained as separate experimental conditions for comparison;
none is chosen as a winner.

`run_training` raises in three cases:
- calibration objects overlap training or early-stopping objects;
- a held-out object appears in either selection set;
- early stopping or calibration data falls outside the training conditions.

## Strict OOF, Normal-only

The strict OOF design of methodology v2 is kept: class-stratified object-level outer folds
(4 held-out objects per class per fold). For each fold:

1. The fold recognizer trains with the unchanged recipe on the Normal images of the other 48
   training objects. Every image of the held-out objects is removed.
2. It early-stops on `recognizer_val` and fits its temperature on `calibration`.
3. The fold record lists the held-out, training, early-stopping and calibration IDs, the
   checkpoint and calibration hashes, the seed, the config and the training conditions. Its checks
   are recomputed from the ID lists:
   - held-out not in training, early stopping or calibration;
   - training not in early stopping or calibration;
   - early stopping not in calibration;
   - training equal to the fold's complement.
4. Only after those checks pass does the fold recognizer produce the held-out objects' calibrated
   probabilities and 512-d embeddings. Every Normal training group receives exactly one strict
   prediction, and the strict bank is re-verified after saving.

The production recognizer (all 72 training objects, the same early-stopping and calibration sets)
remains the only recognizer for `policy_val`, `dev_test` and `final_test`. The old
shared-backbone OOF heads are still computed on the production bank for reference, but no policy
trains on them.

## STOP semantics

- **The initial observation is FRONT.**
- **Learned (explicit) STOP:** a BC or PPO policy may select `STOP` at any decision point,
  including immediately after the initial FRONT observation. `STOP` adds no view.
- **Automatic confidence-threshold stop:** the replay ends the episode when the fused entropy is
  at or below 0.7 nats and at least `min_views = 2` views were observed.
- **The minimum-view constraint applies only to automatic confidence-based termination; learned
  policies may select STOP after the initial observation.**
- **Budget:** 4 views including FRONT. The budget check precedes the confidence check.
- **Recording:** the termination reason (`policy_stop`, `confidence_threshold`,
  `budget_exhausted`) and the `unresolved` flag are recorded separately.
- **NoSTOP PPO variants** mask `STOP` (six outputs kept). Their episodes end only by the automatic
  rules.
- **One rule everywhere.** The offline replay, the PPO environment, the online controller
  (`integration/controller.py`) and the live Isaac worker (`integration/live_policy.py`) all apply
  `ShiftProtocol.may_stop`, with `CONFIDENCE_STOP_MIN_VIEWS = 2` as the shared default.

## One movement-cost coefficient: 0.02

λ_teacher = λ_oracle = λ_PPO = λ_utility = 0.02 (`movement_cost_weight: 0.02`). The pipeline
refuses any config where the teacher, oracle, PPO reward or utility weight differs.

Only the coefficient is unified; the objectives remain different:
- The **Oracle and BC teacher** score a movement as the current fused entropy minus the
  resulting fused entropy after that candidate view, minus 0.02 × normalized movement cost.
  This is an entropy-reduction surrogate.
- The **PPO reward** is task correctness at termination minus 0.02 × normalized movement cost.
- The **reported utility** is accuracy minus 0.02 × mean normalized cost.

## The 531-d belief-aware policy state

```text
[ latest_embedding (512), fused_class_probabilities (6), fused_predictive_entropy (1),
  current_view_onehot (6), view_history_mask (6) ]  = 531
```

- **Probabilities.** The fused probabilities are the mean of the calibrated per-view
  probabilities of the views already acquired, in class order mug, bottle, can, bowl, camera,
  laptop. No future view and no label enters the state.
- **Legal action mask.** It is an output (logit) mask, not part of the 531 inputs.
- **Shared by BC and PPO.** BC (`bc.training.belief_state`) and all four PPO variants
  (`ppo.belief_state`) use exactly this vector, in this order, and the pipeline requires the two
  flags to agree. PPO-BC therefore starts from the BC actor exactly.
- **Recording.** Demonstrations record `class_probabilities` only when asked, so earlier 525-d
  artifacts are unchanged. Checkpoints record `belief_state`. 525-d checkpoints still load.
- **Not added in this pass:** recurrent or attention history encoders, and pooled historical
  embeddings.

## One embedding normalization for every policy

`shared_policy_normalization: true` computes a single embedding mean and SD once, from every view
embedding of the strict Normal training bank (SD floor 1e-4). It is saved as
`normalization/policy_normalization.pt`, and its hash is written into the BC and PPO stage
recipes.

| Policy | Initialization | Normalization |
| --- | --- | --- |
| Full BC | — | Trains with the shared statistic |
| PPO-BC, PPO-BC-NoSTOP | Load the BC actor | Must carry the identical statistic, or training refuses |
| PPO-Scratch, PPO-Scratch-NoSTOP | Random actor | The same statistic |

State preprocessing is therefore identical across the 2×2, which isolates only initialization
(BC or Scratch) and learned STOP (on or off). Hyperparameters, seeds, reward, data and the
selection rule are shared, and the variant validator rejects anything else.

## The privileged one-step entropy-reduction Oracle

The Oracle (also the BC teacher) inspects the actual candidate next view in the offline bank and
scores it by the resulting reduction in fused predictive entropy minus 0.02 × movement cost. STOP
scores 0. It never sees the ground-truth class.

It is one-step greedy. It is not optimal, not globally planned, and not a performance upper bound.

## Clairvoyant task-utility ceiling (evaluation only)

`evaluation/clairvoyant_ceiling.py` and `scripts/clairvoyant_ceiling.py` estimate the achievable
headroom under the frozen system. For every evaluated scene:
1. Start from FRONT and enumerate every legal trajectory with the replay semantics: budget first,
   then the automatic confidence stop with `min_views`, then explicit STOP or any unvisited view.
   There are no revisits; fusion and costs are the protocol's.
2. Score each trajectory as U = 1[final prediction = ground truth] − 0.02 × total movement cost,
   using the label for this diagnostic only.
3. Report:
   - whether any legal trajectory classifies the scene correctly;
   - the best achievable utility;
   - each policy's gap to it;
   - whether each policy failure was recoverable by another legal trajectory.

It is not a policy, teacher, reward or selection tool. It runs only after the benchmark has
frozen every selection. A test checks that no training, selection or pipeline module references
it.

## Commands

Run these from `D:\robot_rl\ycb-camera-pilot` (data and renders are already in place):

```powershell
# full study: prepare, recognizer, bank, fold recognizers, strict bank, rule, BC, four PPO variants, benchmark
D:\robot_rl\YCB_Camera_Demo\run_methodology_v3.ps1
# or stage by stage
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v3.yaml --output-root <root> --stage prepare,recognizer,bank,oof_recognizers,strict_bank,protocol,bc
.venv\Scripts\python.exe scripts\run_shift_pipeline.py --config configs\methodology_v3.yaml --output-root <root> --stage ppo --ppo-variant ppo_bc
#   (repeat for ppo_bc_nostop, ppo_scratch, ppo_scratch_nostop), then --stage benchmark
# evaluation-only ceiling, after the benchmark
.venv\Scripts\python.exe scripts\clairvoyant_ceiling.py --run-root <root>
# rebuild the manifest or re-render the development objects (already done)
.venv\Scripts\python.exe scripts\build_methodology_v3_manifest.py
D:\robot_rl\YCB_Camera_Demo\run_methodology_v3_development.ps1
```

## First smoke validation, before the split correction (2026-10-20)

This section is kept as a record. The stages `prepare` through `bc` ran once into
`YCB_Camera_Demo/outputs/methodology_v3_20261020` (now superseded) to check the real-data path. The PPO and benchmark stages are covered by the CPU tests only. These
are protocol checks, not results.

| Stage | What it checked |
| --- | --- |
| Recognizer | 8,640 Normal training images from 72 objects; early stopping on 720 recognizer_val images (12 objects); temperature fitted on 720 calibration images (12 objects) only; flip-only augmentation |
| Banks | train 1,440 and val (policy_val) 180 groups, all Normal; dev_test 360 groups in all three conditions |
| Fold recognizers | 48 training, 24 held-out, 12 early-stopping and 12 calibration objects each; every recomputed disjointness check passed |
| Rule | Cost weight 0.02, with the teacher protocol identical to the benchmark protocol |
| Full BC | 531-d input on all three seeds; embedding normalization identical to the shared file, whose hash is in the recipe |

**Finding (resolved by the one-time split correction above): the recognizer early-stopped before
fine-tuning.**
- **What happened.** recognizer_val loss is lowest at epoch 2 of the five head-only epochs. After
  backbone fine-tuning, recognizer_val accuracy rises (up to 81% at epoch 8), but the loss rises
  too. Loss-based selection therefore keeps a linear probe on the ImageNet backbone. The fold
  recognizers behave the same way (best epochs 2, 4 and 2).
- **Why.** Almost all of the gap comes from the two aerosol cans, which the fixed-seed assignment
  put in recognizer_val. The training set's 12 cans are all drink or food cans, so the aerosols
  are a can sub-type absent from training. The recognizer classifies them as bottles about 90% of
  the time (10% and 15% accuracy).
- **Side effect.** The calibration split holds no aerosols, so the two 12-object selection sets
  differ: 70% vs 90% accuracy at the selected checkpoint.
- **Consequence.** With a backbone that was never fine-tuned, strict and shared OOF features
  barely differ (held-out single-view accuracy 73–83% for both).
- **Resolution.** The development roles were rebalanced by subtype (one aerosol per role, and
  likewise for bottles and bowls). The checkpoint-selection metric, architecture, learning rate,
  data and augmentation were not changed. The recognizer smoke after the correction is reported in
  [methodology_v3_result.md](methodology_v3_result.md).

## Implementation notes and limitations

- **Defaults unchanged.** Every option is off by default. With defaults, a tiny PPO run and a tiny
  recognizer run give bit-identical weights to the pre-methodology code, so historical configs
  behave as before.
- **Recognizer validation.** The `recognizer_val` and `calibration` sets are small: 12 objects,
  120 scenes and 720 images each.
- **Lower-contrast development objects.** One bowl (`842e26f6`) and one cup (`2ce176f5`) with
  white bodies are reserves, not selected. The selected objects avoid near-invisible white
  appearances, so `recognizer_val` and `calibration` contain fewer low-contrast objects than
  `train`.
- **The Surface Pro.** One laptop is a 2-in-1 (kickstand screen with keyboard). It was accepted
  because it reads as an opened laptop.
- **No synthetic shifts.** Strict OOF and `normal_only` support rendered data only.
- **Evaluation sets are not untouched.** `dev_test` is a repeated benchmark, and `final_test` has
  been evaluated three times before this protocol. No selection may use either.
