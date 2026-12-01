# Methodology v3 — results (2026-10-20)

- **Design:** [methodology_v3.md](methodology_v3.md).
- **Config:** `configs/methodology_v3.yaml`; manifest `data/manifests/methodology_v3/`.
- **Formal output tree:** `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_formal_20261020`.
- **Recognizer smoke tree:** `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_recognizer_smoke_20261020`.
- **Compact evidence:** [docs/results/methodology_v3/](results/methodology_v3/README.md).

This is the primary experiment of the project. The diversity-v3 and methodology-v2 runs used other
roles, other selection data and other costs, so they are not the comparison here.

## A. Protocol facts

**Code and inputs**
- **Code that ran:** commit `1a62ac7` on `feature/methodology-v3-final`.
  - The formal run is bound to the hashes of every file in the pipeline's `CODE_DEPENDENCIES`.
  - Later commits add only the report tooling and these documents.
- **Config:** `configs/methodology_v3.yaml` (SHA-256 `0d0fc400…`).
- **Manifest:** `frozen_assets_methodology_v3.json` (SHA-256 `3f12ffcd…`).

**Object roles** (132 objects, 6 classes, Normal light for training and every selection)

| Role | Objects | Per class | Use |
| --- | ---: | ---: | --- |
| `train` | 72 | 12 | Recognizer training; policy-training pool (strict out-of-fold features) |
| `recognizer_val` | 12 | 2 | Recognizer early stopping / checkpoint selection |
| `calibration` | 12 | 2 | Temperature scaling only |
| `policy_val` | 18 | 3 | BC checkpoint selection and checkpoint/update selection within each PPO variant |
| `dev_test` | 12 | 2 | Evaluation in Normal, Low light and Partial occlusion (repeated benchmark) |
| `final_test` | 30 | 5 | Evaluated once after the freeze, in all three conditions (section E); its fourth use |

**Development-role correction (made once, before this run).**
- The 24 development objects are unchanged. Their roles and subtypes are recorded in
  `qa_review.json`, and the manifest builder honors and checks them.
- In can, bottle and bowl, each role now gets one object of each subtype; the lower uid of each
  pair goes to `recognizer_val`.

| Class | `recognizer_val` | `calibration` |
| --- | --- | --- |
| can | `10ac5e64` (aerosol), `476b23ff` (conventional) | `e8672910` (aerosol), `663b5edc` (conventional) |
| bottle | `13f29fef` (wine), `40f7bac9` (non-wine) | `d81bcea0` (wine), `7f2daeea` (non-wine) |
| bowl | `15b103f8` (earthenware), `610e1178` (glazed) | `29a9f102` (earthenware), `9e297d68` (glazed) |
| mug | `047462f5`, `82e943e3` | `543c9a06`, `a564a111` |
| camera | `072a06f2`, `384ae2f1` | `0e0b88c0`, `c9f7688b` |
| laptop | `6f4a0b64`, `933b943b` | `4c23ef1c`, `e1211c16` |

Six objects changed role relative to the first assignment: `13f29fef`, `476b23ff`, `610e1178`
moved to `recognizer_val`; `29a9f102`, `7f2daeea`, `e8672910` moved to `calibration`.

**Development renders.**
- The 24 objects were re-rendered with the unchanged protocol into
  `outputs/methodology_v3_development_balanced_20261020`. QA:
  - 240 groups and 1,440 images, Normal only;
  - 0 wrong labels, 0 scale errors, 0 role leakage;
  - every view visible.
- Seeds, camera poses and scene parameters are identical to the first render.
- Pixel hashes differ: renders are not bit-reproducible across Isaac sessions.

**Models and rules**
- **Recognizer:** ImageNet-pretrained ResNet18 at 224 px.
  - 5 head epochs (lr 1e-3), then up to 25 fine-tuning epochs (backbone 1e-5, head 1e-4, cosine).
  - Checkpoint = lowest `recognizer_val` loss; patience 7 during fine-tuning.
  - Augmentation: horizontal flip only. No brightness, gamma or erasing.
  - Temperature fitted on `calibration` only.
- **Strict OOF:** three outer folds of 24 training objects (seed 20261008).
  - Each fold recognizer trains on the other 48 objects with the same `recognizer_val` and
    `calibration`.
  - BC and PPO train on these held-out features (`strict_bank`, 1,980 groups).
  - The production recognizer serves `policy_val` and `dev_test`.
- **Episode rule:**
  - Mean fusion of calibrated per-view probabilities; budget 4 views including `FRONT`.
  - The automatic confidence stop needs ≥ 2 views and entropy ≤ 0.7 nats; the budget check
    comes first.
  - Learned `STOP` is legal from the first view.
  - The online controller and the live Isaac worker now apply the same rule
    (`CONFIDENCE_STOP_MIN_VIEWS = 2`).
- **Cost:** one movement-cost weight, 0.02, everywhere (teacher, oracle, PPO reward, utility).
  - Utility = correct − 0.02 × travel normalized by camera radius.
- **State:** 531-d state — embedding 512, fused class probabilities 6, entropy 1, current view 6,
  history 6.
  - The legal-action mask is applied to outputs only.
  - BC and all four PPO variants share one embedding normalization.
- **BC:** Full BC imitates the one-step entropy-reduction Oracle (cost 0.02), which is identical to
  the benchmark Oracle. Checkpoint = lowest `policy_val` loss (patience 10, at most 60 epochs).
- **PPO 2×2:** variants differ only in initialization (BC or random) and whether `STOP` is allowed.
  - Seeds 11, 23, 37; 200 updates × 256 episodes.
  - Evaluated on `policy_val` every 10 updates. Within each variant and seed, the update is chosen
    by (utility, accuracy, −views, −update).
  - All four variants go to the benchmark as separate conditions. No winner is chosen.
- **Benchmark:** frozen models, `selection_frozen.json` written before any `dev_test` replay.
  - 22 method/seed runs; 11,880 episodes (3,960 `policy_val`, 7,920 `dev_test`).
- **Ceiling:** the evaluation-only clairvoyant ceiling ran after the benchmark.
- **Final test:** after the benchmark and the write-up of sections A–D, the frozen models were
  replayed once on the 30 final-test objects through the guarded `--stage final
  --allow-final-test` (19,800 episodes), and the ceiling was recomputed with them. Nothing was
  changed or selected afterwards.

## B. Recognizer smoke and gate

Stages `prepare`, `recognizer`, `bank`, `oof_recognizers` and `strict_bank` ran into the smoke
tree after the split correction. Tables: `docs/results/methodology_v3/recognizer_smoke/`.

**Gate.** All 20 structural checks passed:
- roles of the training, early-stopping and calibration sets;
- Normal-only training and no test images;
- fold records, fold training = train minus held-out, and folds partitioning the 72 objects;
- strict-bank provenance and no shifted train or validation groups.

The gate checks structure only. The findings below are recorded, not acted on: no metric,
architecture, learning rate, data or augmentation was changed.

**Production recognizer** (`recognizer_val` loss per epoch; epochs 1–5 head, 6–12 fine-tune):

| Epoch | 1 | 2 | **3** | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Val loss | .653 | .616 | **.614** | .644 | .637 | .919 | .855 | .840 | 1.031 | 1.105 | 1.111 | 1.098 |
| Val acc (%) | 78.1 | 78.6 | **78.2** | 77.4 | 78.1 | 80.4 | 80.0 | 85.7 | 81.1 | 79.0 | 80.1 | 81.1 |

- **Selection:** the best epoch is 3, in the **head** stage. Fine-tuning raised `recognizer_val`
  accuracy to 85.7% (epoch 8) but never got below the head's loss, so early stopping ended at
  epoch 12.
- **Temperature:** 1.330, fitted on `calibration`.
- **Calibration metrics:**
  - on `calibration`: NLL 0.558 → 0.527 and ECE 0.074 → 0.059;
  - on `recognizer_val`: accuracy 78.2%, NLL 0.614 → 0.615, ECE 0.081 → 0.084.
- **Class-wise recall** (per-view, uncalibrated argmax):

| Set | mug | bottle | can | bowl | camera | laptop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `recognizer_val` | .64 | .84 | .58 | .92 | .94 | .77 |
| `calibration` | .53 | .99 | .53 | .97 | .98 | .97 |

**Strict OOF folds** (every fold also selected a head-only epoch):

| Fold | Best epoch | T | `recognizer_val` acc | Held-out strict acc / NLL | Held-out shared-embedding acc / NLL |
| --- | ---: | ---: | ---: | --- | --- |
| 0 | 5 | 1.465 | 82.4% | 85.0% / 0.472 | 84.3% / 0.425 |
| 1 | 4 | 1.087 | 75.0% | 72.7% / 0.706 | 72.8% / 0.764 |
| 2 | 2 | 1.015 | 73.6% | 79.5% / 0.631 | 80.6% / 0.652 |

Pooled over the 1,440 held-out training scenes:

| Features | Single-view acc | FRONT acc | Mean entropy | FRONT entropy ≤ 0.7 | NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 79.1% | 78.8% | 0.739 | 48.3% | 0.603 |
| Shared-embedding OOF heads | 79.2% | 79.0% | 0.480 | 68.8% | 0.614 |

**Findings**
- **Frozen backbone.** Every recognizer selected a head-only epoch, so the backbone in use is the
  frozen ImageNet ResNet18.
  - Head training does not depend on the selection set.
  - So the shared-embedding probabilities, and folds that chose the same epoch, are bit-identical
    to the superseded first smoke run.
- **Strict vs shared.** Strict features have about the same accuracy as the shared-embedding OOF
  heads but are less confident: mean entropy 0.74 vs 0.48. BC and PPO therefore train on
  less-confident states than the production recognizer shows them at evaluation.
- **Hard classes.** Can and mug remain the hardest classes on both selection sets.
- **Reproducibility.** The formal run reproduced the smoke recognizers bit for bit: same
  curves, best epochs, temperatures and metrics.

## C. Formal results

### Recognizer and strict OOF

Identical to section B (`recognizer_*.csv` and `strict_oof_report.json` in the evidence folder).

### Full BC

- **Training data:**
  - 21,483 decision states on strict training features and 2,429 on `policy_val`.
  - Teacher actions in training: LEFT 1,909, RIGHT 2,149, TOP 1,413, BACK 1,853, CLOSER 8,873,
    STOP 5,286.

| Seed | Best epoch | Epochs run | `policy_val` loss | Teacher agreement | Oracle regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 1 | 11 | 1.215 | 52.7% | 0.041 |
| 23 | 1 | 11 | 1.246 | 46.4% | 0.049 |
| 37 | 1 | 11 | 1.199 | 51.3% | 0.043 |

`policy_val` loss was lowest after the first epoch for every seed, so all three BC checkpoints
are one epoch of training. This is recorded as a finding; the selection rule was not changed.

### PPO, per variant and seed (`policy_val`, the selection data)

Termination shares come from the benchmark's `policy_val` replay of the selected checkpoint.

| Variant | Seed | Best update | Accuracy | Views | Cost | Utility | Wrong STOP | STOP / confidence / budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PPO-BC | 11 | 30 | 89.44% | 1.88 | 0.49 | 0.8847 | 19 | 52 / 48 / 0% |
| PPO-BC | 23 | 40 | 90.00% | 1.89 | 0.65 | 0.8870 | 18 | 58 / 41 / 1% |
| PPO-BC | 37 | 60 | 90.00% | 1.71 | 0.41 | 0.8918 | 18 | 63 / 37 / 1% |
| PPO-BC-NoSTOP | 11 | 150 | 91.67% | 2.85 | 1.64 | 0.8838 | 0 | 0 / 58 / 42% |
| PPO-BC-NoSTOP | 23 | 110 | 90.56% | 2.88 | 1.70 | 0.8715 | 0 | 0 / 57 / 43% |
| PPO-BC-NoSTOP | 37 | 160 | 90.56% | 2.84 | 1.67 | 0.8721 | 0 | 0 / 58 / 42% |
| PPO-Scratch | 11 | 30 | 88.89% | 1.76 | 0.47 | 0.8794 | 20 | 62 / 34 / 3% |
| PPO-Scratch | 23 | 50 | 90.56% | 1.93 | 0.72 | 0.8911 | 17 | 58 / 34 / 8% |
| PPO-Scratch | 37 | 40 | 90.00% | 1.91 | 0.73 | 0.8854 | 15 | 65 / 31 / 4% |
| PPO-Scratch-NoSTOP | 11 | 90 | 91.11% | 2.87 | 1.76 | 0.8759 | 0 | 0 / 57 / 43% |
| PPO-Scratch-NoSTOP | 23 | 180 | 91.11% | 2.86 | 1.69 | 0.8772 | 0 | 0 / 58 / 42% |
| PPO-Scratch-NoSTOP | 37 | 40 | 90.56% | 2.83 | 1.69 | 0.8717 | 0 | 0 / 59 / 41% |

Validation curves every 10 updates: `ppo_validation_curves.csv`.

### Benchmark: method × condition

Seed mean ± sample SD; deterministic methods have one seed. Cost is mean travel normalized by
camera radius.

**`policy_val`, Normal** (18 objects, 180 scenes; this is the selection data, shown for reference)

| Method | Accuracy (%) | Views | Cost | Utility |
| --- | ---: | ---: | ---: | ---: |
| Front only | 82.78 | 1.00 | 0.00 | 0.8278 |
| Random | 90.37 ± 1.40 | 2.99 ± 0.02 | 2.67 ± 0.07 | 0.8503 ± 0.0151 |
| Coverage | 87.78 | 2.98 | 3.66 | 0.8047 |
| Fixed sequence | 90.56 | 2.87 | 1.60 | 0.8736 |
| Oracle (privileged) | 88.89 | 1.96 | 0.98 | 0.8694 |
| Full BC | 88.52 ± 0.32 | 2.24 ± 0.06 | 0.97 ± 0.08 | 0.8659 ± 0.0017 |
| PPO-BC | 89.81 ± 0.32 | 1.83 ± 0.10 | 0.52 ± 0.12 | 0.8878 ± 0.0036 |
| PPO-BC-NoSTOP | 90.93 ± 0.64 | 2.86 ± 0.02 | 1.67 ± 0.03 | 0.8758 ± 0.0069 |
| PPO-Scratch | 89.81 ± 0.85 | 1.87 ± 0.10 | 0.64 ± 0.15 | 0.8853 ± 0.0059 |
| PPO-Scratch-NoSTOP | 90.93 ± 0.32 | 2.85 ± 0.02 | 1.72 ± 0.04 | 0.8750 ± 0.0029 |

**`dev_test`, Normal** (12 objects, 120 scenes per seed)

| Method | Accuracy (%) | Views | Cost | Utility |
| --- | ---: | ---: | ---: | ---: |
| Front only | 91.67 | 1.00 | 0.00 | 0.9167 |
| Random | 96.39 ± 0.96 | 2.61 ± 0.03 | 2.22 ± 0.04 | 0.9194 ± 0.0092 |
| Coverage | 92.50 | 2.54 | 2.91 | 0.8668 |
| Fixed sequence | 98.33 | 2.33 | 0.91 | 0.9651 |
| Oracle (privileged) | 95.00 | 1.81 | 0.71 | 0.9358 |
| Full BC | 93.89 ± 0.48 | 2.06 ± 0.05 | 0.86 ± 0.03 | 0.9216 ± 0.0048 |
| PPO-BC | 93.06 ± 0.48 | 1.79 ± 0.23 | 0.58 ± 0.21 | 0.9189 ± 0.0019 |
| PPO-BC-NoSTOP | 94.44 ± 0.48 | 2.32 ± 0.03 | 0.98 ± 0.06 | 0.9248 ± 0.0058 |
| PPO-Scratch | 92.22 ± 0.96 | 1.63 ± 0.16 | 0.49 ± 0.22 | 0.9125 ± 0.0082 |
| PPO-Scratch-NoSTOP | 95.00 ± 0.83 | 2.33 ± 0.01 | 1.02 ± 0.01 | 0.9297 ± 0.0084 |

**`dev_test`, Low light**

| Method | Accuracy (%) | Views | Cost | Utility |
| --- | ---: | ---: | ---: | ---: |
| Front only | 90.00 | 1.00 | 0.00 | 0.9000 |
| Random | 91.67 ± 0.83 | 2.88 ± 0.02 | 2.60 ± 0.03 | 0.8647 ± 0.0078 |
| Coverage | 90.00 | 2.84 | 3.43 | 0.8314 |
| Fixed sequence | 93.33 | 2.76 | 1.46 | 0.9042 |
| Oracle (privileged) | 93.33 | 1.94 | 0.86 | 0.9160 |
| Full BC | 92.78 ± 1.27 | 1.97 ± 0.17 | 0.74 ± 0.15 | 0.9130 ± 0.0100 |
| PPO-BC | 89.44 ± 3.76 | 1.88 ± 0.28 | 0.78 ± 0.29 | 0.8789 ± 0.0405 |
| PPO-BC-NoSTOP | 93.89 ± 0.48 | 2.77 ± 0.01 | 1.63 ± 0.04 | 0.9064 ± 0.0042 |
| PPO-Scratch | 92.78 ± 3.37 | 1.94 ± 0.36 | 0.86 ± 0.37 | 0.9106 ± 0.0317 |
| PPO-Scratch-NoSTOP | 94.44 ± 1.92 | 2.77 ± 0.03 | 1.67 ± 0.14 | 0.9111 ± 0.0172 |

**`dev_test`, Partial occlusion**

| Method | Accuracy (%) | Views | Cost | Utility |
| --- | ---: | ---: | ---: | ---: |
| Front only | 85.00 | 1.00 | 0.00 | 0.8500 |
| Random | 96.67 ± 0.83 | 3.36 ± 0.05 | 3.26 ± 0.06 | 0.9014 ± 0.0085 |
| Coverage | 91.67 | 3.15 | 3.94 | 0.8378 |
| Fixed sequence | 95.83 | 3.45 | 2.33 | 0.9117 |
| Oracle (privileged) | 94.17 | 2.41 | 1.95 | 0.9026 |
| Full BC | 94.17 ± 0.83 | 2.79 ± 0.12 | 1.71 ± 0.07 | 0.9074 ± 0.0083 |
| PPO-BC | 89.72 ± 2.10 | 2.18 ± 0.21 | 0.98 ± 0.17 | 0.8775 ± 0.0203 |
| PPO-BC-NoSTOP | 96.67 ± 0.83 | 3.46 ± 0.01 | 2.49 ± 0.05 | 0.9169 ± 0.0094 |
| PPO-Scratch | 88.61 ± 2.10 | 1.97 ± 0.14 | 0.76 ± 0.21 | 0.8709 ± 0.0246 |
| PPO-Scratch-NoSTOP | 97.22 ± 0.48 | 3.45 ± 0.03 | 2.58 ± 0.09 | 0.9206 ± 0.0059 |

**How episodes end on `dev_test`** (seed-mean share: learned STOP / confidence stop / budget)

| Method | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| Full BC | 21 / 71 / 8% | 50 / 47 / 4% | 45 / 24 / 31% |
| PPO-BC | 38 / 59 / 3% | 59 / 38 / 3% | 69 / 25 / 6% |
| PPO-Scratch | 57 / 42 / 1% | 57 / 33 / 10% | 73 / 24 / 3% |
| PPO-BC-NoSTOP | 0 / 86 / 14% | 0 / 63 / 37% | 0 / 29 / 71% |
| PPO-Scratch-NoSTOP | 0 / 85 / 15% | 0 / 62 / 38% | 0 / 29 / 71% |
| Fixed sequence | 0 / 84 / 16% | 0 / 63 / 37% | 0 / 29 / 71% |
| Oracle (privileged) | 36 / 63 / 1% | 38 / 62 / 1% | 42 / 49 / 9% |

**Per class (`dev_test`, seed-mean accuracy).**
- Mug is the main source of errors on Normal: Front only 0.50, Fixed sequence 0.90, Full BC 0.63,
  PPO-BC 0.58, PPO-Scratch-NoSTOP 0.70.
- Camera is the main source under Low light: Front only 0.55, Fixed 0.70, Full BC 0.58,
  PPO-BC 0.63, PPO-Scratch-NoSTOP 0.77.
- Full table: `development_per_class.csv`.

### Statistical comparisons

**Seed-paired PPO minus Full BC** (`dev_test` utility; mean ± SD over three seed pairs; seeds where
PPO is better):

| Variant | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| PPO-BC | −0.0027 ± 0.0044 (1/3) | −0.0341 ± 0.0363 (0/3) | −0.0298 ± 0.0225 (0/3) |
| PPO-BC-NoSTOP | +0.0031 ± 0.0053 (2/3) | −0.0067 ± 0.0110 (1/3) | +0.0095 ± 0.0145 (3/3) |
| PPO-Scratch | −0.0091 ± 0.0088 (0/3) | −0.0024 ± 0.0232 (2/3) | −0.0365 ± 0.0298 (0/3) |
| PPO-Scratch-NoSTOP | +0.0080 ± 0.0102 (2/3) | −0.0019 ± 0.0256 (1/3) | +0.0132 ± 0.0135 (2/3) |

**Object-level paired bootstrap** (`development_method_bootstrap.csv`).
- Method: per-object values are seed-averaged, then the 12 objects are resampled 10,000 times
  for a percentile 95% interval.
- Coverage: 108 interval estimates (18 method pairs × 3 conditions × {accuracy, utility}), with no
  multiple-comparison correction. About 5 would exclude zero by chance alone at this level.
- 13 intervals exclude zero:

| A − B | Condition | Field | Difference | 95% interval | Objects A / B better |
| --- | --- | --- | ---: | --- | --- |
| Full BC − Coverage | Normal | utility | +0.055 | [+0.031, +0.093] | 12 / 0 |
| Full BC − Coverage | Low light | utility | +0.082 | [+0.042, +0.140] | 12 / 0 |
| Full BC − Coverage | Occlusion | utility | +0.070 | [+0.020, +0.151] | 11 / 1 |
| Random − Fixed | Normal | utility | −0.046 | [−0.086, −0.023] | 0 / 12 |
| Random − Fixed | Low light | utility | −0.040 | [−0.087, −0.004] | 1 / 11 |
| Fixed − Front only | Occlusion | accuracy | +10.8 pt | [+3.3, +20.0] | 5 / 0 |
| Full BC − Front only | Occlusion | accuracy | +9.2 pt | [+1.9, +17.8] | 5 / 1 |
| Full BC − Fixed | Occlusion | accuracy | −1.7 pt | [−3.1, −0.3] | 0 / 4 |
| Random − Full BC | Occlusion | accuracy | +2.5 pt | [+0.6, +5.0] | 4 / 0 |
| PPO-BC-NoSTOP − Full BC | Occlusion | accuracy | +2.5 pt | [+0.6, +5.0] | 4 / 0 |
| PPO-Scratch − PPO-Scratch-NoSTOP | Occlusion | accuracy | −8.6 pt | [−20.0, −0.3] | 0 / 4 |
| PPO-Scratch − Fixed | Occlusion | accuracy | −7.2 pt | [−17.2, −0.6] | 0 / 4 |
| PPO-Scratch-NoSTOP − Fixed | Normal | utility | −0.036 | [−0.100, −0.000] | 0 / 7 |

- **Other 2×2 contrasts:** every interval not listed above includes zero. This covers BC vs
  random initialization within each STOP setting, and STOP vs NoSTOP within each initialization;
  the one exception is the PPO-Scratch occlusion accuracy row in the table.
- **PPO vs Fixed sequence on utility:** no PPO variant's interval lies above zero in any
  condition.

### Clairvoyant ceiling (evaluation only)

The ceiling enumerates every legal trajectory of each scene and picks the best one using the
ground-truth label. It is a reference, not a policy: no deployable method can reach it.

| Split / condition | Scenes | Ceiling accuracy | Ceiling utility | Ceiling views |
| --- | ---: | ---: | ---: | ---: |
| `policy_val` / Normal | 180 | 95.00% | 0.9475 | 1.14 |
| `dev_test` / Normal | 120 | 100.00% | 0.9985 | 1.09 |
| `dev_test` / Low light | 120 | 98.33% | 0.9822 | 1.09 |
| `dev_test` / Occlusion | 120 | 99.17% | 0.9887 | 1.14 |

Mean utility gap to the ceiling on `dev_test` (ceiling minus policy utility, per scene, seed-pooled):

| Method | Normal | Low light | Occlusion |
| --- | ---: | ---: | ---: |
| Fixed sequence | 0.033 | 0.078 | 0.077 |
| Oracle (privileged) | 0.063 | 0.066 | 0.086 |
| Full BC | 0.077 | 0.069 | 0.081 |
| PPO-BC | 0.080 | 0.103 | 0.111 |
| PPO-BC-NoSTOP | 0.074 | 0.076 | 0.072 |
| PPO-Scratch | 0.086 | 0.072 | 0.118 |
| PPO-Scratch-NoSTOP | 0.069 | 0.071 | 0.068 |
| Front only | 0.082 | 0.082 | 0.139 |
| Random | 0.079 | 0.118 | 0.087 |
| Coverage | 0.132 | 0.151 | 0.151 |

**Recoverable failures.** A failed episode is recoverable if some legal trajectory of that scene
ends correct.
- Normal: 100% for every method.
- Low light and occlusion: 70–94%.

## D. Interpretation and limitations

**What the results show**
- **No learned policy beats Fixed sequence on `dev_test`.**
  - On Normal, Fixed sequence has the highest accuracy (98.3%) and utility (0.965).
  - Under Low light and Occlusion, PPO-BC-NoSTOP and PPO-Scratch-NoSTOP are within about one
    point of Fixed. Their bootstrap intervals against Fixed include zero, except
    PPO-Scratch-NoSTOP on Normal utility, which is below Fixed.
- **Learned STOP is cheap on `policy_val` but fragile under shift.**
  - The two STOP variants have the highest `policy_val` utility (0.888 and 0.885), with about 1.85
    views.
  - On `dev_test` Low light and Occlusion they stop actively in 57–73% of episodes, and their
    accuracy falls to 88.6–92.8% with seed SD up to 3.8 points.
  - The NoSTOP variants hold 93.9–97.2% under both shifts, at higher cost.
  - Selection on Normal-only `policy_val` cannot see this, by design: the shifts are
    evaluation-only.
- **Selection and test rank the variants differently.**
  - The two STOP variants lead on `policy_val` utility; PPO-Scratch-NoSTOP is last there.
  - On `dev_test` utility, PPO-Scratch-NoSTOP is first in all three conditions, and the two
    NoSTOP variants are the top two in Normal and Occlusion.
  - On Normal these differences are within the seed SD and the bootstrap intervals.
- **Initialization effect not resolved.** BC versus random initialization made no difference that
  this design can resolve: every BC-minus-Scratch interval includes zero.
- **The Oracle is not an upper bound.** It is a privileged one-step greedy teacher.
  - On `policy_val` its utility (0.869) is below Fixed sequence and all four PPO variants.
  - On `dev_test` Normal it is below Fixed sequence.
- **The ceiling is not reachable by any deployable policy.** It shows that a single
  well-chosen view usually suffices (about 1.1 views). It also shows that most failures had a
  correct trajectory available.

**Limitations**
- **Sample size.** `dev_test` has 12 objects (2 per class). One mug object moves Normal accuracy
  by several points, and the bootstrap resamples only 12 objects.
- **Repeated benchmark.** These v2 test objects were evaluated in earlier experiments.
- **Validation reuse.** `policy_val` (18 objects, Normal only) is reused for BC selection and for
  the update selection of all twelve PPO trainings.
- **Statistics.** Seed dispersion is the sample SD of three seeds, not a confidence interval.
  Front only, Coverage, Fixed sequence and Oracle have one deterministic seed.
- **Multiple comparisons.** None of the 108 bootstrap intervals is corrected for multiplicity.
  Nothing here is claimed as statistically significant.
- **Recognizer.** Every recognizer selected a head-only epoch, so the features are frozen ImageNet
  embeddings with a trained head. This follows from the frozen selection rule and was not changed.
- **BC.** Every BC seed selected epoch 1.
- **Final test.** Section E is the final test's fourth use (after diversity v3, the v4 reference
  and methodology v2). It is a held-out evaluation for this protocol's models, not an untouched
  test set.
- **Development renders.** The renders are pixel-level re-renders of the first development
  collection: same scene parameters, different pixel hashes.

No setting was tuned after the benchmark. The four PPO variants are four experimental conditions,
not a model-selection search.

## E. Final-test evaluation (30 objects, evaluated once after the freeze)

`final_test`: 5 objects per class, 10 starts, 300 scenes per condition; 22 method/seed runs,
19,800 episodes. Tables: `final_test_*.csv`; ceiling: `ceiling_*` (now including the final test).

| Method | Normal acc (%) | Normal utility | Low light acc (%) | Low light utility | Occlusion acc (%) | Occlusion utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Front only | 86.33 | 0.8633 | 82.00 | 0.8200 | 57.67 | 0.5767 |
| Random | 90.89 ± 0.84 | 0.8572 ± 0.0085 | 89.56 ± 0.69 | 0.8321 ± 0.0067 | 83.67 ± 1.15 | 0.7659 ± 0.0116 |
| Coverage | 90.67 | 0.8386 | 85.67 | 0.7733 | 82.67 | 0.7366 |
| Fixed sequence | 90.33 | 0.8767 | 89.67 | 0.8596 | 83.33 | 0.7873 |
| Oracle (privileged) | 89.67 | 0.8792 | 88.00 | 0.8615 | 75.00 | 0.7184 |
| Full BC | 91.44 ± 0.69 | **0.8923 ± 0.0080** | 87.56 ± 0.84 | 0.8534 ± 0.0057 | 78.44 ± 3.02 | 0.7492 ± 0.0277 |
| PPO-BC | 88.56 ± 0.51 | 0.8731 ± 0.0047 | 85.33 ± 1.76 | 0.8387 ± 0.0126 | 72.44 ± 0.77 | 0.7024 ± 0.0083 |
| PPO-BC-NoSTOP | 90.44 ± 0.19 | 0.8759 ± 0.0026 | 88.67 ± 1.20 | 0.8468 ± 0.0120 | 83.89 ± 0.51 | 0.7895 ± 0.0050 |
| PPO-Scratch | 87.44 ± 0.19 | 0.8637 ± 0.0003 | 86.56 ± 2.14 | 0.8508 ± 0.0194 | 70.22 ± 0.69 | 0.6847 ± 0.0084 |
| PPO-Scratch-NoSTOP | 90.67 ± 0.33 | 0.8780 ± 0.0026 | 88.89 ± 1.35 | 0.8473 ± 0.0138 | 83.67 ± 1.53 | 0.7870 ± 0.0148 |

Mean views (Normal / Low light / Occlusion):
- Fixed sequence 2.66 / 3.07 / 3.43; Full BC 2.28 / 2.23 / 2.89.
- PPO-BC 1.95 / 1.93 / 2.40; PPO-Scratch 1.78 / 1.92 / 2.18.
- Both NoSTOP variants about 2.65 / 3.07 / 3.43.

The STOP variants end 47–71% of final-test episodes with a learned `STOP` (61–71% under
occlusion).

**Seed-paired PPO minus Full BC** (utility; seeds where PPO is better):

| Variant | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| PPO-BC | −0.019 ± 0.003 (0/3) | −0.015 ± 0.018 (1/3) | −0.047 ± 0.028 (0/3) |
| PPO-BC-NoSTOP | −0.016 ± 0.006 (0/3) | −0.007 ± 0.007 (0/3) | +0.040 ± 0.032 (3/3) |
| PPO-Scratch | −0.029 ± 0.008 (0/3) | −0.003 ± 0.021 (1/3) | −0.064 ± 0.028 (0/3) |
| PPO-Scratch-NoSTOP | −0.014 ± 0.006 (0/3) | −0.006 ± 0.010 (1/3) | +0.038 ± 0.036 (3/3) |

**Object-level bootstrap.** 36 of the 108 intervals exclude zero. With 30 objects the intervals
are narrower than on `dev_test`; there is still no multiplicity correction. The intervals that
bear on the questions of this study:

| A − B | Condition | Field | Difference | 95% interval | Objects A / B better |
| --- | --- | --- | ---: | --- | --- |
| Full BC − Fixed | Normal | utility | +0.016 | [+0.003, +0.032] | 21 / 7 |
| Full BC − Fixed | Occlusion | accuracy | −4.9 pt | [−9.6, −0.8] | 3 / 10 |
| PPO-BC-NoSTOP − Full BC | Normal | utility | −0.016 | [−0.032, −0.005] | 6 / 21 |
| PPO-Scratch − Full BC | Normal | utility | −0.029 | [−0.058, −0.002] | 17 / 13 |
| PPO-Scratch-NoSTOP − Full BC | Normal | utility | −0.014 | [−0.031, −0.002] | 7 / 19 |
| PPO-BC-NoSTOP − Full BC | Occlusion | utility | +0.040 | [+0.003, +0.081] | 13 / 16 |
| PPO-Scratch-NoSTOP − Full BC | Occlusion | utility | +0.038 | [+0.006, +0.076] | 12 / 17 |
| PPO-BC − PPO-BC-NoSTOP | Occlusion | utility | −0.087 | [−0.184, −0.006] | 17 / 12 |
| PPO-Scratch − PPO-Scratch-NoSTOP | Occlusion | utility | −0.102 | [−0.202, −0.021] | 18 / 12 |
| PPO-BC − Fixed | Occlusion | utility | −0.085 | [−0.182, −0.003] | 16 / 13 |
| PPO-Scratch − Fixed | Occlusion | utility | −0.103 | [−0.208, −0.015] | 16 / 14 |

- **BC vs random initialization:** every utility interval includes zero, with STOP and without.
- **NoSTOP PPO vs Fixed sequence:** every utility interval includes zero, in all conditions.

**Ceiling on the final test**
- Ceiling accuracy: 95.3% (Normal), 96.3% (Low light) and 94.3% (Occlusion), so some scenes have
  no correct legal trajectory.
- Ceiling utility: 0.951 / 0.961 / 0.933.
- Mean gaps, Normal / Low light / Occlusion:
  - Full BC 0.059 / 0.107 / 0.184;
  - Fixed sequence 0.075 / 0.101 / 0.146;
  - NoSTOP variants about 0.075 / 0.114 / 0.145;
  - STOP variants 0.078–0.088 / 0.110–0.122 / 0.231–0.248.

**Per class.** Occlusion of bottles separates the methods:

| Method | Bottle accuracy under occlusion |
| --- | ---: |
| Front only | 0.06 |
| PPO-BC | 0.31 |
| PPO-Scratch | 0.30 |
| Full BC | 0.61 |
| Fixed sequence and NoSTOP variants | 0.80 |

- Mug is the weakest class on Normal for every method (0.52–0.67).
- Can is the weakest under Low light (0.56–0.73).

**What the final test adds**
- **Full BC is the strongest method on Normal here.** Its utility is highest (0.892), above Fixed
  sequence; the interval excludes zero, 21 vs 7 objects. On `dev_test` Fixed sequence led on
  Normal. The two test sets disagree on Normal, which is consistent with how few objects
  `dev_test` has.
- **On Normal, every PPO variant is below Full BC**, in all three seeds.
- **The STOP-variant finding replicates and is larger.** Under occlusion PPO-BC and PPO-Scratch
  fall to 72.4% and 70.2% accuracy. Their utility is below their NoSTOP counterparts and below
  Fixed sequence, and those intervals exclude zero.
- **NoSTOP is the PPO variant that helps under occlusion.**
  - Both NoSTOP variants beat Full BC under occlusion in all three seeds (about +0.04 utility).
  - Their utility equals Fixed sequence within the interval in every condition.
- **The Oracle is not an upper bound.** Under occlusion its utility (0.718) is below Fixed
  sequence, Full BC and both NoSTOP variants.
- **No selection or setting was changed after this evaluation.**
