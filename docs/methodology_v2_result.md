# Methodology v2 — results (2026-10-19)

- **Design:** [methodology_v2.md](methodology_v2.md).
- **Config:** `configs/methodology_v2.yaml`.
- **Output tree:** `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v2_20261019`.
- **Compact evidence:** [docs/results/methodology_v2/](results/methodology_v2/README.md).

## What was run

- **Pipeline:** one launch of `run_methodology_v2.ps1` (`--stage all`): prepare, recognizer,
  bank, three fold recognizers, strict bank, rule, Full BC, the four PPO variants, and the
  validation plus development benchmark.
- **Episodes:** 19,800 in total: 11,880 on validation and 7,920 on the 12-object development
  benchmark.
- **Final test:** evaluated afterwards, once, on the frozen models through the guarded
  `--stage final --allow-final-test` (section 7). This was its third use, after the diversity-v3
  run and the v4 reference.
- **BC ablation:** a separate diagnostic trained Full BC on {shared, strict} features ×
  {cost-free, cost-aware} teacher (section 6). It was run on validation and the development
  benchmark only, and nothing was selected from it.

**Bottom line.** On validation and the repeated development benchmark, masking learned STOP made
PPO nearly match the fixed sequence. On the 30 untouched final-test objects that advantage did
not hold:
- no PPO variant beats the fixed sequence;
- the STOP vs no-STOP differences are within noise;
- no methodology-v2 policy is better than the diversity-v3 Full BC.

The rest of the pipeline is the diversity-v3 one:

| Kept | |
| --- | --- |
| Data | Diversity-v3 data |
| Rule | Frozen rule: mean fusion, 0.7 nats, two views before the confidence stop, budget 4 |
| Seeds | 11, 23, 37 |
| PPO hyperparameters | 200 updates, identical for all four variants |

**Sanity check.** The production recognizer retrained to the same weights and temperature as in
diversity v3 (90.19% validation accuracy, T = 2.202). Every non-learned method therefore
reproduces its diversity-v3 numbers exactly: FRONT only, random, coverage, the fixed sequence
and the oracle.

## 1. Strict out-of-fold features

Each fold recognizer trained on 48 objects (17,280 images), held out 24, and was calibrated on
the 18 validation objects. All recomputed disjointness checks passed: held-out not in training,
held-out not in calibration, training equals the fold complement, and training and calibration
disjoint.

The table measures the held-out training scenes (1,440 per fold) with the strict fold
recognizer and with the old shared-embedding heads. It is computed after everything was fixed
and is not used for any selection.

| Fold | Fold recognizer validation accuracy | Single-view accuracy, strict / shared | FRONT entropy < 0.7, strict / shared | Mean entropy, strict / shared | NLL, strict / shared |
| --- | ---: | --- | --- | --- | --- |
| 0 | 82.6% | 87.9 / 97.5% | 69.1 / 97.3% | 0.47 / 0.09 | 0.36 / 0.07 |
| 1 | 88.2% | 79.4 / 96.3% | 66.2 / 96.9% | 0.45 / 0.09 | 0.53 / 0.10 |
| 2 | 87.2% | 86.3 / 98.3% | 86.1 / 98.7% | 0.29 / 0.05 | 0.40 / 0.05 |
| Validation (production recognizer) | — | 90.2% | 74.4% | 0.37 (FRONT) | 0.33 |

**Strict training features now look like unseen objects.** The shared heads made training views
almost always confident and correct. That is the condition under which the diversity-v3 PPO
learned that one view suffices.

## 2. The unified cost-aware teacher

| | Diversity v3 | Methodology v2 |
| --- | --- | --- |
| Teacher cost weight | 0 | 0.05 (= benchmark oracle) |
| Features | shared OOF | strict OOF |
| Training decision states | 7,213 | 34,988 |
| Share of STOP labels | 9% | 44% |
| BC validation agreement with the teacher | 0.27–0.33 | 0.34–0.36 |

Strict features leave many more states uncertain, so there are more decisions. The cost-aware
one-step teacher stops whenever no single next view lowers entropy by more than its movement
cost. Full BC learned to stop: it uses 1.1–1.3 views on validation and the development
benchmark.

## 3. PPO selection (validation only)

| Variant | Selected updates (seeds 11/23/37) | Validation utility at update 0 → best → update 200 | Views / wrong policy stops at update 200 |
| --- | --- | --- | --- |
| `ppo_bc` | 30, 10, 50 | .919–.930 → .934–.946 → .906–.913 | 1.1–1.3 / 38–51 |
| `ppo_bc_nostop` | 170, 130, 170 | .937–.948 → .956–.964 → .934–.952 | 2.3–2.4 / 0 |
| `ppo_scratch` | 10, 20, 10 | .891–.922 → .917–.929 → .895–.917 | 1.3–1.4 / 39–48 |
| `ppo_scratch_nostop` | 50, 170, 180 | .889–.930 → .941–.956 → .913–.936 | 2.3–2.4 / 0 |

- **With learned STOP,** both initializations improve briefly, then drift toward early, often
  wrong, stops. Selection keeps an early update.
- **Without STOP,** PPO keeps improving for 130–180 updates.

## 4. Validation (used for every selection; optimistic for learned methods)

| Method | Accuracy (N / L / O) | Views (N / L / O) | Utility (N / L / O) |
| --- | --- | --- | --- |
| Fixed CLOSER→TOP→BACK | 96.11 / 96.11 / 96.11 | 2.32 / 2.32 / 2.69 | .943 / .943 / .934 |
| Full BC | 92.96 / 91.85 / 88.89 | 1.22 / 1.25 / 1.33 | .926 / .915 / .882 |
| `ppo_bc` | 95.00 / 93.89 / 91.30 | 1.61 / 1.73 / 1.73 | .938 / .926 / .897 |
| `ppo_bc_nostop` | **98.15 / 97.04 / 98.15** | 2.35 / 2.35 / 2.70 | **.959 / .948 / .949** |
| `ppo_scratch` | 93.70 / 92.59 / 93.33 | 1.69 / 1.64 / 1.84 | .922 / .912 / .915 |
| `ppo_scratch_nostop` | 96.67 / 96.48 / 97.22 | 2.33 / 2.33 / 2.71 | .947 / .945 / .942 |

The no-STOP variants exceed the fixed sequence on validation. Their checkpoints were selected
on this validation set and the fixed sequence's was not, so this comparison is not a fair test.

## 5. Development benchmark (12 v2 test objects, repeated), accuracy %

Three-seed methods show mean ± sample SD. The same 120 paired scenes per condition, the same
recognizer and the same rule as diversity v3.

| Method | Normal | Low light | Occlusion | Views (N/L/O) | Utility (N/L/O) |
| --- | --- | --- | --- | --- | --- |
| FRONT only | 95.83 | 95.83 | 95.83 | 1.00 | .958 / .958 / .958 |
| Random | 98.61 ± 0.96 | 99.17 ± 0.00 | 98.33 ± 0.83 | 2.14 / 2.14 / 2.19 | .955 / .960 / .951 |
| **Fixed CLOSER→TOP→BACK** | 99.17 | **100.00** | **100.00** | 2.09 / 2.07 / 2.11 | .979 / **.988** / **.987** |
| One-step oracle | 96.67 | 97.50 | 95.83 | 1.19 | .963 / .973 / .954 |
| Full BC (v3, for reference) | 96.67 ± 0.83 | 99.44 ± 0.96 | 98.61 ± 0.48 | 2.23 / 2.21 / 2.26 | .935 / .967 / .947 |
| Full BC (v2) | 95.83 ± 0.00 | 95.83 ± 0.00 | 95.83 ± 0.00 | 1.12 / 1.13 / 1.10 | .956 / .956 / .956 |
| `ppo_bc` | 96.11 ± 0.48 | 97.50 ± 0.83 | 96.67 ± 0.83 | 1.35 / 1.51 / 1.47 | .954 / .966 / .955 |
| `ppo_bc_nostop` | 98.89 ± 0.48 | 99.72 ± 0.48 | 97.78 ± 0.48 | 2.12 / 2.07 / 2.12 | .972 / .983 / .960 |
| `ppo_scratch` | 96.39 ± 0.48 | 98.06 ± 0.48 | 97.22 ± 0.48 | 1.67 / 1.63 / 1.67 | .947 / .965 / .955 |
| **`ppo_scratch_nostop`** | **99.72 ± 0.48** | 99.72 ± 0.48 | 99.44 ± 0.96 | 2.13 / 2.08 / 2.17 | **.982** / .983 / .978 |

In diversity v3, PPO was identical to Full BC.

### The 2×2 and the reference methods, object-level paired bootstrap

The tables give utility × 100 differences with 95% intervals over the 12 objects; * marks an
interval that excludes zero. Accuracy differences of 1–3 points rest on one or two objects
here, and their intervals all touch zero.

**PPO comparisons:**

| A − B | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| `ppo_bc` − `ppo_scratch` (BC init, STOP on) | +0.71 [+0.03, +1.26] * | +0.09 [−0.96, +0.83] | −0.04 [−0.87, +0.71] |
| `ppo_bc_nostop` − `ppo_scratch_nostop` (BC init, STOP off) | −0.97 [−3.16, +0.31] | −0.00 [−0.18, +0.16] | −1.73 [−5.36, +0.33] |
| `ppo_bc` − `ppo_bc_nostop` (learned STOP, BC init) | −1.82 [−7.03, +1.06] | −1.66 [−4.60, +0.53] | −0.52 [−2.06, +0.55] |
| `ppo_scratch` − `ppo_scratch_nostop` (learned STOP, random init) | −3.50 [−10.33, +0.10] | −1.75 [−4.72, +0.10] | −2.22 [−5.71, +0.05] |
| `ppo_bc_nostop` − Fixed | −0.74 [−1.80, −0.09] * | −0.58 [−1.38, −0.03] * | −2.72 [−7.47, −0.21] * |
| `ppo_scratch_nostop` − Fixed | +0.24 [−0.55, +1.42] | −0.58 [−1.36, −0.08] * | −0.98 [−2.29, −0.16] * |
| `ppo_scratch_nostop` − Full BC | +2.53 [−1.45, +10.01] | +2.61 [−1.11, +7.89] | +2.17 [−1.34, +7.07] |

**BC comparisons:**

| A − B | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| Full BC − FRONT only | −0.19 [−0.36, −0.04] * | −0.19 [−0.34, −0.06] * | −0.25 [−0.50, −0.05] * |

**Seed-paired PPO − BC utility, development benchmark** (all three seeds better in each listed
case):

| Variant | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| `ppo_bc_nostop` | +1.6 | +2.6 | +0.4 |
| `ppo_scratch_nostop` | +2.5 | +2.6 | +2.2 |

The STOP-enabled variants are within ±1 point of BC, with 0–3 of 3 seeds better.

## 6. BC ablation: features × teacher (validation and development benchmark only)

Full BC with the run's BC config and seeds, replayed under the frozen rule. Two cells reproduce
earlier runs exactly, which checks the setup:
- shared features with the cost-free teacher matches diversity v3;
- strict features with the cost-aware teacher matches this run.

| Features | Teacher cost | Training states | STOP labels | Validation accuracy (N / L / O) | Development accuracy (N / L / O) | Development views (N / L / O) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| shared (diversity v3) | 0 | 7,213 | 9.3% | 98.52 / 96.48 / 98.52 | 96.67 / 99.44 / 98.61 | 2.23 / 2.21 / 2.26 |
| shared | 0.05 | 7,213 | 64.5% | 91.11 / 90.00 / 88.15 | 95.83 / 96.39 / 95.83 | 1.06 / 1.07 / 1.04 |
| strict | 0 | 34,988 | 14.7% | 96.11 / 93.89 / 95.74 | 95.28 / 96.67 / 96.11 | 1.83 / 1.84 / 1.92 |
| strict (this run) | 0.05 | 34,988 | 43.7% | 92.96 / 91.85 / 88.89 | 95.83 / 95.83 / 95.83 | 1.12 / 1.13 / 1.10 |

- **The cost-aware teacher causes BC's collapse to FRONT only,** with either feature set. With
  shared features it labels STOP in 64.5% of decisions.
- **Strict features alone also cost BC accuracy:** 1.4–2.8 points on the development benchmark
  and 2.4–2.8 on validation, with fewer views.

## 7. Final test (30 untouched objects, run once after the freeze)

The frozen recognizer, rule and every policy checkpoint were re-hashed against
`benchmark/selection_frozen.json`: 22 method-seed combinations × 900 scenes = 19,800 episodes.
The non-learned methods are identical to the diversity-v3 final test, as expected with the same
recognizer and rule.

| Method | Accuracy % (N / L / O) | Views (N / L / O) | Utility (N / L / O) |
| --- | --- | --- | --- |
| FRONT only | 90.67 / 91.67 / 86.67 | 1.00 | .907 / .917 / .867 |
| **Random** | **95.33 / 95.22 / 95.56** | 2.34 / 2.29 / 2.45 | .917 / .917 / .916 |
| Fixed CLOSER→TOP→BACK | 92.67 / 94.67 / 93.00 | 2.24 / 2.20 / 2.45 | .911 / **.932** / .909 |
| One-step oracle | 91.67 / 93.33 / 90.00 | 1.42 / 1.36 / 1.60 | .909 / .926 / .886 |
| Full BC (diversity v3, for reference) | 94.22 / 94.44 / 94.33 | 2.20 / 2.18 / 2.35 | .913 / .920 / .903 |
| Full BC (v2) | 92.44 / 91.56 / 88.56 | 1.33 / 1.33 / 1.39 | .918 / .909 / .876 |
| `ppo_bc` | 93.33 / 94.00 / 91.11 | 1.63 / 1.76 / 1.76 | **.921** / .928 / .894 |
| `ppo_bc_nostop` | 92.11 / 93.44 / 92.00 | 2.25 / 2.22 / 2.43 | .901 / .916 / .894 |
| `ppo_scratch` | 93.56 / 94.67 / 92.00 | 1.79 / 1.72 / 1.94 | .918 / .931 / .899 |
| `ppo_scratch_nostop` | 93.44 / 94.22 / 92.44 | 2.24 / 2.21 / 2.42 | .916 / .925 / .901 |

Seed SDs are 0.2–2.1 points (`final_test_conditions.csv`).

**Object-level paired bootstrap on the final test** (utility × 100, 95% intervals over the 30
objects; * excludes zero):

| A − B | Normal | Low light | Occlusion |
| --- | --- | --- | --- |
| `ppo_scratch_nostop` − Fixed | +0.57 [−0.25, +1.77] | −0.69 [−1.82, +0.23] | −0.82 [−2.12, +0.37] |
| `ppo_bc_nostop` − Fixed | −0.98 [−2.55, +0.27] | −1.58 [−4.31, +0.07] | −1.48 [−2.87, −0.45] * |
| `ppo_bc` − `ppo_bc_nostop` (learned STOP) | +2.01 [−0.43, +5.05] | +1.17 [−0.63, +4.04] | −0.05 [−2.23, +2.71] |
| `ppo_scratch` − `ppo_scratch_nostop` (learned STOP) | +0.13 [−2.37, +3.20] | +0.62 [−1.96, +4.18] | −0.19 [−2.53, +2.83] |
| `ppo_bc_nostop` − `ppo_scratch_nostop` (BC init) | −1.56 [−3.51, −0.19] * | −0.89 [−2.62, +0.11] | −0.66 [−2.65, +0.89] |
| `ppo_scratch` − Full BC (v2) | −0.00 [−1.32, +1.63] | +2.17 [−0.05, +4.87] | +2.25 [+0.23, +4.78] * |
| v2 `ppo_scratch_nostop` − v3 Full BC | +0.33 [−2.81, +2.56] | +0.49 [−3.06, +3.32] | −0.25 [−4.49, +2.96] |
| v2 `ppo_bc` − v3 Full BC | +0.79 [−0.46, +1.91] | +0.76 [+0.04, +1.54] * | −0.96 [−3.39, +1.42] |

The accuracy comparison with v3 Full BC on the same objects goes the other way:
- the v2 PPO variants are up to 3.2 points less accurate in all but one cell (`ppo_scratch` under
  low light, +0.2), significantly under occlusion for `ppo_bc` (−3.2) and `ppo_scratch` (−2.3),
  and for `ppo_bc_nostop` under normal light (−2.1);
- v2 Full BC is 1.8–5.8 points less accurate in every condition.
`final_test_v2_minus_diversity_v3.csv` holds the full set.

## Findings

These findings are ordered from best to least supported. Items 2–4 rest on validation and the
development benchmark and are overturned by the final test (item 6).

1. **Strict OOF did what it was meant to do.** Training features are now as uncertain and as
   often wrong as features of unseen objects (79–88% single-view accuracy on held-out training
   objects, against 96–98% before). No held-out object entered any fold's training or
   calibration.
2. **Learned STOP is the main reason PPO and BC fall behind.** Masking STOP and leaving
   termination to the shared confidence and budget rules helped every way it was measured:
   - PPO trained longer and selected late updates;
   - every seed beat BC on both benchmarks;
   - accuracy rose by 1–3 points over the STOP-enabled variant.

   With STOP, both initializations drift to early, wrong stops.
3. **BC initialization does not matter consistently.**
   - With STOP, BC initialization is slightly better under normal light only.
   - Without STOP, random initialization is as good or better on the development benchmark,
     while BC initialization is better on validation.
   - No interaction effect is distinguishable from noise.
4. **The fixed sequence is still the best method on the development benchmark, but barely.**
   - `ppo_scratch_nostop` ties it under normal light (+0.24, n.s.).
   - It is lower by 0.6–1.0 utility points under low light and occlusion, which is significant
     but small.
   - Its accuracy is within 0.6 points: 99.4–99.7% against 99.2–100%.

   In diversity v3 the best learned policy trailed the fixed sequence by 2.2–4.5 utility points
   on the same objects.
5. **Negative result: Full BC got worse.** The unified cost-aware teacher labels STOP whenever
   no one-step move pays for its cost, and that happens in 44% of training decisions. BC now
   behaves like FRONT only and has slightly lower utility. The ablation (section 6) attributes
   this mainly to the teacher. Strict features alone cost BC a further 1.4–2.8 points. A one-step
   uncertainty-minus-cost oracle is a poor teacher for the STOP decision.
6. **The final test does not confirm the development-benchmark gains.**
   - No PPO variant beats the fixed sequence on the 30 untouched objects. `ppo_scratch_nostop`
     is within 1 utility point of it in every condition, and `ppo_bc_nostop` is significantly
     lower under occlusion.
   - Learned STOP vs no STOP makes no significant difference there.
   - No methodology-v2 policy improves on the diversity-v3 Full BC: utility is within ±1 point,
     and the PPO variants are up to 3.2 points less accurate.
   - Random view selection remains the most accurate method (95.2–95.6%).

   The gains seen on validation (used for selection) and on the repeated, near-ceiling
   12-object benchmark did not generalize to new objects.

## Limitations

- **Three changes at once.** Strict OOF, the unified teacher and the PPO variants changed
  together.
  - The 2×2 isolates initialization and learned STOP within methodology v2 only.
  - The BC regression cannot be split between strict features and the cost-aware teacher.
  - The PPO gains against diversity v3 cannot be split between strict features and masked STOP.
- **The development benchmark is repeated and near its ceiling.** The fixed sequence scores
  99–100%. Differences of 0.5–1 utility point rest on one or two objects out of 12.
- **Validation is optimistic.** It selected every BC and PPO checkpoint, so it favors the learned
  methods.
- **The final test is no longer untouched.** It has now been used three times: diversity v3,
  the v4 reference, and this run. Any model chosen after reading these results would treat it as
  a repeated benchmark.
- **One recognizer seed.** Seed spread is sample SD over three policy seeds. The bootstrap covers
  object sampling only and is not corrected for multiple comparisons.
