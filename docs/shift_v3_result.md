# Shift-robust v3 — results (2026-10-13)

Plan: [shift_v3_plan.md](shift_v3_plan.md). Output tree:
`D:\robot_rl\YCB_Camera_Demo\outputs\shift_v3_20261013` (stages `recognizer`,
`bank`, `protocol`, `bc`, `ppo`, `benchmark`, each with a recipe and receipt).
Compact evidence: [docs/results/shift_v3/](results/shift_v3/README.md). The
real test renders were replayed once, after `benchmark/selection_frozen.json`
was written; they remain a repeated benchmark.

## What was selected on validation (real normal light + synthetic shifts)

| Decision | Result | Note |
| --- | --- | --- |
| Recognizer | best epoch 6, the first fine-tuning epoch; 91.25% validation accuracy, NLL 0.269, ECE 0.019, T = 0.897 | v2 recognizer: head-only epoch 5, 83.33%, NLL 0.437 |
| Stop threshold | 0.6 nats (1,611 of 2,160 validation views accepted at 95.9% accuracy) | v2: 0.7 nats selected on normal light only |
| Fusion / minimum views | mean fusion, **two views before the confidence stop** (mean baseline utility 0.842 vs 0.822 for one view; geometric mean 0.841 / 0.824) | chosen by the three non-learned baselines, before any policy was trained |
| BC demonstrations | 23,390 training decision states (v2: 6,668), all six classes; every variant selects epoch 1 again | validation expert agreement 40% to 43% |
| PPO | 200 updates per seed, selected at updates 30, 20 and 90 by validation utility | validation accuracy 95% to 98% |

The synthetic low-light factor is 0.35 by the registered physics argument; the
paired real test renders measure a constant 0.399, so the synthetic condition
is slightly darker than the real one.

## Unseen test instances, v3 against the previous benchmark

Accuracy % / views / normalized cost. "v2" is the 2026-10-13 benchmark with the
frozen recognizer, 0.7 nat threshold and one-view stop
([bc_ppo_investigation.md](bc_ppo_investigation.md)).

| Method | Normal v2 → v3 | Low light v2 → v3 | Occlusion v2 → v3 |
| --- | --- | --- | --- |
| FRONT only | 91.67 → 87.50 | 73.33 → **82.50** | 58.33 → **78.33** |
| Coverage | 90.83 → 89.17 | 77.50 → 84.17 | 81.67 → 84.17 |
| **Fixed CLOSER, TOP, BACK** | 91.67 → 90.83 / 2.28 / 0.86 | 76.67 → **90.00** / 2.42 / 1.04 | 86.67 → **89.17** / 2.69 / 1.37 |
| Random (3) | 91.11 → 89.44 ± 0.5 | 77.22 → 88.06 ± 1.3 | 81.67 → 85.56 ± 1.3 |
| Oracle (privileged) | 91.67 → 87.50 | 77.50 → 83.33 | 70.00 → 80.83 |
| Full BC (3) | 91.39 → 90.83 ± 0.0 / 2.09 / 1.32 | 77.50 → **87.50** ± 0.8 / 2.13 / 1.25 | 76.67 → **85.00** ± 0.0 / 2.46 / 2.02 |
| PPO (3) | 91.67 → 86.94 ± 1.3 / 1.70 / 0.65 | 80.00 → 84.72 ± 1.0 / 1.79 / 0.71 | 77.78 → 81.39 ± 2.5 / 1.98 / 0.91 |

Utility (accuracy − 0.02 × cost) on test, v3: fixed sequence 0.891 / 0.879 /
0.864, Full BC 0.882 / 0.850 / 0.810, random 0.855 / 0.841 / 0.810,
PPO 0.856 / 0.833 / 0.796. The fixed sequence is now best in every condition.

Per-class on test, v3 Full BC: low-light `can` 50% (was 0% for every v2
method), `camera` 85% (was 70%); occluded `can` 58% (was 23%), `bowl` 100%
(was 100%). The one test mug instance that no view recognizes is still wrong
in every method and condition (mug 50%), and it alone caps normal-light
accuracy near 91%.

## What the three changes did, separately

- **Recognizer (augmentation + fine-tuning).** Single FRONT-view accuracy on
  the real shifts rose from 73.3% to 82.5% (low light) and 58.3% to 78.3%
  (occlusion), and the six-view ceiling under low light from 80.8% to 90.0%.
  Clean test FRONT accuracy fell from 91.7% to 87.5%: fine-tuning on 36
  instances trades a little in-distribution accuracy for robustness, and the
  TOP view got worse (72.5% → 65.0%). Validation ECE fell from 0.027 to 0.019
  and test ECE under shift from about 0.15 to 0.06 to 0.10.
- **Two views before the confidence stop.** The wrong-initial-stop floor that
  every v2 method shared (3.3 / 14.2 / 9.2% of scenes) is zero by
  construction; the unresolved share and movement cost rose for everyone
  (BC: 1.25 → 2.09 views under normal light). On validation this bought +4.8
  points of accuracy for the fixed sequence and +5.1 for random.
- **Synthetic shifts in training and validation.** They made the threshold
  and rule selection possible without the test set and tripled the BC
  decision states. The synthetic-to-real gap is visible: synthetic low light
  on validation is easier than real low light on test (fixed sequence 96.7%
  vs 90.0%), and synthetic occlusion is harder than the real one (88.3% vs
  89.2%). Both are reported as proxies, not as the real conditions.

## What did not work

- **PPO regressed.** It is now below BC and random in every test condition and
  its wrong active STOP rate is 9% to 13%. Its validation accuracy (95% to
  98% on 12 instances plus their synthetic copies) against 87% on test is a
  selection-overfitting gap: the checkpoints were chosen at updates 20 to 30
  on a curve that fluctuates by several points, and the policy learned to stop
  early on validation scenes that look resolved. More PPO training on this
  data will not fix that; a held-out selection set of new instances would.
- **No learned policy beats the fixed sequence.** BC matches it under normal
  light and trails it by 2.5 and 4.2 points under the shifts at higher cost.
  The teacher is still the entropy oracle, which under occlusion reaches only
  80.8%; BC inherits its early stops (28.9% unresolved under occlusion).
- **The BC input ablation is still flat**: all four variants are within seed
  SD of each other in every condition.

## Limitations

- Repeated test benchmark; validation reused for every selection; three
  seeds give sample SD, not confidence intervals; two test instances per class.
- Synthetic shifts are image-space approximations derived from normal-light
  renders; they are not the real low-light or occlusion renders.
- The fine-tuned backbone has seen all 36 training instances, so the
  out-of-fold training probabilities are instance-disjoint at the head only.

## Reproduce

From `D:\robot_rl\YCB_Camera_Demo`:

```powershell
.\run_shift_v3.ps1                 # all stages; completed stages are verified and reused
.\run_shift_v3.ps1 -Status
```

Or stage by stage with `scripts/run_shift_pipeline.py --stage <name>` from the
source worktree. Configuration: `configs/shift_v3.yaml`.
