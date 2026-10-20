# Shift-robust v4 — results (2026-10-13)

Plan: [shift_v4_plan.md](shift_v4_plan.md). Output tree:
`D:\robot_rl\YCB_Camera_Demo\outputs\shift_v4_real_20261013`; the new real
renders are in `outputs\shifted_trainval_20261013`. Compact evidence:
[docs/results/shift_v4/](results/shift_v4/README.md). The real test renders were
replayed once, after `benchmark/selection_frozen.json` was written; they remain
a repeated benchmark.

## New data (Isaac Sim 6.1.0)

Real low-light and partial-occlusion groups for the 36 training and 12
validation models, at the same starts as their normal-light groups:
1,680 groups, 10,080 images (8,640 train, 1,440 validation), rendered in about
11 minutes. All 1,680 groups passed the pairing check against the v2 index
(camera poses, orientations, intrinsics, object matrices and radius identical;
low light only dims the lights, occlusion only adds the blocker). Measured low
light ratio 0.398 against 0.399 on the real test renders.

## What was selected on validation (real normal, low light, occlusion)

| Decision | v3 (synthetic shifts) | v4 (real shifts) |
| --- | --- | --- |
| Recognizer training images | 4,320 normal | 12,960 normal + real shifted |
| Recognizer validation | 91.25% on 720 normal | 87.18% on 2,160 mixed (harder set), NLL 0.350, ECE 0.013 |
| Stop threshold | 0.6 nats | 0.7 nats |
| Fusion / minimum views | mean, two views | mean, two views |
| BC decision states (train) | 23,390 | 14,381 |
| PPO selected updates | 30, 20, 90 | 0, 10, 20 |

The protocol choice is stable: validation selects two views before the
confidence stop again, now on real shifts. The two validation accuracies are on
different validation sets and are not comparable.

## Unseen test instances, v3 against v4

Accuracy % (three-seed methods ± sample SD) / views / normalized cost. Same 12
test instances, same 120 paired scenes per condition.

| Method | Normal v3 → v4 | Low light v3 → v4 | Occlusion v3 → v4 |
| --- | --- | --- | --- |
| FRONT only | 87.50 → 91.67 | 82.50 → 88.33 | 78.33 → 86.67 |
| Coverage | 89.17 → 91.67 | 84.17 → 90.00 | 84.17 → 91.67 |
| **Fixed CLOSER, TOP, BACK** | 90.83 → **92.50** / 2.17 / 0.71 | 90.00 → **95.83** / 2.23 / 0.79 | 89.17 → **93.33** / 2.25 / 0.81 |
| Random (3) | 89.44 → 91.94 ± 0.5 | 88.06 → 94.72 ± 2.1 | 85.56 → 91.94 ± 0.5 |
| Oracle (privileged) | 87.50 → 91.67 | 83.33 → 90.00 | 80.83 → 90.00 |
| Full BC (3) | 90.83 → 91.67 ± 0.0 / 1.90 / 1.23 | 87.50 → 93.33 ± 0.8 / 2.12 / 1.21 | 85.00 → 90.28 ± 0.5 / 2.02 / 1.66 |
| **PPO (3)** | 86.94 → 91.67 ± 0.0 / 1.92 / 1.04 | 84.72 → **94.17** ± 0.8 / 2.14 / 1.02 | 81.39 → 91.11 ± 1.0 / 2.10 / 1.41 |

Utility (accuracy − 0.02 × cost), v4: fixed sequence 0.911 / 0.943 / 0.917,
PPO 0.896 / 0.921 / 0.883, Full BC 0.892 / 0.909 / 0.870, random 0.888 / 0.910 /
0.884. Full BC compared with the very first benchmark (2026-10-12): low light
77.5 → 93.3 and occlusion 76.7 → 90.3 percent.

Success@4 (correct and confident within four views) under occlusion: PPO 90.0,
Full BC 89.4, fixed sequence 86.7; unresolved share 4.4%, 4.7% and 10.0%. The
learned policies end more scenes confident, while the fixed sequence is still
more often correct.

## Why it improved

- **Real shifted training data raises every method, including those that never
  learn.** FRONT only gains 4 to 8 points and the fixed sequence 2 to 6, so most
  of the gain is the recognizer. Single-view accuracy under real low light went
  from 82.5% to 88.3% on FRONT and from 86.7% to 96.7% on CLOSER; under
  occlusion LEFT and BACK reach 91%, and the six-view ceilings are 95.8% (low
  light) and 91.7% (occlusion).
- **The failure classes are gone except one object.** Low-light `can` is 95% to
  100% for BC, PPO and the fixed sequence (was 45% to 50% in v3 and 0% to 17%
  in the earlier benchmarks); occluded `can` 92% to 100% (was 48% to 75% in v3).
  The remaining error is the one test mug instance: `mug` stays between 50%
  and 75% in every method and condition, which alone caps normal-light accuracy
  near 92%.
- **Validation now predicts test.** The gap between validation and test
  accuracy under normal light fell from 8.3 to 4.2 points for the fixed
  sequence and from 10.0 to 4.4 for PPO, and PPO no longer regresses below BC.
  PPO's wrong active STOP rate is 0% to 0.6% (was 9% to 13%).

## What did not change

- **The fixed sequence is still the best method in accuracy and utility** in all
  three conditions, though by smaller margins: 0.8, 1.7 and 2.2 accuracy points
  over PPO under normal light, low light and occlusion.
- **PPO adds little over its BC initialization.** Validation selected updates 0,
  10 and 20; PPO beats BC by 0.8 points under both shifts and 0.0 under normal
  light, inside the seed spread. The teacher is still the entropy oracle, and
  Full BC's expert agreement on validation is 29% to 32%.
- **The BC ablation is flat again**: all four variants are within seed SD of each
  other in every condition.
- **Object diversity is unchanged**: 36 training, 12 validation and 12 test
  instances. The gains here are bounded by those instances; two test instances
  per class still means one object moves a condition by 8 points.

## Limitations

Repeated test benchmark; validation reused for every selection; three seeds give
sample SD, not confidence intervals; v3 and v4 differ in the recognizer data
and in the selected threshold (0.6 against 0.7), so the improvement is the
combined effect of real shifted data and the protocol it selected, not data alone.
Real shifted renders for validation instances do not add new objects.

## Reproduce

```powershell
D:\robot_rl\YCB_Camera_Demo\run_shifted_trainval.ps1                 # Isaac Sim renders (about 11 min)
D:\robot_rl\ycb-camera-pilot\.venv\Scripts\python.exe D:\robot_rl\ycb-camera-pilot\scripts\run_shift_pipeline.py --config configs\shift_v4.yaml --output-root D:\robot_rl\YCB_Camera_Demo\outputs\shift_v4_real_20261013
```

Completed stages are verified against their recipes and reused.
