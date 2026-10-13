# Why BC and PPO underperform, and what moves the result — 2026-10-13

This note records a read-only investigation of the BC and PPO training pipelines
and the frozen 2026-10-12 benchmark, followed by two cheap, protocol-safe
experiments. All diagnostics below that use labels or unobserved views are
privileged: they bound what a policy could do, they are not policies. Nothing in
the frozen 2026-10-12 directories was modified. Reproduce the ceilings with
`scripts/diagnose_view_ceilings.py`.

## 1. The recognizer, not the policy, sets the ceiling under shift

Per-view accuracy of the frozen recognizer on the 120 unseen test scenes of each
condition (same scenes, same object poses):

| Condition | FRONT | LEFT | RIGHT | TOP | BACK | CLOSER | All six, mean fusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Normal light | 91.67 | 89.17 | 89.17 | 72.50 | 90.83 | 91.67 | 91.67 |
| Low light | 73.33 | 71.67 | 69.17 | 80.83 | 71.67 | 92.50 | 80.83 |
| Partial occlusion | 58.33 | 81.67 | 77.50 | 71.67 | 90.00 | 83.33 | 86.67 |

Three facts follow.

- **Under low light the `can` class is 0% for every method in the benchmark,
  including the oracle, and `camera` is 70%.** Two test instances are wrong in
  every fused combination. Even the privileged best subset of at most four
  views, with FRONT forced first, reaches only 88.33% under low light. Yet
  CLOSER alone reaches 92.50%: the close view does see the cans, but averaging
  it with a confidently wrong FRONT view drowns it. The recognizer is a linear
  head on frozen ImageNet features (the selected checkpoint is the head-only
  epoch; fine-tuning overfit 36 training instances within two epochs), trained
  with no photometric or occlusion augmentation. It has never seen a dark or
  occluded image.
- **FRONT is the worst view under occlusion** (58.33%; the occluder sits in front
  of the object), and BACK the best (90.00%). The protocol forces FRONT first and
  fuses it into everything that follows.
- **One test mug instance is wrong from every view in every condition**; it alone
  caps normal-light accuracy at 91.67% to 92.50% for every method.

## 2. The shared confidence stop forecloses most scenes before any policy acts

The 0.7 nat threshold was selected on normal-light validation views. Applied to
the FRONT view it stops 70% of validation, 79% of normal test, 82% of low-light
test, and 51% of occluded test scenes before any policy is consulted. The
wrongly stopped share is identical for every method because no policy has acted
yet: 3.33% normal, 14.17% low light, 9.17% occlusion. Those scenes are
unrecoverable by any view-selection policy under the current rules. Among the
scenes that are not stopped, FRONT accuracy is 42% (validation), 76%, 32%, and
34%, so the policies only ever operate on the hard tail.

The earlier bounded improvement loop tested "at least two views before BC's own
STOP" and found no effect; that was expected, because the automatic stop, not
BC's STOP, is what ends those episodes.

## 3. A trivial fixed sequence beats both learned policies

Replaying full episodes under the frozen rules (mean fusion, threshold 0.7,
budget 4) with a scene-independent order CLOSER, TOP, BACK:

| Policy | Val normal | Test normal | Test low light | Test occlusion |
| --- | --- | --- | --- | --- |
| Full BC (3 seeds) | 89.72 / 1.650 views | 91.39 | 77.50 | 76.67 |
| PPO pilot (3 seeds) | 90.83 / 1.564 | 91.39 | 78.33 | 78.89 |
| Coverage heuristic | 86.67 / 1.833 | 90.83 | 77.50 | 81.67 |
| **Fixed CLOSER, TOP, BACK** | **91.67 / 1.73** | 91.67 | 76.67 | **86.67** |

The coverage heuristic is structurally handicapped: it picks the bearing
farthest from any visited bearing, and CLOSER shares FRONT's bearing, so it
never approaches until last. The oracle teacher likes CLOSER (49% of its
movement labels), but it also stops as soon as entropy drops, and under
occlusion it is confidently wrong 20% of the time. BC inherits both habits.

## 4. The PPO pilot barely moved from its BC initialization

In the 2026-10-11 pilot the post-update KL was 0.001 to 0.005 per update against
a trust-region target of 0.02, with 8 optimizer steps per update, learning rate
0.0001 and 50 updates. Greedy validation accuracy stayed in 0.892 to 0.917 for
all three seeds; the selected checkpoints were updates 50, 5 and 40. That is an
under-trained policy, which the pilot plan acknowledged as a first budget. On
top of that, 59% of training episodes end at FRONT with zero decisions, so the
learner saw about 240 decisions per update from a 36-instance training set.

## 5. BC's teacher is misaligned with recognition

Already documented in the Issue 3 diagnosis: on fixed validation states the
entropy teacher raises state accuracy from 58.6% to 65.8%, a label-aware
one-step choice would reach 85.5%, and 54% of the teacher's STOP decisions are
on already-wrong predictions with a legal corrective view. The four BC variants
are indistinguishable within seed SD, validation expert agreement is 31% to 37%,
and every run selects epoch 1. More imitation of this teacher cannot fix the
ceiling in section 1 or the floor in section 2.

## 6. Experiments run today

Both are selected on validation only; test numbers are reported from the
repeated benchmark for information.

### 6a. PPO with a real budget (`configs/ppo_long.yaml`)

Ten times the updates (500), learning rate 0.0003, evaluation every 10 updates,
otherwise the pilot's reward, clipping, KL stop and selection rule. Output:
`D:\robot_rl\YCB_Camera_Demo\outputs\ppo_bc_long_20261013b`. A first attempt in
`ppo_bc_long_20261013` finished all 500 updates of seed 11 and was then refused
by the trainer's end-of-run source check, because `policy/offline.py` (a
registered code dependency) was edited while it ran; that directory is kept as
failure evidence and is not used.

The run passed the pre-registered promotion rule against the retained BC on the
120 validation scenes (mean utility gain 0.031, all three seeds improve,
no class loses more than five points):

| Method (validation) | Accuracy | Macro F1 | Views | Cost | Utility | Wrong active STOP (3 seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| FRONT only | 80.83 | 80.31 | 1.000 | 0.000 | 0.8083 | 21 |
| Coverage | 86.67 | 86.04 | 1.833 | 1.510 | 0.8365 | 0 |
| Random | 89.17 | 88.85 | 1.781 | 1.050 | 0.8707 | 0 |
| Full BC | 89.72 | 89.41 | 1.650 | 0.725 | 0.8827 | 9 |
| PPO pilot (50 updates) | 90.83 | 90.55 | 1.564 | 0.597 | 0.8964 | 8 |
| **PPO long (500 updates)** | **91.94** | **91.74** | **1.361** | **0.288** | **0.9137** | 19 |

Selected updates are 70, 70 and 60 with validation accuracy 94.17%, 91.67% and
90.00%. The curves matter more than the means: every seed peaks before update
80 and then drifts down, seed 37 to 82.5% by update 500, as the policy fits the
36 training instances. The longer budget helped through early exploration with
a larger step, not through sustained learning, and the three-seed spread on
validation is ± 2.10 points. PPO also stops actively more often than BC (19
wrong active STOPs against 9), which is the behaviour that costs it under
occlusion below.

### 6b. Fixed-sequence baseline registered in the benchmark

`FixedSequencePolicy` (CLOSER, TOP, BACK, then LEFT, RIGHT) is now a registered
deterministic method in `evaluation/robustness.py`, and the benchmark records
the PPO budget and selected updates from the PPO run instead of hard-coding the
pilot's. The benchmark was re-run to
`D:\robot_rl\YCB_Camera_Demo\outputs\robustness_v2_20261013` with the
longer-budget PPO.

10,560 replays (22 method/seed combinations; 2,640 validation, 7,920 test),
selection frozen before the first test replay. Cells are accuracy % / views /
normalized cost; multi-seed accuracies carry the sample SD. Compact evidence is
under [docs/results/benchmark_v2_20261013/](results/benchmark_v2_20261013/README.md).

| Method | Test normal | Test low light | Test occlusion |
| --- | --- | --- | --- |
| FRONT only | 91.67 / 1.00 / 0.00 | 73.33 / 1.00 / 0.00 | 58.33 / 1.00 / 0.00 |
| Coverage | 90.83 / 1.50 / 0.90 | 77.50 / 1.51 / 0.92 | 81.67 / 2.20 / 2.18 |
| Random (3) | 91.11 ± 0.96 / 1.51 / 0.69 | 77.22 ± 0.96 / 1.48 / 0.65 | 81.67 ± 1.44 / 2.26 / 1.74 |
| **Fixed CLOSER, TOP, BACK** | 91.67 / 1.46 / 0.42 | 76.67 / 1.47 / 0.45 | **86.67** / 2.33 / 1.30 |
| Oracle (privileged) | 91.67 / 1.21 / 0.16 | 77.50 / 1.14 / 0.17 | 70.00 / 1.47 / 0.56 |
| Full BC (3) | 91.39 ± 0.48 / 1.25 / 0.33 | 77.50 ± 0.00 / 1.31 / 0.46 | 76.67 ± 3.00 / 1.97 / 1.17 |
| PPO pilot (3, 2026-10-12 run) | 91.39 ± 0.48 / 1.23 / 0.26 | 78.33 ± 1.44 / 1.30 / 0.43 | 78.89 ± 0.48 / 1.85 / 0.99 |
| **PPO long (3)** | 91.67 ± 0.00 / 1.25 / **0.23** | **80.00 ± 3.00** / 1.24 / **0.28** | 77.78 ± 3.15 / 1.67 / 0.62 |

Utility (accuracy minus 0.02 × cost): PPO long is highest under normal light
(0.912) and low light (0.794); under occlusion the fixed sequence (0.841) and
random (0.782) both beat it (0.765).

What changed and what did not:

- **Low light is where the longer PPO gained** (+1.7 points over the pilot,
  +2.5 over BC) at the lowest movement cost of any multi-view method. It is the
  only policy that recovers any of the low-light cans (16.7% against 0% to 5%),
  by approaching early. The three-seed SD is 3 points, so this is a tendency
  on 120 scenes, not a settled margin.
- **Occlusion did not improve.** PPO long sits at 77.78%, below the pilot, below
  random, and nine points below the fixed sequence. Its wrong active STOP rate
  under occlusion is 11.9%: it learned on normal-light scenes that one close
  view usually settles the class, and under occlusion that habit stops too
  early. The fixed sequence wins there only because it keeps moving (2.33
  views) and reaches BACK.
- **Normal light is saturated** at 91.67% by the single always-wrong mug; every
  method within a point of that is at the ceiling.
- **The failure classes are unchanged**: low-light `can` and `camera`, and
  occluded `can` and `mug`, for every policy. These are the recognizer failures
  from section 1 and no policy change touched them.

Conclusion: a better-trained PPO is now the best learned policy and the best
method overall under normal and low light on this benchmark, but a scene-blind
fixed sequence still wins under occlusion, and the shifted-condition ceilings
are set by the recognizer. Further policy training on the current data cannot
change that ordering; the items in section 7 can.

## 7. What would actually move the shifted results

Update: items 1 to 3 were executed as the [shift-robust v3 experiment](shift_v3_result.md).

Ranked by expected gain per unit of work. Items 1 and 2 change what the
recognizer and the policies are trained on; item 3 changes a shared rule.
Each needs a decision because it changes the frozen story.

1. **Train the recognizer with photometric and occlusion augmentation**
   (brightness and gamma jitter spanning the 0.1 light scale, random erasing,
   mild crops). Training takes about 35 s on the local GPU. This is the only
   lever that can reach the low-light `can` and `camera` instances. The
   downstream caches, OOF heads, BC and PPO are all rebuilt from it, which is a
   few minutes of compute but a new output tree.
2. **Add synthetic shifted conditions to training and validation.** Darken and
   occlude the existing normal-light renders (or render the 12 validation
   models under the two real shift settings in Isaac Sim, 1,440 images). Without
   shifted validation data nothing can be selected for robustness without
   touching the test set, and without shifted training episodes BC and PPO
   cannot learn to go BACK when the front is blocked. The feature-bank schema
   currently rejects non-normal train and validation groups and would need a
   `synthetic_*` condition.
3. **Revisit the shared stopping and fusion rule on validation.** With a second
   view required before the confidence stop, the fixed sequence reaches 93.33%
   on validation and 91.67% under occlusion, and the geometric-mean fusion is
   sharper after a confidently wrong FRONT view. Validation alone cannot
   separate these rules (one scene is 0.83 points) until item 2 exists.
4. **Give BC a better teacher** (label-aware one-step demonstrations) only after
   items 1 and 2; otherwise it imitates a better teacher into the same ceiling.

What is not worth doing: more BC input ablations, more epochs of the same BC,
or re-running the coverage heuristic. The evidence above says none of them can
pass the fixed sequence under the current recognizer and rules.
