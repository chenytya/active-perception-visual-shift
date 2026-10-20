# Phase 1 results — random, heuristic, and BC under visual distribution shift

Phase 1 asked whether imitation-learned next-best-view selection beats
non-learning baselines, and how all of them hold up under low light, partial
occlusion, and unseen object instances. This document consolidates the final
matched comparison. Every number comes from the frozen benchmark run
`D:\robot_rl\YCB_Camera_Demo\outputs\robustness_20261012` (completed
2026-10-12); compact copies and provenance hashes are committed under
[docs/results/phase1/](results/phase1/README.md), and the full metric tables are
in [tables.md](results/phase1/tables.md).

## What was compared

| Method | Seeds | Uses | Notes |
| --- | --- | --- | --- |
| FRONT only | 1 | first image only | Diagnostic lower bound, one view |
| Random | 3 | legal moves, uniform | Stops only through the shared rule or budget |
| Coverage heuristic | 1 | observed view geometry | Farthest bearing from the nearest visited view; no lookahead |
| One-step oracle | 1 | peeks at candidate views | Privileged entropy reference; BC teacher; not an accuracy bound |
| Vanilla BC | 3 | embedding + current view | 518 inputs |
| BC + uncertainty | 3 | + fused entropy | 519 inputs |
| BC + view history | 3 | + visited mask | 524 inputs |
| Full BC | 3 | all of the above | 525 inputs |

All methods share the frozen ResNet18 recognizer and its validation temperature,
arithmetic-mean fusion of calibrated probabilities, the 0.7 nat entropy stop,
a four-observation budget counting the initial `FRONT` view, the same scenes
and starts, and the same movement-cost definition (Euclidean travel between
recorded camera positions, normalized by the scene camera radius). The four BC
variants were trained on the same 6,668 instance-disjoint demonstration states
with out-of-fold recognizer probabilities, hidden width 128, seeds 11/23/37,
and validation-only checkpoint selection (epoch 1 in every run). The protocol
and all checkpoints were frozen in `selection_frozen.json` before the first
test replay. Phase 1 covers 18 method/seed combinations: 2,160 validation and
6,480 test episodes out of the 10,080 in the run. PPO rows in the same run are
Phase 2 and are reported in [the roadmap](project_roadmap_zh.md).

## Headline numbers on unseen test instances

Accuracy is the final-class accuracy in percent; views include the initial
image; cost is normalized travel in camera radii; S@4 is correct and confident
recognition within four views. Multi-seed cells show mean ± sample SD.

**Normal light (120 scenes)**

| Method | Accuracy | Views | Cost | S@4 |
| --- | --- | --- | --- | --- |
| FRONT only | 91.67 | 1.000 | 0.000 | 75.83 |
| Random | 91.11 ± 0.96 | 1.514 | 0.692 | 81.94 |
| Coverage heuristic | 90.83 | 1.500 | 0.902 | 82.50 |
| One-step oracle | 91.67 | 1.208 | 0.163 | 85.00 |
| Vanilla BC | 91.67 ± 0.00 | 1.294 | 0.384 | 81.67 |
| BC + uncertainty | 91.11 ± 0.96 | 1.306 | 0.385 | 81.94 |
| BC + view history | 91.67 ± 0.00 | 1.289 | 0.375 | 81.67 |
| Full BC | 91.39 ± 0.48 | 1.253 | 0.331 | 81.11 |

**Low light (same 120 scenes)**

| Method | Accuracy | Views | Cost | S@4 |
| --- | --- | --- | --- | --- |
| FRONT only | 73.33 | 1.000 | 0.000 | 67.50 |
| Random | 77.22 ± 0.96 | 1.478 | 0.649 | 71.67 |
| Coverage heuristic | 77.50 | 1.508 | 0.919 | 70.00 |
| One-step oracle | 77.50 | 1.142 | 0.167 | 73.33 |
| Vanilla BC | 77.50 ± 0.00 | 1.389 | 0.578 | 70.83 |
| BC + uncertainty | 77.50 ± 0.00 | 1.375 | 0.573 | 70.28 |
| BC + view history | 77.50 ± 0.00 | 1.306 | 0.478 | 70.56 |
| Full BC | 77.50 ± 0.00 | 1.311 | 0.465 | 71.11 |

**Partial occlusion (same 120 scenes)**

| Method | Accuracy | Views | Cost | S@4 |
| --- | --- | --- | --- | --- |
| FRONT only | 58.33 | 1.000 | 0.000 | 41.67 |
| Random | 81.67 ± 1.44 | 2.256 | 1.737 | 55.00 |
| Coverage heuristic | 81.67 | 2.200 | 2.180 | 60.83 |
| One-step oracle | 70.00 | 1.467 | 0.559 | 60.83 |
| Vanilla BC | 76.67 ± 0.83 | 1.936 | 1.142 | 56.94 |
| BC + uncertainty | 77.50 ± 2.20 | 2.011 | 1.236 | 57.50 |
| BC + view history | 77.22 ± 0.48 | 2.000 | 1.232 | 56.94 |
| Full BC | 76.67 ± 3.00 | 1.975 | 1.169 | 57.22 |

## Findings

**Research question 1: do BC-selected views improve recognition, view
efficiency, and movement cost over random and heuristic selection?** Only
partly. Under normal light and low light every multi-view method lands within
one percentage point of the others in accuracy, which is inside the seed
spread, so BC does not improve recognition. What BC does change is efficiency:
Full BC reaches that accuracy with 1.25 views and 0.33 radii of travel against
1.51 views and 0.69 radii for random and 0.90 radii for coverage, roughly a
halving of movement at matched accuracy. Under partial occlusion the picture
reverses. Random and coverage reach 81.67% by spending more views (2.2 to 2.3)
and far more travel (1.7 to 2.2 radii), while the BC variants stop earlier and
give up about five percentage points. The accuracy-minus-cost utility in the
full tables puts random ahead of every learned policy under occlusion, so the
honest summary is: BC buys movement efficiency, not accuracy, and the trade
turns against it when extra views are what the scene needs.

**The oracle is not an accuracy upper bound.** The teacher optimizes entropy
reduction minus cost. Under occlusion it reaches only 70.00%, below random,
because fused entropy can fall while the prediction becomes confidently wrong
(20.00% of occluded scenes end in a wrong active STOP). BC imitates this
teacher imperfectly, with validation expert agreement of 31% to 37% and oracle
regret near 0.10 nats against 0.15 for random and 0.18 for coverage, and in
this condition imperfect imitation is partly protective.

**Research question 2: how do the methods and their uncertainty estimates hold
up under shift?** Paired on identical scenes, low light costs every multi-view
method 13 to 14 percentage points and the single-view baseline 18. Occlusion
costs the single-view baseline 33 points, random and coverage 9, and the BC
variants 13.6 to 15, while adding roughly 0.7 views for every method except the
oracle. The uncertainty estimate degrades more than the accuracy does: ECE on
the final fused prediction is 0.04 to 0.06 under normal light and 0.12 to 0.17
under both shifts, and the share of episodes that end unresolved rises from about 13% to
about 34% for BC under occlusion. A fixed error floor is shared by every
method because the threshold was chosen on normal-light validation views:
3.33% of normal, 14.17% of low-light, and 9.17% of occluded test scenes stop
confidently and wrongly on the first image before any policy is consulted. No
view-selection policy can recover those scenes; only the recognizer, the
fusion rule, or the stopping rule can.

**BC ablation.** Adding uncertainty, view history, or both to the vanilla
inputs changes test accuracy by at most one point in any condition, within
the seed SD. The history input gives the most consistent cost reduction under
low light (0.48 and 0.47 radii for the history and full variants against 0.58
for vanilla), but with three seeds this is a tendency rather than a result.
Validation expert agreement is highest for vanilla (36.7%) and 31% to 35% for
the richer variants, so the extra inputs did not make the teacher easier to
imitate.

**Validation versus test instances.** Validation instances are harder than the
test instances under the same normal light (FRONT only: 80.83% against
91.67%). Both partitions are disjoint from training, so this is a difference
between two small draws of two instances per class, not an unseen-instance
effect, and validation was reused repeatedly for selection. Treat the
validation columns in the full tables as development evidence only.

## Limitations recorded with the run

- The test bank was evaluated in earlier experiments; this is a repeated
  benchmark, not a first untouched test.
- Validation was reused for development and checkpoint selection.
- Seed dispersion is the sample SD over three training seeds, not a confidence
  interval over object instances; each class has only two test instances.
- FRONT only, coverage, and the oracle are deterministic and have one run.
- Low light and occlusion each have a single severity; there is no severity
  sweep. All episodes are offline replays of six pre-rendered views per scene,
  not live camera motion.

## Reproducing

The benchmark is resumable and verifies every input hash. From
`D:\robot_rl\YCB_Camera_Demo`:

```powershell
scripts\run_roadmap_stage.ps1 -Stage robustness          # run or verify
scripts\run_roadmap_stage.ps1 -Stage robustness -Status  # progress only
```

Regenerate the committed Phase 1 evidence from the completed summary:

```powershell
D:\robot_rl\ycb-camera-pilot\.venv\Scripts\python.exe scripts\report_phase1.py
```

`docs/results/phase1/evidence.json` records the SHA-256 of the summary it was
built from, the recipe hash, the protocol, and the limitation list above.
