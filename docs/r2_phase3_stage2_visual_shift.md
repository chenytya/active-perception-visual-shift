# R2 Phase 3, stage 2: visual distribution shift robot evaluation

**Result: Low Light did not reduce task success for any method; Partial Occlusion did, and how much depended on whether the method looked again.** With one view (FRONT only), task success fell from 45/48 to 34/48 under occlusion. Fixed Sequence and PPO-BC-NoSTOP kept every completed episode correct under both shifts, at two to four times the robot motion time of Full BC. Full BC lost two episodes under occlusion to early learned STOPs and none under Low Light.

All 720 scheduled closed-loop episodes ran in Isaac Sim on the four-legged T2-Table and were replayed exactly from their saved images. No model was retrained and the locked final test was not used.

## Setup

| | |
| --- | --- |
| Environment | T2-Table (0.40 × 0.30 m top at 0.30 m, four legs), identical in all three conditions |
| Conditions | Normal; Low Light (light scale 0.1, no blocker); Partial Occlusion (normal light, blocker) |
| Control | T2-Table Normal, for both shifts. T0 and the Phase 2 episodes are not used as a reference. |
| Objects | 12 dev_test objects (2 per class), 4 start orientations each, the Phase 2 seeds |
| Methods | FRONT only, Random, Fixed Sequence, Full BC, PPO-BC-NoSTOP (frozen v3 checkpoints, policy seed 11) |
| Protocol | Phase 2 episode loop: mean fusion, at most 4 views, automatic confidence stop at entropy ≤ 0.7 nats after ≥ 2 views, learned STOP legal |
| Episodes | 3 conditions × 12 objects × 4 orientations × 5 methods = 720, including 180 pilot episodes |

- **Low Light.** Dome 100 and key 150 instead of 1000 and 1500, exposure fixed. This is the setting recorded for all 120 v3 dev_test low-light groups. The value 0.35 in `configs/methodology_v3.yaml` is the pixel scale of the synthetic-shift bank, which v3 switched off. Validated on 71 matched image pairs: mean brightness ratio 0.353 (0.396 in the v3 dataset images), no compensation, no invalid image.
- **Partial Occlusion.** The v3 blocker, same size and horizontal placement, lowered by 0.15 × object height so that it stands on the tabletop (the original floats). It has a PhysX collider and is a planner obstacle. Measured occlusion: 27.6% of the object's pixels at FRONT and 32.1% at CLOSER on average; LEFT, RIGHT, TOP and BACK are unoccluded. Detailed validation records are archived outside this public release.
- **Table.** Detailed validation records are archived outside this public release.
- **Known limit carried into the runs.** CLOSER is unreachable for bowl `…1aea27` (0.1 mm short of the 0.02 m margin). A policy that selects it ends the episode as a motion failure. No action was substituted and no margin was relaxed.

## Main results

Task success = correct final class and no motion failure, over all 48 scheduled episodes per cell.

| Method | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| FRONT only | 45/48 (0.938) | 47/48 (0.979) | 34/48 (0.708) |
| Random | 46/48 (0.958) | 46/48 (0.958) | 43/48 (0.896) |
| Fixed Sequence | 44/48 (0.917) | 44/48 (0.917) | 44/48 (0.917) |
| Full BC | 45/48 (0.938) | 48/48 (1.000) | 43/48 (0.896) |
| PPO-BC-NoSTOP | 43/48 (0.896) | 45/48 (0.938) | 44/48 (0.917) |

Accuracy among completed episodes, and failed episodes (motion failures):

| Method | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| FRONT only | 0.938, 0 failed | 0.979, 0 failed | 0.708, 0 failed |
| Random | 1.000, 2 failed | 1.000, 2 failed | 0.956, 3 failed |
| Fixed Sequence | 1.000, 4 failed | 1.000, 4 failed | 1.000, 4 failed |
| Full BC | 0.938, 0 failed | 1.000, 0 failed | 0.896, 0 failed |
| PPO-BC-NoSTOP | 0.977, 4 failed | 1.000, 3 failed | 1.000, 4 failed |

Views and robot motion time per episode (simulation seconds, all scheduled episodes):

| Method | Views: Normal / Low / Occlusion | Motion time: Normal / Low / Occlusion |
| --- | --- | --- |
| FRONT only | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| Random | 2.65 / 2.92 / 3.27 | 4.55 / 5.20 / 6.18 |
| Fixed Sequence | 2.54 / 2.58 / 3.04 | 2.28 / 2.39 / 3.47 |
| Full BC | 1.67 / 1.19 / 1.75 | 1.53 / 0.39 / 1.68 |
| PPO-BC-NoSTOP | 2.67 / 2.83 / 3.23 | 4.45 / 5.05 / 6.21 |

- **Every failed episode is a motion failure, and 29 of the 30 come from one object.** Fixed Sequence always goes to CLOSER first, so it fails on all four orientations of bowl `…1aea27` in every condition. The 30th is a planning failure on the other bowl (see Robot motion).
- **Without that bowl's CLOSER limit,** Fixed Sequence and PPO-BC-NoSTOP would have no failed episode in any condition; this is a tabletop-geometry effect, not a visual one.

![Task success, views and motion time](results/r2_phase3_stage2/extended/figures/success_views_time.png)

## Paired comparison with Normal

Same object, orientation and method. Intervals are 95% bootstrap intervals over the 12 objects; they are descriptive.

| Shift | Method | Task success difference | Success → failure | Failure → success | View sequence changed |
| --- | --- | --- | --- | --- | --- |
| Low Light | FRONT only | +0.042 (0.00 to +0.13) | 0 | 2 | 0/48 |
| Low Light | Random | 0.000 | 0 | 0 | 10/48 |
| Low Light | Fixed Sequence | 0.000 | 0 | 0 | 9/48 |
| Low Light | Full BC | +0.063 (0.00 to +0.17) | 0 | 3 | 23/48 |
| Low Light | PPO-BC-NoSTOP | +0.042 (0.00 to +0.10) | 0 | 2 | 17/48 |
| Partial Occlusion | FRONT only | −0.229 (−0.42 to −0.08) | 11 | 0 | 0/48 |
| Partial Occlusion | Random | −0.063 (−0.17 to 0.00) | 3 | 0 | 17/48 |
| Partial Occlusion | Fixed Sequence | 0.000 | 0 | 0 | 16/48 |
| Partial Occlusion | Full BC | −0.042 (−0.13 to 0.00) | 2 | 0 | 16/48 |
| Partial Occlusion | PPO-BC-NoSTOP | +0.021 (0.00 to +0.06) | 0 | 1 | 19/48 |

- **Low Light: no method lost an episode.** The small gains (2–3 episodes) are within what 12 objects can show and are not claimed as an improvement.
- **Partial Occlusion: only the single-view baseline has an interval that excludes zero.** The differences for the four active methods are 0 to 3 episodes of 48.

## RQ1 — Recognition robustness

Single FRONT image (the first observation of every scene), frozen ResNet18, T = 1.330:

| | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Accuracy | 45/48 (0.938) | 47/48 (0.979) | 34/48 (0.708) |
| Mean P(true class) | 0.830 | 0.847 | 0.608 |
| Mean entropy (nats) | 0.467 | 0.500 | 0.807 |
| Share with entropy ≤ 0.7 | 0.77 | 0.73 | 0.40 |
| Change of P(true) vs Normal | — | +0.017 (−0.05 to +0.10) | −0.222 (−0.37 to −0.09) |
| Correct → incorrect / incorrect → correct | — | 0 / 2 | 11 / 0 |

- **Low Light barely changes the FRONT prediction.** Accuracy and P(true) are unchanged within the interval. By class the changes go both ways: mugs gain (+0.23 P(true), two errors corrected), cans lose confidence (−0.11, entropy +0.38) without becoming wrong.
- **Partial Occlusion degrades FRONT recognition clearly.** Bowls are hit hardest (2/8 correct, P(true) −0.66), then laptops (5/8, −0.27) and bottles (7/8, −0.35). Cans and cameras stay 8/8. No FRONT image is below the 0.7-nat threshold for bowls, laptops or bottles.
- **The damage is confined to the occluded views.** Per view, matched scenes, change of single-image P(true) under occlusion: FRONT −0.22, CLOSER −0.06 (entropy +0.23), LEFT, RIGHT, TOP and BACK between −0.04 and +0.03. That matches the measured occlusion: only FRONT and CLOSER are covered.
- **Low Light lowers confidence a little in the other views.** P(true) changes by −0.02 to −0.07 and entropy rises by 0.13–0.24 nats at LEFT, TOP, BACK and CLOSER. These per-view rows rest on 23–44 matched scenes and on whichever views the policies chose to visit.

Tables: [front_view_recognition.csv](results/r2_phase3_stage2/extended/front_view_recognition.csv), [per_view_recognition.csv](results/r2_phase3_stage2/extended/per_view_recognition.csv), [confusion.csv](results/r2_phase3_stage2/extended/confusion.csv), [per_class.csv](results/r2_phase3_stage2/extended/per_class.csv).

## RQ2 — Next-best-view selection

Second action (the action after FRONT), 48 episodes per cell. "CLOSER" includes requests that failed because the view is unreachable.

| Method | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Full BC | STOP 22, BACK 20, TOP 4, RIGHT 2 | STOP 41, BACK 4, TOP 3 | STOP 19, BACK 21, TOP 7, RIGHT 1 |
| PPO-BC-NoSTOP | CLOSER 26, RIGHT 15, TOP 4, LEFT 3 | CLOSER 24, RIGHT 16, TOP 4, LEFT 4 | CLOSER 31, RIGHT 13, TOP 4 |

- **Both learned policies change their choices under shift.** The full view sequence differs from Normal in 16–23 of 48 episodes.
- **Full BC under Low Light mostly stops.** It stops after FRONT in 41 episodes instead of 22.
- **Under occlusion, Full BC moves to unoccluded views; PPO-BC-NoSTOP mostly does not.** Using the measured occlusion of each scene:

  | Method | Second views requested | Unoccluded view chosen | CLOSER chosen | Mean occlusion: FRONT → chosen view |
  | --- | --- | --- | --- | --- |
  | Full BC | 29 | 29 | 0 | 0.27 → 0.00 |
  | PPO-BC-NoSTOP | 48 | 17 | 31 | 0.28 → 0.20 |
  | Fixed Sequence | 48 | 0 | 48 | 0.28 → 0.32 |
  | Random | 48 | 42 | 6 | 0.28 → 0.03 |

  CLOSER looks from the same side as FRONT at half the distance, so it is at least as occluded. PPO-BC-NoSTOP chooses it more often under occlusion than in Normal (31 vs 26); its later views are what restore the prediction.
- **Additional views recover most occlusion errors.** Of the episodes whose FRONT prediction was wrong under occlusion, the final result was correct in 11 of 13 (Fixed Sequence), 11 of 15 (PPO-BC-NoSTOP), 10 of 15 (Random) and 8 of 13 (Full BC). The unrecovered ones are motion failures for Fixed Sequence and PPO-BC-NoSTOP, three motion failures and two wrong answers for Random, and early STOPs for Full BC.

Tables: [view_selection.csv](results/r2_phase3_stage2/extended/view_selection.csv), [view_sequences.csv](results/r2_phase3_stage2/extended/view_sequences.csv), [occlusion_next_view_summary.csv](results/r2_phase3_stage2/extended/occlusion_next_view_summary.csv).

## RQ3 — Stopping behavior

How episodes ended (learned STOP / automatic confidence stop / budget exhausted / motion failure):

| Method | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Full BC | 34 / 14 / 0 / 0 | 48 / 0 / 0 / 0 | 44 / 4 / 0 / 0 |
| PPO-BC-NoSTOP | 0 / 26 / 18 / 4 | 0 / 25 / 20 / 3 | 0 / 13 / 31 / 4 |
| Fixed Sequence | 0 / 29 / 15 / 4 | 0 / 28 / 16 / 4 | 0 / 17 / 27 / 4 |
| Random | 0 / 31 / 15 / 2 | 0 / 24 / 22 / 2 | 0 / 14 / 31 / 3 |

- **Full BC stops earlier under Low Light, and it was right every time.** All 48 episodes end with a learned STOP after 1.19 views on average, and all 48 are correct. In this sample the earlier stopping cost nothing; with 12 objects that is not evidence that it is safe in general.
- **Full BC stops too early under occlusion in a few cases.** Wrong learned STOPs: 3 in Normal, 0 in Low Light, 5 under occlusion.
  - Three of the five are laptops where it stopped on the occluded FRONT image alone.
  - The other two are mug `…c92cc4` after FRONT-BACK-RIGHT, which it also gets wrong in Normal.
- **No automatic confidence stop was wrong** in any condition or method (0 of 225).
- **PPO-BC-NoSTOP has no learned STOP and keeps its accuracy by looking longer.** Under occlusion it uses 3.23 views instead of 2.67, exhausts the budget in 31 episodes instead of 18, and all 44 completed episodes are correct.
- **Occlusion makes the confidence stop fire less.** For the three methods without a learned STOP, confidence stops drop from 26–31 to 13–17 of 48, because the fused entropy stays above 0.7 nats longer.

![How episodes ended](results/r2_phase3_stage2/extended/figures/terminations.png)

## RQ4 — Robot efficiency

| Under Partial Occlusion | Task success | Views | Robot motion time (sim s) | Joint path (rad) |
| --- | --- | --- | --- | --- |
| Full BC | 43/48 | 1.75 | 1.68 | 2.05 |
| Fixed Sequence | 44/48 | 3.04 | 3.47 | 3.84 |
| PPO-BC-NoSTOP | 44/48 | 3.23 | 6.21 | 6.63 |
| Random | 43/48 | 3.27 | 6.18 | 6.74 |

- **More views cost robot time, and the shift raises that cost.** From Normal to occlusion the motion time grows by 1.19 s for Fixed Sequence, 1.76 s for PPO-BC-NoSTOP and 0.14 s for Full BC.
- **PPO-BC-NoSTOP matches Fixed Sequence in success but not in cost.** Both reach 44/48 under occlusion; PPO-BC-NoSTOP needs 1.8 times the motion time, because its view order involves longer transitions.
- **Full BC is the cheapest and, under occlusion, one episode behind.** It uses about half the motion time of Fixed Sequence for 43/48 instead of 44/48, and its failures are wrong answers, where the other two fail by motion on one bowl.
- **Under Low Light, Full BC is both the most successful and the cheapest** (48/48 with 0.39 s), because it mostly stops after FRONT and FRONT recognition holds.
- **Clocks are separate.** Motion times are simulated seconds. Mean wall-clock time per episode is up to 0.57 s for planning, 0.02–0.08 s for inference and 0.2–2.2 s for rendering; they are in [summary.csv](results/r2_phase3_stage2/extended/summary.csv) and are not added to the simulated time. No offline movement cost is compared with these seconds.

![Accuracy-cost trade-off](results/r2_phase3_stage2/extended/figures/accuracy_cost.png)

## RQ5 — Failure attribution

All 59 unsuccessful episodes of 720, by cause:

| Cause | Normal | Low Light | Partial Occlusion | Which methods |
| --- | --- | --- | --- | --- |
| Single-view recognition error | 3 | 1 | 14 | FRONT only |
| Premature learned STOP | 3 | 0 | 5 | Full BC |
| Poor viewpoint choice (another method succeeded on the scene) | 1 | 0 | 2 | PPO-BC-NoSTOP (1), Random (2) |
| Confident wrong recognition (automatic stop) | 0 | 0 | 0 | — |
| Infeasible viewpoint | 10 | 9 | 10 | Random, Fixed Sequence, PPO-BC-NoSTOP |
| Planning failure | 0 | 0 | 1 | Random |
| Execution failure | 0 | 0 | 0 | — |
| PhysX collision | 0 | 0 | 0 | — |

- **Visual shift causes recognition and stopping errors, not motion errors.** The infeasible-viewpoint count is the same in all three conditions (9–10), because it depends only on the table and the bowl.
- **The infeasible viewpoints are not attributed to the recognizer.** In several of these episodes the belief was already correct when the move was refused; they still count as failures.

Per-episode list: [failure_attribution.csv](results/r2_phase3_stage2/extended/failure_attribution.csv).

## Robot motion

| | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Moves requested | 275 | 274 | 361 |
| Planned and executed | 265 | 265 | 350 |
| Executed moves that passed every check | 265 | 265 | 350 |
| Refused: infeasible viewpoint | 10 | 9 | 10 |
| Refused: planning failure | 0 | 0 | 1 |
| PhysX contacts | 0 | 0 | 0 |
| Minimum world clearance, planned / executed (m) | 0.0203 / 0.0204 | 0.0203 / 0.0204 | 0.0203 / 0.0204 |
| Minimum executed self clearance (m) | 0.0250 | 0.0250 | 0.0250 |
| Maximum joint tracking error (rad) | 0.082 | 0.082 | 0.082 |
| Maximum final camera position error (mm) | 0.31 | 0.31 | 0.31 |
| Maximum camera position error at capture (mm) | 1.17 | 1.82 | 1.82 |

- **Planning success 880/910, execution success 880/880.** No rejected trajectory was executed and no image was taken at an unreached view.
- **The one planning failure** is on bowl `…d9846c`, whose CLOSER configuration has only 0.4 mm of margin. After the arm arrived there, its measured state was 0.0188 m from the tabletop, so the planner refused it as a start state for the next move. The margin was not relaxed.
- **The blocker caused no motion failure.**

## Verification and reproducibility

- **Run identity.** Commit `6a9eeea`, no tracked file modified, Isaac Sim 6.1.0, fingerprint `b2cb8b7f3e30…`. Four simulator processes ran in parallel, split by condition and object, with no duplicated episode.
- **Frozen models.** Recognizer `a5c10115c227…`, calibration `e1fc0d1beef5…` and both policy checkpoints equal the v3 freeze.
- **Replay.** `verify` re-ran the frozen models on the saved images of all 720 episodes: 1,600 steps, maximum probability difference 0.0, no action, prediction or termination mismatch, no missing image, every image attributed to one episode. Result in [verification.json](results/r2_phase3_stage2/verification.json).
- **Schedule.** 240 of 240 episodes present per condition; none missing, none unexpected.
- **Pilot.** The 180 start-0 episodes were verified the same way before the extension ([verification_pilot.json](results/r2_phase3_stage2/verification_pilot.json), [pilot tables](results/r2_phase3_stage2/pilot/)); they were not re-run.
- **Tests.** `pytest -q`: 593 passed, 1 skipped.

```
python scripts/r2_phase3_stage2_visual_shift.py audit
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage2_visual_shift.py validate --part low_light
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage2_visual_shift.py run --stage pilot
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_stage2_visual_shift.py run --stage extended
python scripts/r2_phase3_stage2_visual_shift.py verify
python scripts/r2_phase3_stage2_analysis.py --stage extended --publish-results docs/results/r2_phase3_stage2
```

Raw episode logs and images are in `outputs/r2_phase3_stage2/` (not committed); their checksums are in [episode_log_checksums.json](results/r2_phase3_stage2/episode_log_checksums.json).

## Limitations

- **Small sample.** 12 objects, two per class. One episode is 2.1 percentage points of a cell; differences of one to three episodes are not evidence of a ranking.
- **One object drives the motion failures.** 29 of 30 failed episodes are the CLOSER limit of one bowl on this tabletop. It lowers the task success of the three methods that request CLOSER by up to 8 points in every condition.
- **The blocker is not the v3 blocker exactly.** It is lowered onto the tabletop; for low objects this changes which part is hidden (up to 0.21 difference in occlusion in one scene). The robot scene also differs from the v3 dataset scene in camera distance and object scale.
- **Low Light is somewhat darker than in the v3 images** (brightness ratio 0.353 vs 0.396), with the same light scale.
- **Normal here is T2-Table Normal.** It is not the Phase 2 Normal on the reference pedestal, and the two are not compared.
- **One policy seed and one planner seed.** Random uses the same random actions in all three conditions, so its sequences differ between conditions only through earlier or later stops.
- **Per-view recognition rows** cover only the views the policies visited.
- **No combined shift, background shift or clutter** was run, as specified.
