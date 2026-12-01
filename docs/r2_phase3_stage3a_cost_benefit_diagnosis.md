# R2 Phase 3 stage 3A: cost-benefit diagnosis for reliable, low-cost robotic active perception

Analysis only. No model was trained, no threshold was selected, no new robot episode was run, and the final test was not
accessed. Stage 3B is specified, not implemented.

- Data: the 720 stage-2 episodes (Franka Panda, eye-in-hand camera, T2-Table; Normal, Low Light, Partial Occlusion;
  12 dev_test objects x 4 starts x 5 baselines), frozen Methodology v3 models.
- Outputs: `docs/results/r2_phase3_stage3a/`. Script: `scripts/r2_phase3_stage3a_diagnosis.py`.
- Every claim is marked **observed** (computed from logged data), **inferred**, **privileged** (uses ground truth or
  images the robot did not have at decision time) or **proposed**.

## 1. Result in brief

1. **Observed.** Most robot motion was spent after the answer was already right. Of 880 executed moves, 790 started from a
   fused prediction that was already correct; they account for 90.5 % of all simulated motion time. 311 of them raised the
   true-class probability, 466 did not, and 13 turned a correct prediction wrong.
2. **Observed.** The moves that mattered are few: 90 moves started from a wrong prediction and 61 of them corrected it.
   47 of those 61 are in Partial Occlusion.
3. **Observed.** Full BC is the cheapest multi-view method in every condition (1.20 s per scheduled episode pooled, against
   2.71 s for Fixed Sequence and 5.2 to 5.3 s for PPO-BC-NoSTOP and Random) with a pooled task success of 136/144.
   Its 8 unsuccessful episodes are all wrong learned STOPs.
4. **Observed.** All 8 wrong learned STOPs were made at low confidence: entropy 0.89 to 1.41 and margin 0.02 to 0.21.
   No learned STOP with entropy below 0.70 was wrong (57 of 57 correct).
5. **Observed.** 30 episodes failed in motion; 29 requested a view that has no collision-free configuration
   (CLOSER for one bowl). 22 of the 30 had a correct belief when they failed.
6. **Observed.** Changing the fusion rule on the visited views does not raise accuracy. It lowers NLL.
7. **Inferred.** The cost problem is a stopping problem, the reliability problem under occlusion is a
   stop-too-early problem for one policy, and the failure problem is a feasibility-mask problem. They can be addressed by
   one STOP/MOVE decision. Whether the benefit of a move can be predicted before it is made is not shown by these data.

None of this identifies a minimum necessary cost. Five policies were tested; the cheapest of them is not the optimal policy.

## 2. Definitions

| Term | Definition |
| --- | --- |
| Task success | correct final classification and the scheduled episode completed without a motion failure |
| C_motion | sum of the simulated execution time of every attempted move of the episode, in simulation seconds. A move rejected before execution (unreachable view, planning failure) executed nothing and adds 0 s; this is a measured zero, not a missing value |
| Recognition label | first observation x last observed prediction: CC, CW, WC, WW |
| Execution status | completed or failed; a separate axis. After a failed episode there is no final classification result |
| R_completed | initially wrong, completed and finally correct / initially wrong and completed |
| R_task | initially wrong with task success / initially wrong and scheduled |
| Intervals | 95 % percentile bootstrap over the 12 objects, 2,000 samples |

Cost is reported per scheduled episode, with the cost of successful episodes given separately. Wall-clock times (planning
0.21 s, inference 0.06 s, rendering 1.23 s per episode on average) are listed in `episode_outcomes.csv` and are never added
to simulation time. Planned duration is on average 13 % shorter than the simulated execution time (settling).

Reliability target and margin for Stage 3B are fixed in `stage3b_joint_decision_spec.md` (0.95 task success in Normal,
at most 0.05 lower under each shift). They were written after the stage-2 results were known and are not used to rank
the stage-2 methods.

## 3. Audit

Details: `source_audit_and_compatibility.md`.

- **Observed.** 720 of 720 episode logs match the published checksums; one stage-2 commit; stage-2 verification passed.
- **Observed.** 210 published cell values were recomputed from the logs with 0 mismatches. Totals: 720 scheduled, 690
  completed, 30 failed, 661 task successes, 1,600 observations, 910 attempted moves, 880 executed, 0 contacts.
- **Observed.** The mean of the published single-view probabilities equals the logged fused vector for all 1,600 observations.
- Not stored: logits, embeddings, policy logits, images of unvisited views, joint trajectories.
- R1 has validation results only, no dev_test or shift result. R3's gate was selected for PPO policies, not for Full BC.
  R4's gain belongs to a ground-truth Teacher; no deployable R4 policy beats a fixed sequence. All three use normalized
  camera travel as cost, not robot time, and none models unreachable views.

## 4. Recognition outcomes

`episode_outcomes.csv`, `cost_success_by_method_condition.csv`, `recovery_by_class.csv`, `recovery_by_object.csv`.

All 720 scheduled episodes (observed):

| | CC | CW | WC | WW | Total |
| --- | --- | --- | --- | --- | --- |
| Completed | 613 | 1 | 48 | 28 | 690 |
| Failed in motion | 21 | 0 | 1 | 8 | 30 |

Task success is the 661 completed episodes with a correct final prediction (613 + 48). The 22 failed episodes whose last
observed belief was correct are not successes.

Per method, three conditions pooled (144 scheduled episodes each; observed):

| Method | Task success | Failed | CC | CW | WC | WW | R_completed | R_task |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FRONT only | 126 | 0 | 126 | 0 | 0 | 18 | 0/18 | 0/18 |
| Random | 135 | 7 | 127 | 0 | 13 | 4 | 12/14 = 0.86 | 12/17 = 0.71 |
| Fixed Sequence | 132 | 12 | 127 | 0 | 15 | 2 | 15/15 = 1.00 | 15/17 = 0.88 |
| Full BC | 136 | 0 | 127 | 1 | 9 | 7 | 9/16 = 0.56 | 9/16 = 0.56 |
| PPO-BC-NoSTOP | 132 | 11 | 127 | 0 | 12 | 5 | 12/13 = 0.92 | 12/17 = 0.71 |

- The labels include failed episodes, so CC + WC is larger than task success for the methods with motion failures.
- The initial-wrong counts differ between methods (16 to 18) although every method starts with the same FRONT view of the
  same scene: each episode renders FRONT again, and rendering is not bit-reproducible.
- Recovery intervals are wide. For Full BC the object-clustered interval of R_completed is [0, 1]: the 16 initially wrong
  episodes come from few objects.
- Intermediate events: a correct prediction turned wrong at some step in 13 episodes and was right again at the end in 12
  of them. Only one completed episode ends CW (Full BC, Normal).
- Unsuccessful completed episodes concentrate in three objects: one mug (9 episodes), one laptop (6) and a second mug (4).

## 5. Observed value of each acquired view

`observation_value.csv`, `observation_value_summary.csv`, `moves_from_correct_belief.csv`.

All 880 acquired views, by the state before the move (observed):

| Before the move | Moves | Wrong to correct | Correct to wrong | Same correctness, P(true) up | Same correctness, P(true) not up |
| --- | --- | --- | --- | --- | --- |
| Fused prediction wrong | 90 | 61 | | 21 | 8 |
| Fused prediction correct | 790 | | 13 | 311 | 466 |

Share of each method's executed motion time that started from an already correct prediction (observed):

| Method | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Random | 0.92 | 0.96 | 0.83 |
| Fixed Sequence | 0.87 | 0.98 | 0.91 |
| Full BC | 0.86 | 0.93 | 0.64 |
| PPO-BC-NoSTOP | 0.92 | 1.00 | 0.89 |

By acquired view (observed; mean change of the fused true-class probability, mean simulated time of the move that reached it):

| View | Normal | Low Light | Partial Occlusion | Mean move time |
| --- | --- | --- | --- | --- |
| CLOSER | -0.03 | -0.04 | +0.02 | 1.6 s |
| TOP | -0.08 | -0.13 | +0.01 | 2.0 s |
| BACK | -0.04 | -0.06 | +0.04 | 2.5 s |
| RIGHT | -0.04 | -0.09 | +0.02 | 2.6 s |
| LEFT | +0.04 | +0.02 | +0.06 | 4.1 s |

- In Normal and Low Light an additional view lowers the fused true-class probability on average, for every view except LEFT.
  FRONT is usually the most confident view, and mean fusion averages it with less confident ones.
- Entropy rose after 66 % of acquired views. Entropy reduction is not evidence of a better answer and entropy increase is
  not evidence of a worse one: in Partial Occlusion 72 moves raised the true-class probability while entropy also rose.
- These are post-action observations. They say what the move did, not what the robot could have known before it, and not
  what another move would have done.

## 6. Stopping

`stop_diagnostics.csv`, `stop_summary.csv`, `learned_stop_vs_frozen_entropy_threshold.csv`,
`r3_signals_on_full_bc_learned_stops.csv`, `stop_risk_signals.csv`, `calibration_on_robot_images.csv`.

How completed episodes of the four multi-view methods ended (observed):

| Ended by | Episodes | Wrong |
| --- | --- | --- |
| Automatic confidence stop (entropy <= 0.70 after >= 2 views) | 225 | 0 |
| View budget (4 views) | 195 | 3 |
| Learned STOP (Full BC only) | 126 | 8 |

**Full BC learned STOP (observed).**

| Views at STOP | Stops | Wrong | Entropy below 0.70 | Wrong among those | Entropy at or above 0.70 | Wrong among those |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 82 | 3 | 57 | 0 | 25 | 3 |
| 2 | 29 | 1 | 0 | 0 | 29 | 1 |
| 3 | 15 | 4 | 0 | 0 | 15 | 4 |
| All | 126 | 8 | 57 | 0 | 69 | 8 |

The 8 wrong stops: Normal 3 (one laptop after FRONT, BACK; one mug twice after FRONT, BACK, RIGHT); Partial Occlusion 5
(two laptops, three times after FRONT alone; the same mug twice after three views). In the three single-view cases there
was nothing to disagree with; in the five others the single-view predictions disagreed.

R3's frozen signals applied to these 126 stops (observed; the values were selected in R3 for PPO, not for BC):

| Signal | Stops it accepts | Wrong among accepted | Stops it refuses | Wrong among refused | Correct among refused |
| --- | --- | --- | --- | --- | --- |
| Margin >= 0.25 | 93 | 0 | 33 | 8 | 25 |
| Entropy <= 1.0 | 81 | 2 | 45 | 6 | 39 |
| Entropy <= 1.2 and all views agree | 86 | 2 | 40 | 6 | 34 |
| Entropy <= 0.70 (the frozen automatic signal) | 57 | 0 | 69 | 8 | 61 |

The margin signal separates all 8 wrong stops at the price of refusing 25 correct ones. What would have happened after a
refusal was not observed: the next view was never captured. This is a transfer check on 8 cases from three objects, not a
selected threshold and not a result.

**PPO-BC-NoSTOP (observed).** 64 confidence stops, none wrong. 69 episodes used all four views; 68 were correct, with a mean
final entropy of 1.14, far above the stop threshold. In 50 of the 69 the single-view predictions disagreed. Averaged over
scheduled episodes it spent 4.1 to 5.5 s per episode on moves that started from a correct prediction.

**Why multi-view episodes rarely reach the stop threshold (observed).** After one view the fused entropy is below 0.70 in 62 %
of episodes; after two or more views in 26 % of observations. The final fused belief of the multi-view methods is correct
in 97.8 % of completed episodes with a mean confidence of 0.74 (ECE 0.24): it is under-confident on the robot images.
Single views are under-confident too (accuracy 0.84, confidence 0.74).

**Stop asymmetry.** Full BC may stop after one view; PPO-BC-NoSTOP cannot stop on its own, and the shared automatic stop
starts after two views. The cost difference between them (2.9 to 4.7 s per episode, intervals exclude zero in every
condition) is therefore confounded with stopping permission, view choice and training method. No share of it is
attributed to stopping permission here; that needs a controlled run.

**Risk signals (observed, descriptive).** For the final predictions of the four multi-view methods (546, 11 wrong), margin
ranks wrong predictions below correct ones with AUROC 0.96, confidence 0.94, negative entropy 0.85. No threshold was
tuned on these examples.

## 7. Robot motion time and feasibility

`motion_cost_analysis.csv`, `transition_cost_matrix.csv`, `failed_moves.csv`.

- **Observed.** 910 attempted moves: 880 executed and passed every check, 29 rejected because the target view has no
  collision-free configuration, 1 planner failure. No unsafe execution, 0 contacts.
- **Observed.** Executed moves take 0.72 to 5.21 s (median 2.58 s). 503 are direct joint-space moves, 377 are RRT-Connect detours.
- **Observed.** From FRONT: CLOSER 0.97 s, TOP 1.96 s, BACK 2.60 s (always a detour), RIGHT 2.64 s, LEFT 4.57 s (always a detour).
  Cost is not proportional to camera travel: LEFT and RIGHT are symmetric in camera distance and differ by 1.9 s.

| Failure | Count | Object | Kind |
| --- | --- | --- | --- |
| FRONT to CLOSER | 26 | bowl `...1aea27` | unreachable endpoint: 37 kinematic solutions, none keeps the 0.020 m world margin (best 0.0199 m) |
| RIGHT to CLOSER | 3 | bowl `...1aea27` | same unreachable endpoint |
| CLOSER to BACK | 1 | bowl `...d9846c` | planner failure: the view is reachable, no path from the measured state (0.0188 m from the tabletop) |

The 29 endpoint failures were knowable before the move was requested: the scene's view check had already found CLOSER
infeasible. The single planner failure was not: reaching a view does not guarantee a path from the state the arm is
actually in. A feasibility mask has to use the certified check with unchanged margins; a masked action is not a
successful episode of the old policy.

## 8. Fusion on the visited views

`fusion_and_recovery.csv`, `fusion_summary.csv`. Fixed, observed view sequences with at least two views (468 sequences,
failed episodes included up to their last image). Only fusers that need per-view probabilities could be evaluated;
R1's `quality_*` and `evidential` need logits or embeddings that were not stored.

| Fusion | Correct of 468 | NLL | Wrong first view recovered (of 56) | Correct where mean is wrong | Wrong where mean is correct |
| --- | --- | --- | --- | --- | --- |
| Mean (stage 2) | 460 | 0.353 | 49 | | |
| Geometric mean | 461 | 0.265 | 50 | 1 | 0 |
| R1 `conf_log`, beta 4 | 459 | 0.163 | 49 | 2 | 3 |
| R1 `conf_lin`, beta 8 | 452 | 0.168 | 45 | 1 | 9 |
| Most confident view | 452 | 0.157 | 45 | 0 | 8 |
| Last view only | 399 | 0.495 | 41 | 4 | 65 |

- **Observed.** No rule is more accurate than the mean beyond one sequence. The confidence-weighted rules are much sharper
  (lower NLL) and slightly less accurate. In 177 sequences the single views disagree; the mean is correct in 169 of them.
- R1's beta values are the ones R1 selected on its Normal validation set; they were not chosen here. The R1 rules are
  re-implemented from the R1 formula, not imported.
- This is a fixed-trajectory comparison. In the loop a sharper belief would trigger the 0.70 stop earlier and would change
  the state the frozen policies read, so the trajectories would differ. No closed-loop effect is claimed, and no
  unseen-shift benefit of R1 is asserted from its Normal validation numbers.

## 9. Counterfactual views

`counterfactual_coverage.md`.

- The first decision (after FRONT) is the only matched state. For it, 517 candidate second views have an image from
  another episode of the same scene, 346 of them with a measured move from FRONT. 47 of 144 scenes have at most three of
  six views imaged.
- **Privileged.** In all 18 scenes with a wrong FRONT belief (Normal 3, Partial Occlusion 15) at least one imaged second
  view gives a correct fused belief; the median cheapest such move takes 1.10 s under occlusion.
- Render noise limits matching: the FRONT prediction differs between the five renders of a scene in 11 of 144 scenes.
- R4's Teacher and counterfactual scores could not be evaluated: they need all six views from the same state.
- A bounded six-view collection is proposed in `counterfactual_coverage.md`. It was not run.

## 10. Cost and reliability together

![Task success against motion cost](results/r2_phase3_stage3a/task_success_cost.png)

Per condition, 48 scheduled episodes per cell (observed). Cost is mean simulated motion time per scheduled episode.

| Method | Normal success | Normal cost | Low Light success | Low Light cost | Occlusion success | Occlusion cost |
| --- | --- | --- | --- | --- | --- | --- |
| FRONT only | 45 | 0.00 s | 47 | 0.00 s | 34 | 0.00 s |
| Full BC | 45 | 1.53 s | 48 | 0.39 s | 43 | 1.68 s |
| Fixed Sequence | 44 | 2.28 s | 44 | 2.39 s | 44 | 3.47 s |
| PPO-BC-NoSTOP | 43 | 4.45 s | 45 | 5.05 s | 44 | 6.21 s |
| Random | 46 | 4.55 s | 46 | 5.20 s | 43 | 6.18 s |

Median and 90th percentile (pooled over cells, see `cost_success_by_method_condition.csv` for each): Full BC median 0 to
2.3 s and 90th percentile 2.0 to 3.9 s; PPO-BC-NoSTOP median 2.6 to 7.4 s and 90th percentile 11.0 s in every condition.
Cost of successful episodes only is within 0.6 s of the per-scheduled value for every cell.

Not dominated among the five tested methods (aggregation rule: each condition separately; a method is dominated if another
has at least its success and at most its cost, one of them strictly):

- Normal: FRONT only, Random.
- Low Light: FRONT only, Full BC.
- Partial Occlusion: FRONT only, Full BC, Fixed Sequence.

Reading:

- **Observed.** In Partial Occlusion FRONT only falls to 34/48; every multi-view method reaches 43 or 44. Full BC does so
  at 1.68 s, Fixed Sequence at 3.47 s, the other two above 6 s.
- **Observed.** Paired by scene, Full BC costs 2.9 s (Normal), 4.7 s (Low Light) and 4.5 s (Occlusion) less than
  PPO-BC-NoSTOP per episode; the intervals exclude zero. Its task-success difference to every other multi-view method has
  an interval that includes zero in every condition.
- With 12 objects one episode is 2.1 points. Differences of one to three episodes between multi-view methods are not a
  ranking, and the success intervals of all multi-view methods include 0.95.
- This is the empirical frontier of five policies. No statement about a minimum necessary cost follows, and no
  counterfactual action was evaluated in the loop.

## 11. Bottlenecks

| Bottleneck | Evidence | Status |
| --- | --- | --- |
| Moves made after the prediction is already correct | 790 of 880 moves, 90.5 % of motion time | confirmed as an observation; that it is avoidable is hypothesized (the robot did not know the prediction was correct) |
| Under-confident fused belief keeps episodes running to the budget | 195 budget ends, 192 correct, mean entropy 1.15; ECE 0.24 | descriptive |
| Learned STOP at low confidence | 8 of 8 wrong learned STOPs have entropy >= 0.70 and margin < 0.25 | descriptive; 8 cases, three objects |
| Unreachable requested view | 29 of 30 failed episodes | confirmed (logged reason) |
| Path from the current state | 1 of 30 failed episodes | confirmed, single case |
| Single-view recognition under occlusion | FRONT only 34/48; 15 scenes with a wrong FRONT belief | confirmed |
| Fusion rule | accuracy changes by at most 8 of 468 sequences | not a correctness bottleneck on the visited views; descriptive |
| View preference | a better second view exists among imaged views in 18 of 18 FRONT-wrong scenes | hypothesized (privileged, render noise, partial coverage) |
| Three hard objects | 19 of the 29 completed episodes with a wrong final prediction come from two mugs and one laptop | descriptive, see `recovery_by_object.csv` |

Interacting causes: the bowl failures hit only the methods that request CLOSER; the wrong learned STOPs hit only the
method that may stop after one view; both are properties of a method and of an object at once, and the data cannot separate them.

## 12. Stage 3B

`stage3b_joint_decision_spec.md` (**proposed**). One STOP/MOVE decision: stop when the calibrated risk of the current
answer is lower than the best move's time cost plus its predicted remaining risk, over feasible moves only. Candidates are
tested one at a time before any combination: B3 feasibility mask first (no training, removes 29 of 30 failures), then
stored logits and a six-view table, then the R3 gate for Full BC (B1) and R1 fusion offline (B2), then a view-benefit
predictor with robot time (B4), then the joint controller (B5). Every candidate has a matched control, a success
criterion and a gate. BC and PPO are not retrained unless B1 to B4 show that view choice is the limit.

## 13. Limits

- 12 objects, reused dev_test, one policy seed, one planner seed. Everything here is exploratory.
- All benefit measures are retrospective and use the true label for evaluation.
- Rendering is not bit-reproducible. A re-run changes probabilities by up to 0.107 and changed the trajectory of 3 of 25
  episodes; single-episode statements depend on it.
- Stage-2 Normal is T2-Table Normal. It is not compared with Phase 2.
- R1 `quality_*`, R3 risk rules and R4 policies could not be evaluated on robot data (missing logits, weights, checkpoints).
- Simulation seconds only. No real-robot time.

## 14. Files

| File | Content |
| --- | --- |
| `source_audit_and_compatibility.md`, `source_audit.json`, `reproduction_check.csv` | sources, hashes, reproduction, module matrix |
| `episode_outcomes.csv` | 720 episodes: status, labels, failure stage, cost |
| `observation_value.csv`, `observation_value_summary.csv` | 1,600 observations, per-view changes |
| `stop_diagnostics.csv`, `stop_summary.csv`, `stop_risk_signals.csv`, `learned_stop_vs_frozen_entropy_threshold.csv`, `r3_signals_on_full_bc_learned_stops.csv`, `calibration_on_robot_images.csv` | every decision, stops, signals |
| `motion_cost_analysis.csv`, `transition_cost_matrix.csv`, `failed_moves.csv`, `moves_from_correct_belief.csv` | 910 attempted moves |
| `fusion_and_recovery.csv`, `fusion_summary.csv` | fusion on visited views |
| `counterfactual_coverage.md`, `counterfactual_scene_coverage.csv`, `counterfactual_second_view.csv`, `counterfactual_second_view_summary.csv` | coverage and privileged second-view table |
| `cost_success_by_method_condition.csv`, `cost_success_pooled.csv`, `paired_method_differences.csv`, `task_success_cost.png` | cost and reliability |
| `failure_taxonomy.csv`, `failure_taxonomy_counts.csv`, `recovery_by_class.csv`, `recovery_by_object.csv` | failures and recovery strata |
| `stage3b_joint_decision_spec.md` | Stage 3B plan |
| `reproducibility/README.md` | commands, fingerprints, checks |
