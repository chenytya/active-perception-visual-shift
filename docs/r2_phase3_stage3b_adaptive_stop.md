# R2 Phase 3 stage 3B: endpoint feasibility mask and adaptive stopping

Closed-loop Panda episodes in the stage-2 scenes (T2-Table; Normal, Low Light, Partial Occlusion) with two changes
around the frozen view selectors: views that cannot be reached are removed from the choices, and the stopping
mechanism is varied. No model was trained. The recognizer, mean fusion, the six views, the four-view budget, the
Full BC and PPO-BC-NoSTOP checkpoints, the planner, the collision margins and the execution checks are unchanged.
The final test was not read.

Tables and figures: [`docs/results/r2_phase3_stage3b/`](results/r2_phase3_stage3b/README.md).

Every number below marked "evaluation" is from the 12 dev_test objects that stage 2 and stage 3A already used.
They are exploratory. Thresholds were selected on 18 other objects (policy_val).

## 1. Summary

| Question | Result (evaluation, 144 scenes per method, first run) |
| --- | --- |
| Does the feasibility mask remove the unreachable-view failures? | Yes. 0 motion failures in 1,728 episodes (and 0 in the repeat run). Stage 2 had 23 for the same two selectors. No episode ended for lack of a feasible view. |
| Does a margin gate reduce wrong learned STOPs of Full BC? | Yes, at a cost. Wrong accepted learned STOPs: 12 without gate, 2 with gate 0.25, 0 with gate 0.55. Task success 132, 141, 142 of 144. Motion time 1.20 s, 2.10 s, 3.15 s. |
| Does a margin stop reduce PPO-BC-NoSTOP's motion? | No. 5.70 s against 5.82 s with the entropy stop; the interval of the difference includes 0. |
| Does the risk-cost stop reduce PPO-BC-NoSTOP's motion? | Yes. 2.54 s against 5.82 s (56% less, interval 51% to 61%), 144 of 144 successful in both. |
| Is Fixed Sequence a strong baseline? | Yes. With the risk-cost stop: 143 of 144 at 1.86 s, the lowest motion time among methods above 0.98 task success. |
| Under one shared stop, which selector is most cost-efficient? | Fixed Sequence. Its task success is within one or two episodes of PPO-BC-NoSTOP and its motion time is lower under both shared rules. BC move-only is the most expensive under risk-cost. |
| Is the reliability reference met? | On evaluation every method except ungated Full BC meets it as a point estimate. On the development objects no method meets it. No claim of statistical confidence is made. |

Empirical Pareto front (evaluation, pooled): Full BC with its original stop (0.917, 1.20 s), Fixed Sequence with
risk-cost (0.993, 1.86 s), PPO-BC-NoSTOP with risk-cost (1.000, 2.54 s). The last two differ by one episode in 144.

## 2. What was implemented

| File | Change |
| --- | --- |
| `integration/adaptive_stop.py` | New. `feasibility_mask`, `StopConfig`, the decision functions, the closed-loop worker, the replay of logged rollouts |
| `policy/stop_rules.py`, `tests/test_stop_rules.py` | Copied unchanged from `origin/feature/r3-stop-diagnostics` (signals, risk model, R3 rules). The R3 branch was not merged |
| `configs/r2_phase3_stage3b_r3_risk_model.json` | R3's risk model file, byte-identical (SHA-256 `eb14ccd8...`, the value in R3's `selection_frozen.json`) |
| `configs/r2_phase3_stage3b_adaptive_stop.yaml` | Grids, data roles, selection rule, screening rule, reliability reference, tolerances |
| `scripts/r2_phase3_stage3b_adaptive_stop.py` | Driver: worker, closed-loop episodes, selection |
| `scripts/r2_phase3_stage3b_analysis.py` | Tables and figures |
| `tests/test_r2_phase3_stage3b.py` | 30 tests |

No existing file was modified. A test checks that the planner, collision model, robot interface, scene and
configuration files still have the SHA-256 recorded by the stage-2 run. The stage-2 scene fingerprint recorded by
every stage-3B run equals the stage-2 one (`b2cb8b7f...`).

### 2.1 Feasibility mask

Before every decision the driver takes the protocol's legal actions (unvisited views, budget left) and removes the
views that have no certified collision-free configuration in the scene (`ShiftRobotViewEnvironment.q_views`, the
stage-2 IK and collision check). The selector is called with that mask.

| Selector | With a masked view |
| --- | --- |
| Random | samples among the remaining feasible views |
| Fixed Sequence | takes the next feasible view of its order (CLOSER, TOP, BACK, LEFT, RIGHT) |
| Full BC, PPO-BC-NoSTOP | the checkpoint's own masked argmax; the view is never offered |

- A masked view is never requested, so it uses no observation and produces no image.
- STOP stays as the protocol set it.
- The move itself goes through the unmodified `move_to`: planning, dense re-check, execution, contact and pose checks. A failure there ends the episode as a motion failure.
- If no feasible unvisited view is left before the budget, the episode ends with `no_feasible_view` and does not count as a success.

### 2.2 Stopping mechanisms

| Mechanism | Rule |
| --- | --- |
| Entropy stop (frozen) | fused entropy <= 0.70 after at least 2 views |
| Margin gate (E1) | Full BC's learned STOP is accepted only if top-1 minus top-2 fused probability >= gate; otherwise STOP is masked for this decision and the best feasible view is taken. The entropy stop stays |
| Margin stop (E2) | stop when the margin >= threshold after at least 2 views; replaces the entropy stop |
| Risk-cost stop (E3, E4) | stop when R3 risk <= rate x planned duration of the proposed next move, after at least 2 views; replaces the entropy stop |
| BC move-only | the Full BC checkpoint with its learned STOP masked; an external rule stops it |

The risk-cost rule is R3's `StopRule("risk_cost")` (`risk <= threshold x cost_weight x cost`) with cost weight 1
and the cost in seconds. The planned duration comes from the planner before the move (same planner call as the
executed move; in the smoke test the two differed by at most 0.00001 s). The measured execution time is not used.
If the planner finds no path the rule does not stop, and the move is attempted and fails under the unchanged protocol.

R3's risk model was available locally and is used unchanged. It was fitted in R3 on the 72 training objects
(free-camera renders). Nothing was fitted on robot data in this stage.

## 3. Data roles and protocol

| Role | Objects | Use |
| --- | --- | --- |
| Risk model fit | 72 train (R3, no robot image) | done in R3 |
| Selection | 18 policy_val, starts 0 to 3, three conditions: 216 scenes | every threshold of this stage |
| Exploratory evaluation | 12 dev_test, starts 0 to 3, three conditions: 144 scenes | reported results |
| Final test | not read | |

Steps, in order:

1. Unit tests (30).
2. Smoke test: 2 development objects, 2 conditions, 11 methods, 44 episodes. No motion failure.
3. Development rollouts: one move-only rollout to the budget per selector and scene, 648 episodes.
4. Selection by replay (section 4), then `selected_stop_config.json` frozen.
5. Evaluation: 12 methods x 144 scenes = 1,728 episodes. All methods of a scene run back to back in one session.
6. Repeat: the same 1,728 episodes a second time.
7. Development closed-loop check: the 12 methods on development start 0, 648 episodes.

The grids, the selection rule, the screening rule, the reference and the comparison tolerances were written in the
configuration file before step 3. Two things were changed after that and are stated here:

- The repeat schedule was extended from start 0 to all starts after the smoke test (before step 3), because two renders of the same view moved a fused probability by more than 0.1.
- One method was added after step 4 and before step 5 (section 4.3).

Replay: every mechanism here only decides when to stop. Its episode is therefore a prefix of the move-only rollout
of the same selector (same images, same moves). The thresholds were evaluated on the logged rollouts with the same
decision function the closed-loop worker uses; a test checks that both end at the same step for all mechanisms.

## 4. Development results and selection

### 4.1 Selection rule (fixed in advance)

Admissible: Normal task success >= 0.95, and Low Light and Partial Occlusion each at most 0.05 below Normal.
Among admissible values the lowest motion time is selected. If none is admissible, the highest pooled task success
(ties: lower motion time, then the more conservative value).

No value of any family was admissible. The development objects are harder than the evaluation objects: the best
pooled task success of any method is 0.90. The fallback therefore selected every parameter.

| Family | Selected | Development task success | Motion time | Matched control |
| --- | --- | --- | --- | --- |
| E1 margin gate (Full BC) | 0.55 | 174/216 (0.806) | 3.83 s | 158/216 (0.731), 1.17 s |
| E1 reference gate from R3 | 0.25 (fixed) | 168/216 (0.778) | 2.24 s | same |
| E2 margin stop (PPO-BC-NoSTOP) | 0.65 | 194/216 (0.898) | 5.81 s | 194/216 (0.898), 6.11 s |
| E3 risk-cost rate (PPO-BC-NoSTOP) | 0.10 per s | 195/216 (0.903) | 3.06 s | same |
| E4 Fixed Sequence, E3's rate | 0.10 per s | 193/216 (0.894) | 2.42 s | 195/216 (0.903), 3.82 s |
| Ablation: margin stop from view 1 | 0.75 | 194/216 (0.898) | 4.92 s | PPO control |

Full grids: `development_selection.csv`. Two patterns in them:

- Margin stop: task success rises from 0.838 (threshold 0.10, 2.01 s) to 0.898 (0.65, 5.81 s). It reaches the entropy stop's success only at about the entropy stop's cost.
- Risk-cost: task success is 0.894 to 0.903 for every rate from 0.005 to 0.10 while motion time falls from 7.67 s to 3.06 s; at 0.15 it drops to 0.856.

### 4.2 Shared stop (fixed rule)

Each candidate rule was applied unchanged to BC move-only, PPO-BC-NoSTOP and Fixed Sequence.

| Shared rule | BC move-only | PPO-BC-NoSTOP | Fixed Sequence | Mean success | Mean time |
| --- | --- | --- | --- | --- | --- |
| entropy <= 0.70 | 0.806, 5.57 s | 0.898, 6.11 s | 0.903, 3.82 s | 0.8688 | 5.17 s |
| margin >= 0.65 | 0.806, 5.33 s | 0.898, 5.81 s | 0.903, 3.71 s | 0.8688 | 4.95 s |
| risk-cost 0.10 per s | 0.806, 4.30 s | 0.903, 3.06 s | 0.894, 2.42 s | 0.8673 | 3.26 s |

No rule was admissible for all three selectors, so the fallback (highest mean task success, then lower time)
selected the **margin stop at 0.65** as the shared rule.

### 4.3 Addition after the development replay

The risk-cost rule lost the fallback by one episode in 648 and needs a third less motion. Because of that, BC
move-only with risk-cost was added to the evaluation, so that the three selectors can also be compared under
risk-cost (PPO-BC-NoSTOP and Fixed Sequence with risk-cost are E3 and E4). This is a secondary comparison, decided
on development data only, before any evaluation scene was run. The margin stop remains the pre-specified shared rule.

### 4.4 Screening

Rule: a candidate is evaluated if on development its task success is not more than 0.02 below its control and it is
either at least 5% cheaper or at least 0.02 more successful. All candidates passed. Controls, the shared-stop
methods and the R3 reference gate were scheduled regardless (declared in advance).

### 4.5 Closed-loop check of the replay (development, start 0, 54 scenes per method)

| Selector | Same task success as the replay | Same view sequence |
| --- | --- | --- |
| Fixed Sequence methods | 54 of 54 | 50 to 54 of 54 |
| PPO-BC-NoSTOP methods | 51 to 52 of 54 | 43 to 47 of 54 |
| Full BC methods | 47 to 52 of 54 | 43 to 52 of 54 |

Differences come from rendering: the closed-loop run renders new images, and decisions near a threshold or between
two close policy logits change. Mean motion time agrees within 7% for every method. Fixed Sequence is the most
stable because its view order does not depend on the image.

## 5. Evaluation results

144 scheduled episodes per method (48 per condition). Intervals are object-clustered 95% bootstrap intervals over
the 12 objects (2,000 samples). "Per success" is all executed motion time divided by the number of successful tasks.

### 5.1 All three conditions

| Method | Task success | Motion time per episode (s) | Per success (s) | Views | Repeat run |
| --- | --- | --- | --- | --- | --- |
| Control: Full BC | 132 (0.917) [0.854, 0.972] | 1.20 [0.67, 1.83] | 1.31 | 1.54 | 133, 1.25 s |
| Control: PPO-BC-NoSTOP, entropy stop | 144 (1.000) | 5.82 [4.17, 7.44] | 5.82 | 3.08 | 144, 5.60 s |
| Control: Fixed Sequence, entropy stop | 143 (0.993) [0.979, 1.000] | 3.01 [2.33, 3.71] | 3.03 | 2.85 | 143, 3.04 s |
| E1: Full BC, gate 0.55 | 142 (0.986) [0.958, 1.000] | 3.15 [1.93, 4.38] | 3.19 | 2.34 | 142, 3.20 s |
| E1: Full BC, gate 0.25 (R3 reference) | 141 (0.979) [0.958, 1.000] | 2.10 [1.25, 3.03] | 2.15 | 1.89 | 141, 2.02 s |
| E2: PPO-BC-NoSTOP, margin 0.65 | 144 (1.000) | 5.70 [4.02, 7.36] | 5.70 | 3.07 | 144, 5.71 s |
| E3: PPO-BC-NoSTOP, risk-cost | 144 (1.000) | 2.54 [1.91, 3.20] | 2.54 | 2.23 | 144, 2.56 s |
| E4: Fixed Sequence, risk-cost | 143 (0.993) [0.979, 1.000] | 1.86 [1.45, 2.33] | 1.87 | 2.38 | 143, 1.94 s |
| Ablation: PPO-BC-NoSTOP, margin 0.75 from view 1 | 143 (0.993) [0.979, 1.000] | 3.75 [2.09, 5.50] | 3.78 | 2.22 | 143, 3.80 s |
| Shared: BC move-only, margin 0.65 | 142 (0.986) [0.965, 1.000] | 5.04 [4.09, 6.02] | 5.11 | 3.01 | 141, 5.09 s |
| Shared: Fixed Sequence, margin 0.65 | 142 (0.986) [0.958, 1.000] | 3.18 [2.47, 3.89] | 3.23 | 2.93 | 143, 3.19 s |
| Secondary: BC move-only, risk-cost | 141 (0.979) [0.938, 1.000] | 3.83 [3.17, 4.47] | 3.91 | 2.58 | 142, 3.64 s |

An interval of [1.000, 1.000] means only that no failure was observed in these 144 episodes. It is not a bound on
the true rate.

Stage 2 (same selectors, no mask, earlier session, historical): Full BC 136 at 1.20 s; PPO-BC-NoSTOP 132 at
5.24 s with 11 motion failures; Fixed Sequence 132 at 2.71 s with 12 motion failures.

### 5.2 Per condition (task successes of 48, motion time)

| Method | Normal | Low Light | Partial Occlusion |
| --- | --- | --- | --- |
| Control: Full BC | 45, 1.62 s | 47, 0.42 s | 40, 1.56 s |
| Control: PPO-BC-NoSTOP, entropy | 48, 4.84 s | 48, 5.54 s | 48, 7.09 s |
| Control: Fixed Sequence, entropy | 47, 2.19 s | 48, 2.65 s | 48, 4.20 s |
| E1: gate 0.55 | 47, 3.18 s | 48, 1.67 s | 47, 4.59 s |
| E1: gate 0.25 | 47, 2.39 s | 48, 0.74 s | 46, 3.16 s |
| E2: PPO-BC-NoSTOP, margin | 48, 5.12 s | 48, 5.09 s | 48, 6.90 s |
| E3: PPO-BC-NoSTOP, risk-cost | 48, 2.58 s | 48, 2.28 s | 48, 2.75 s |
| E4: Fixed Sequence, risk-cost | 47, 1.84 s | 48, 1.66 s | 48, 2.08 s |
| Ablation: margin from view 1 | 47, 2.95 s | 48, 2.84 s | 48, 5.47 s |
| Shared: BC move-only, margin | 47, 4.22 s | 48, 5.29 s | 47, 5.61 s |
| Shared: Fixed Sequence, margin | 46, 2.68 s | 48, 2.68 s | 48, 4.18 s |
| Secondary: BC move-only, risk-cost | 46, 3.53 s | 48, 3.98 s | 47, 3.97 s |

The risk-cost methods have nearly the same motion time in the three conditions. The entropy and margin stops need
33% to 92% more motion under Partial Occlusion than under Normal.

### 5.3 Candidates against their matched controls (same scenes, same session)

| Candidate | Control | Task success difference | Success gained / lost | Motion time difference |
| --- | --- | --- | --- | --- |
| E1 gate 0.55 | Full BC | +0.069 [+0.021, +0.118] | 10 / 0 | +162% [+77%, +367%] |
| E1 gate 0.25 | Full BC | +0.062 [+0.021, +0.111] | 9 / 0 | +75% [+26%, +170%] |
| E2 margin stop | PPO, entropy | 0 | 0 / 0 | -2% [-8%, +5%] |
| E3 risk-cost | PPO, entropy | 0 | 0 / 0 | -56% [-61%, -51%] |
| E4 risk-cost | Fixed, entropy | 0 | 1 / 1 | -38% [-48%, -27%] |
| Ablation, margin from view 1 | PPO, entropy | -0.007 [-0.021, 0] | 0 / 1 | -36% [-56%, -18%] |

Read with the tolerances fixed in advance (a task-success difference up to 0.02 is not called a difference; a cost
difference is stated only if its interval excludes 0):

- E1, both gates: higher task success and higher cost than ungated Full BC. Both intervals exclude 0.
- E2: no difference in success or cost.
- E3 and E4: no difference in success, lower cost.
- Ablation: no difference in success, lower cost than the entropy stop. Its cost is above E3's (3.75 s against 2.54 s) and its interval is wide.

## 6. Feasibility mask

| | Development | Evaluation |
| --- | --- | --- |
| Scenes with an unreachable view | 0 of 216 | 12 of 144 (one bowl, CLOSER, all starts and conditions) |
| Motion failures | 0 of 648 rollouts, 0 of 648 closed-loop | 0 of 1,728, and 0 of 1,728 in the repeat |
| `no_feasible_view` terminations | 0 | 0 |

Decisions in the evaluation where the mask changed the selector's choice:

| Method | Decisions | A view was masked | Choice changed |
| --- | --- | --- | --- |
| Fixed Sequence, entropy stop | 267 | 21 | 21 |
| PPO-BC-NoSTOP, entropy stop | 299 | 23 | 15 |
| Full BC (all variants) | 201 to 347 | 18 to 28 | 0 |

- Fixed Sequence would have requested CLOSER in every one of those decisions; it went to TOP instead.
- Full BC never preferred CLOSER for that bowl, with or without its learned STOP.
- The planner margins logged in every scene are the stage-2 ones (0.020 m world, 0.005 m self).

Controls with the mask against stage 2 without it (historical: other session, other renders, same scenes):

| Selector | Stage 2 | With mask | Gained / lost |
| --- | --- | --- | --- |
| PPO-BC-NoSTOP, entropy | 132 (11 motion failures) | 144 | 12 / 0 |
| Fixed Sequence, entropy | 132 (12 motion failures) | 143 | 12 / 1 |
| Full BC | 136 | 132 | 0 / 4 |

The 23 stage-2 failures of the two selectors did not happen again, and in the 12 bowl scenes the alternative view
led to a correct result. Motion time rose by 11% for both (the alternative views are executed; a failed request
cost nothing). The Full BC difference (136 against 132) is not an effect of the mask, which changed none of its
decisions. It shows how much a result of this size moves between sessions; the repeat run gave 133.

The planner failure seen once in stage 2 (a certified endpoint without a path) did not occur. An endpoint mask
does not cover that case.

## 7. Stopping diagnostics (evaluation)

### 7.1 Full BC and the margin gate

| | No gate | Gate 0.25 | Gate 0.55 |
| --- | --- | --- | --- |
| Accepted learned STOPs | 123 | 105 | 70 |
| of them wrong | 12 (Normal 3, Low Light 1, Partial Occlusion 8) | 2 | 0 |
| Episodes with a refused learned STOP | 0 | 30 | 56 |
| Refused while the belief was wrong | | 11, of them 9 ended successful | 11, of them 9 ended successful |
| Refused while the belief was right | | 19, all 19 ended successful | 45, all 45 ended successful |
| Views after the refusal (mean) | | 1.63 | 2.05 |
| Motion time after the refusal (mean) | | 4.16 s | 4.98 s |
| Episodes that reached the budget | 0 | 17 (1 wrong) | 52 (2 wrong) |

- Stage 3A's observation holds in closed loop: every wrong learned STOP of ungated Full BC had a low margin, and refusing the STOP led to a correct result in 9 of 11 cases.
- No correct belief was lost after a refusal.
- Most refusals (19 of 30, 45 of 56) hit a belief that was already right. That is where the added motion goes.
- On the development objects the gate helped less: 0.731 to 0.778 (gate 0.25) and 0.806 (gate 0.55). There Full BC with any gate stays below Fixed Sequence and PPO-BC-NoSTOP.

### 7.2 External stops

| Method | External stops | Wrong | Budget stops | Wrong |
| --- | --- | --- | --- | --- |
| PPO, entropy | 70 | 0 | 74 | 0 |
| PPO, margin 0.65 | 70 | 0 | 74 | 0 |
| PPO, risk-cost | 137 | 0 | 7 | 0 |
| Fixed, entropy | 84 | 0 | 60 | 1 |
| Fixed, risk-cost | 131 | 0 | 13 | 1 |
| PPO, margin 0.75 from view 1 | 88 | 0 | 56 | 1 |
| BC move-only, margin 0.65 | 73 | 0 | 71 | 2 |
| BC move-only, risk-cost | 119 | 0 | 25 | 3 |

- No external stop of any rule ended on a wrong prediction in the evaluation. Every wrong final prediction of these methods is an episode that ran to the budget.
- With the entropy or margin stop, about half of the episodes run to the four-view budget. With risk-cost, 5% to 17% do.
- Recognition recovery (FRONT prediction wrong, episode ends successful): PPO with risk-cost 16 of 16, Fixed with risk-cost 18 of 19, Full BC without gate 7 of 17.

### 7.3 Why the margin stop does not save motion

At the selected threshold (0.65) the margin stop fires in the same number of episodes as the entropy stop (70 of
144). Development shows the same: the margin stop reaches the entropy stop's task success only near its cost.
On these fused beliefs entropy and margin carry nearly the same information; changing one for the other does not
move the trade-off.

### 7.4 Risk estimate

| States | Error rate | Mean risk | AUROC | ECE | AUROC of 1 - confidence |
| --- | --- | --- | --- | --- | --- |
| Development rollouts (2,592) | 0.197 | 0.221 | 0.872 | 0.045 | 0.837 |
| Evaluation (4,336) | 0.079 | 0.195 | 0.888 | 0.115 | 0.849 |

- The R3 model ranks wrong states well on robot images in all three conditions (AUROC 0.83 to 0.92 by condition), although it was fitted on free-camera renders.
- On the development objects it is close to calibrated. On the evaluation objects it over-estimates the risk by a factor of about 2.5 (those objects are easier). Over-estimation makes the rule stop later, not earlier.
- The rule works here because it compares the risk with the price of the proposed move. A long move is more readily skipped than a short one.

## 8. Selectors under a shared stop

Pre-specified shared rule: margin >= 0.65 after two views. Secondary: risk-cost 0.10 per s (section 4.3).

| Selector | Margin stop | Risk-cost stop |
| --- | --- | --- |
| BC move-only | 142, 5.04 s | 141, 3.83 s |
| PPO-BC-NoSTOP | 144, 5.70 s | 144, 2.54 s |
| Fixed Sequence | 142, 3.18 s | 143, 1.86 s |

Paired differences (same scenes):

| Comparison | Rule | Task success difference | Motion time difference |
| --- | --- | --- | --- |
| PPO-BC-NoSTOP against Fixed Sequence | margin | +0.014 [0, +0.042] | +79% [+44%, +114%] |
| BC move-only against Fixed Sequence | margin | 0 [-0.021, +0.021] | +59% [+27%, +102%] |
| PPO-BC-NoSTOP against BC move-only | margin | +0.014 [0, +0.035] | +13% [-16%, +43%] |
| PPO-BC-NoSTOP against Fixed Sequence | risk-cost | +0.007 [0, +0.021] | +37% [+22%, +52%] |
| BC move-only against Fixed Sequence | risk-cost | -0.014 [-0.042, 0] | +106% [+66%, +167%] |
| PPO-BC-NoSTOP against BC move-only | risk-cost | +0.021 [0, +0.062] | -34% [-48%, -20%] |

- Under both rules the three selectors are within the 0.02 tolerance in task success (one to three episodes of 144).
- Fixed Sequence needs less motion than both learned selectors under both rules; the intervals exclude 0.
- Development agrees on the order of cost (Fixed Sequence lowest under both rules) and shows BC move-only about 0.09 lower in task success than the other two.
- First moves in the evaluation (all methods of a selector): Fixed Sequence goes to CLOSER (0.98 s) in 396 of 432 and to TOP (2.16 s) when CLOSER is unreachable. PPO-BC-NoSTOP goes to CLOSER (0.95 s) in 255 of 493 and to RIGHT or LEFT (2.6 s, 4.5 s) in 205. Full BC goes to BACK (2.6 s) in 343 of 503 and never to CLOSER first.

These differences are not differences between learning algorithms alone. The policies differ in training
objective (the PPO reward and the BC teacher used normalized camera travel, not robot time) and Full BC was
trained with a STOP action that is masked here.

## 9. Stability

| Check | Result |
| --- | --- |
| Repeat run against first run, task success (144 scenes per method) | identical counts for 8 of 12 methods; the others differ by 1 episode |
| Repeat run, scenes with the same outcome | 141 to 144 of 144 per method |
| Repeat run, scenes with the same view sequence | 109 to 138 of 144 per method |
| Repeat run, motion time | within 5% of the first run for every method |
| Order of the methods by motion time | the same in both runs except three neighbouring pairs that are within 0.25 s of each other |

Individual episodes are not reproducible (up to a quarter of the view sequences change between two runs for the
image-dependent selectors). The aggregates are.

A scheduling error was made during the repeat: two processes were started for the same condition. Both were
stopped, the partly written folder was set aside (`outputs/r2_phase3_stage3b/repeat_discarded_duplicate_processes`,
not used anywhere) and the repeat was run again from the start.

## 10. Reliability reference

Reference (proposed in stage 3A after the stage-2 results, prospective here): Normal task success >= 0.95; each
shift at most 0.05 below Normal.

| | Meets the reference as a point estimate |
| --- | --- |
| Evaluation, first run | every method except ungated Full BC (Normal 0.938, Partial Occlusion 0.833) |
| Development replay | no method (best Normal value 0.944) |

With 12 objects the lower interval ends of most methods in Normal are near 0.94. No method is claimed to satisfy
the reference with statistical confidence. The two object sets disagree about the absolute level, and the
evaluation objects have been reused across stages 2, 3A and 3B.

## 11. Failure analysis

| Kind | Count (evaluation, first run) |
| --- | --- |
| Motion failures | 0 |
| Wrong accepted learned STOP | 12 (ungated Full BC), 2 (gate 0.25), 0 (gate 0.55) |
| Wrong external stop | 0 for every rule |
| Wrong at the four-view budget | 0 to 3 per method |
| No feasible view | 0 |

Of the 14 wrong-at-budget episodes over all methods, 13 are one mug (11 in Normal, 2 in Partial Occlusion) and 1
is a laptop in Partial Occlusion. Four views did not resolve them.

## 12. Limitations

- 12 evaluation objects, reused from stages 2 and 3A; 18 development objects. One policy seed.
- Task success of the best methods is at or near 144 of 144. Differences between them (0 to 3 episodes) cannot be resolved. Only cost differences are resolved.
- The development and evaluation objects differ in difficulty (0.90 against 1.00 for the same method). The absolute level on new objects is unknown.
- Every parameter was selected by the fallback of the selection rule, because no value met the reference on development.
- BC move-only with risk-cost was added after the development replay (section 4.3).
- The risk model was fitted in R3 on non-robot renders and is over-conservative on the evaluation objects. It was not recalibrated.
- Only one evaluation object has an unreachable view, so the mask was exercised in 12 of 144 scenes. No development scene exercised it on the robot.
- The risk-cost rate (0.10 per s) is tied to this robot's speed limits and this layout.
- Rendering is not bit-reproducible; single episodes change between runs (section 9).
- Motion time is simulated execution time. Planning and inference wall time are logged separately in `episode_results.csv` and are not added to it.
- Thresholds were selected by replay of logged rollouts. The closed-loop check agrees in aggregate, not episode by episode.

## 13. Recommendation for Stage 3C

| Finding of this stage | Evidence | Recommended next step |
| --- | --- | --- |
| The risk-cost stop cuts motion by 38% to 56% with no measurable loss of task success | sections 5.3, 7.2 | Keep the existing policies and the frozen stop configuration; move toward a final evaluation with a protocol fixed in advance |
| Fixed Sequence matches the learned selectors in task success and needs less motion under both shared rules | section 8 | Keep Fixed Sequence with risk-cost as a primary candidate. The case for learned view selection is not made by these results |
| Full BC starts with BACK (2.6 s) in two thirds of its episodes and PPO-BC-NoSTOP with a lateral view (2.6 to 4.5 s) in 42%, where CLOSER costs about 1 s | section 8 | If learned selection is pursued: a robot-time-aware PPO reward or BC teacher. Lower priority than the final evaluation |
| The risk estimate ranks errors well but is over-conservative on one object set | section 7.4 | Optional: recalibrate on robot development data (R1 calibration). Not required for the rule to work |
| Development and evaluation objects disagree on the reliability level | section 10 | Before any final-test run: decide the primary method, the reliability target and the number of objects in writing. A larger independent development set would show which level is typical |

Suggested primary candidates for a final evaluation, with the mask: Fixed Sequence with risk-cost, PPO-BC-NoSTOP
with risk-cost, and Full BC with gate 0.25 as the low-cost option. Stage 3C was not started.

## 14. Verification status

| Item | Status |
| --- | --- |
| Unit tests of this stage | 30 passed (`tests/test_r2_phase3_stage3b.py`), plus R3's 7 (`tests/test_stop_rules.py`) |
| Full test suite | 636 passed, 1 skipped |
| Run errors in any stage | 0 |
| Episodes with the fingerprint of their stage | 648, 648, 1,728, 1,728 of the same |
| Stage-2 scene and safety code | fingerprint equal to the stage-2 run (`b2cb8b7f...`) |
| Frozen models | SHA-256 checked by the worker at start (recognizer `a5c10115...`, `bc_full` `0bc9fd5c...`, `ppo_bc_nostop` `7a410f99...`) |
| Final test | not read |

The driver script changed once between the development rollouts and the later stages (the addition of section
4.3, inside the selection code). `provenance.json` records both file hashes.
