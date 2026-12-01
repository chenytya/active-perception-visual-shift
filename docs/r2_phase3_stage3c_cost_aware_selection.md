# R2 Phase 3, stage 3C: cost-aware next-best-view selection

**Question.** Stage 3B showed that the endpoint feasibility mask and the external risk-cost STOP reduce robot
motion without retraining, and that Fixed Sequence is a strong baseline. This stage asks whether adding robot
motion time to the *choice of the next view* improves the BC and PPO selectors.

**Short answer.**

- Robot-time reranking of the frozen PPO selector reduces its motion time by 15% on dev_test (2.68 s to 2.29 s,
  interval −24% to −5%) with no loss of task success. On BC a useful weight was not selected and the effect is not
  distinguishable from zero.
- The PR #17 Robot-Cost BC is 8% cheaper than the original BC (interval −11% to −5%) at the same task success.
- The Robot-Cost PPO trained in this stage is cheaper offline, but under the risk-cost STOP on the robot it is not
  better than the original PPO on dev_test.
- No learned selector, with or without cost-awareness, is cheaper than Fixed Sequence. The cheapest-feasible-view
  baseline, which uses no learning at all, matches Fixed Sequence.
- Planning every candidate adds about 1.3 to 1.5 s of computation per episode, more than the 0.1 to 0.4 s of
  motion it saves.

Results, tables and figures: [`docs/results/r2_phase3_stage3c/`](results/r2_phase3_stage3c/README.md).
dev_test (12 objects) has been used since stage 2; the evaluation is exploratory. The final test was not read.

## 1. What was kept fixed

Methodology v3 recognizer (ResNet18), mean probability fusion, the six views, the four-view budget including
FRONT, the stage-3B endpoint feasibility mask, the T2-Table scenes, the three conditions, the dataset splits, the
planner, collision margins, joint limits and execution checks, the R3 risk model and the stage-3B STOP:

    STOP if risk <= 0.10 /s x planned seconds of the selected move, from the second view on.

Every selector is move-only: a BC checkpoint's learned STOP is masked; PPO-BC-NoSTOP has no STOP. Order of a
decision: feasibility mask, selector (with reranking if any), planned duration of the selected move, STOP rule.
A failed plan or move ends the episode as a motion failure, as in stage 3B; no other view is tried. Task success
is a correct final class without motion failure and without an unresolved termination. An episode that reaches
the budget is scored by its final class.

No stage-2, 3A or 3B file was changed (a unit test compares the hashes of the stage-3B decision code with the
stage-3B provenance record).

## 2. Methods

| ID | Selector | Status |
| --- | --- | --- |
| C0 | Fixed Sequence | run |
| C1 | Original BC, move-only | run |
| C2 | Original BC + reranking | run with weight 0.05 /s (selected on development) |
| C3 | Robot-Cost BC, move-only (PR #17) | run (checkpoint reused, section 4) |
| C4 | Original PPO-BC-NoSTOP | run |
| C5 | Original PPO + reranking | run with weight 1.0 /s (selected on development) |
| C6 | Robot-Cost PPO-NoSTOP | trained and run (the gate opened, section 6) |
| C7 | Cheapest feasible view | run (promoted on the pilot) |

**Reranking** (`integration/cost_aware_selection.py`). Among the feasible unvisited views,

    score(a) = logit(a) − λ_move × T_rank(a),    selected view = argmax score.

The logits are the frozen checkpoint's; no network is trained. A logit is a preference of the policy, not a
calibrated prediction of recognition gain, so the score is a heuristic. With λ_move = 0 the worker calls the
stage-3B worker and nothing else: a unit test runs both on the same observations and masks and compares every
decision, and in every closed-loop decision with a positive weight the worker checks that its zero-penalty
choice equals the frozen selector's.

**Two cost quantities.**

- `T_rank`: the planned duration of the move to each candidate, planned online from the measured joint state
  with the unchanged planner and time parameterization. Nothing is fitted, so there is no fit data to audit.
- `T_planned` (STOP rule): the same plan of the selected view. The move that is then executed is planned again
  by the unchanged robot interface; the two durations differ by at most 2.8e-4 s over all stages.
- Missing estimate: if any candidate has no valid plan, the decision falls back to the frozen selector's choice
  and the fallback is counted; no duration is invented. This never happened: 27,039 candidate plans, 0 failures,
  0 fallbacks.

**C7** takes the candidate with the smallest `T_rank` (ties: first in the shared action order).

## 3. Data roles and schedule

Fixed in `configs/r2_phase3_stage3c_cost_aware_selection.yaml` before the pilot.

| Role | Objects | Use |
| --- | --- | --- |
| train | 12 of 72 (2 per class) | Planned-duration matrix (planning only, no image). PPO training uses the v3 training bank (72 objects) |
| policy_val | 18 | Every weight, screening decision, the training gate, PPO checkpoint selection |
| dev_test | 12 | Evaluation only, after the manifest was frozen. Exploratory |
| final_test | — | Not read |

| Stage | Scenes per method | Methods | Episodes |
| --- | --- | --- | --- |
| Pilot (policy_val, starts 0-1) | 108 | 15: C0, C1, C3, C4, C7, five weights each for BC and PPO | 1620 |
| Extension (policy_val, starts 2-3) | 108 | 9: controls, C3, C7, two surviving weights per selector | 972 |
| C6 on development (starts 0-3) | 216 | 1 | 216 |
| Evaluation (dev_test, starts 0-3) | 144 | 8 | 1152 |
| Repeat (dev_test, starts 0-1) | 72 | 8 | 576 |

Total 4536 closed-loop episodes plus a 28-episode smoke test and a planning-only pass over 36 training scenes.
No run was discarded, no run error occurred, and no stage was rerun. Weight grids (per second): BC 0.05, 0.10,
0.25, 0.50, 1.00; PPO 0.10, 0.25, 0.50, 1.00, 2.00. The PPO grid was shifted before the pilot because the gap
between its best and second logit (median 1.6 to 3.4 in the stage-3B development logs) is several times BC's
(median 0.5), while planned durations differ by 1 to 3.5 s between candidates.

Intervals are object-clustered 95% bootstrap intervals (2000 resamples). They describe 18 or 12 objects and are
wide.

## 4. Audit of the reused artifacts

**Robot-Cost BC (PR #17, `feature/r2-cost-rsi`)**, `checkpoint_audit.json`.

- Found locally: `outputs/r2_cost_rsi/candidates/round1_cost_model__robot_time/models/seed_11/best.pt`
  (SHA-256 `44801dcd…`). Seed 11 is the seed of the frozen BC and PPO checkpoints used on the robot.
- Retrained with PR #17's own script in a separate worktree: weights and normalization are bit-identical.
- Same architecture, variant, hidden size, 531-d belief state, action order, embedding normalization, training
  configuration and strict out-of-fold training feature bank as the original BC. Only the teacher differs
  (robot time, weight 0.01076, one-step).
- Cost-model provenance: the teacher used a 6 × 6 matrix of 30 transitions measured once in Isaac Sim on the R2
  phase-1 placement (`docs/results/r2/transitions_isaac.csv`). It was not fitted on any object, so it is not
  contaminated by evaluation objects. It was measured on another placement than T2-Table; against the planned
  durations of this stage it has Spearman 0.91 to 0.96 by stage and a mean absolute error of 0.18 s.
- PR #17's rounds were selected on policy_val, the same objects used for selection here. Its historical numbers
  come from another protocol (entropy stop, learned STOP, offline replay) and are not comparable with this stage.

**Training-object cost matrix** (`cost_matrix_training_objects.csv`). Mean planned seconds of the 30 directed
pairs over 12 training objects × 3 conditions, planning only. Against the planned durations of the moves
executed on development: Spearman 0.97, mean absolute error 0.06 s. It is used for the PPO reward only, never
for a robot decision.

**Planned against executed time.** Executed simulated time exceeds the planned duration by 0.24 to 0.27 s per
move on average (settling), with Spearman 0.91 to 0.97 between the two, by stage.

**Original PPO reward and termination** (`simulation/offline_ppo_environment.py`, `policy/train_ppo.py`).

- Reward: −0.02 × normalized Euclidean camera travel per move, plus 1 at termination if the fused class is
  correct. Discount 1.
- Training termination: the v3 entropy stop (≤ 0.70 after at least two views) or the four-view budget. The
  NoSTOP variant has its STOP action masked.
- Deployment in this stage ends an episode with the risk-cost STOP instead. This difference between training
  and deployment exists for C4 and C6 alike and was not changed.

## 5. Development results (policy_val)

**Pilot, 108 scenes per method** (`pilot_grid.csv`).

| Method | Task success | Motion time (s) | Passes screening | Extended |
| --- | --- | --- | --- | --- |
| C0 Fixed Sequence | 0.907 | 2.60 | control | yes |
| C7 Cheapest view | 0.898 | 2.60 | — | yes (within 2 points of C0) |
| C1 BC | 0.796 | 4.28 | control | yes |
| C2 BC + 0.05 | 0.833 | 4.31 | yes | yes |
| C2 BC + 0.10 | 0.787 | 4.14 | no | no |
| C2 BC + 0.25 | 0.787 | 4.06 | yes | no |
| C2 BC + 0.50 | 0.796 | 3.91 | yes | no |
| C2 BC + 1.00 | 0.806 | 3.53 | yes | yes |
| C3 Robot-Cost BC | 0.833 | 3.93 | — | yes |
| C4 PPO | 0.898 | 3.05 | control | yes |
| C5 PPO + 0.10 | 0.880 | 2.96 | no | no |
| C5 PPO + 0.25 | 0.861 | 2.73 | no | no |
| C5 PPO + 0.50 | 0.898 | 2.74 | yes | yes |
| C5 PPO + 1.00 | 0.889 | 2.62 | yes | yes |
| C5 PPO + 2.00 | 0.870 | 2.58 | no | no |

Relative screening: success at most 2 points below the control and either motion time at least 5% lower or
success at least 2 points higher. At most two weights per selector went on, ranked by the selection rule.

**All 216 development scenes** (`development_selection.csv`).

| Method | Task success | Motion time (s) [95%] | Normal / Low Light / Occlusion successes of 72 |
| --- | --- | --- | --- |
| C0 Fixed Sequence | 0.898 | 2.55 [1.95, 3.19] | 65 / 66 / 63 |
| C7 Cheapest view | 0.907 | 2.59 [2.07, 3.10] | 66 / 70 / 60 |
| C1 BC | 0.782 | 4.30 [3.40, 5.17] | 58 / 61 / 50 |
| C2 BC + 0.05 | 0.829 | 4.25 [3.35, 5.12] | 61 / 63 / 55 |
| C2 BC + 1.00 | 0.824 | 3.58 [2.86, 4.30] | 59 / 63 / 56 |
| C3 Robot-Cost BC | 0.833 | 3.90 [3.21, 4.58] | 60 / 61 / 59 |
| C4 PPO | 0.884 | 2.93 [2.08, 3.84] | 65 / 67 / 59 |
| C5 PPO + 0.50 | 0.880 | 2.82 [2.09, 3.58] | 65 / 66 / 59 |
| C5 PPO + 1.00 | 0.894 | 2.74 [2.13, 3.41] | 66 / 69 / 58 |
| C6 Robot-Cost PPO (later session) | 0.907 | 2.68 [2.16, 3.19] | 67 / 68 / 61 |

- **The reliability reference** (Normal ≥ 0.95, each shifted condition at most 5 points below Normal) is met by
  no method on development; the best Normal success is 67 of 72 (0.93). Every selection below is therefore the
  fallback of the rule (highest pooled success, then lower cost, then smaller weight) and none is a claim that the
  reference was met.
- **BC weight: 0.05.** Both surviving weights pass the relative screening. The rule prefers 0.05 because its
  success is one episode higher (179 against 178), although 1.00 is 0.67 s cheaper. With weight 0.05 only 14 of
  538 decisions changed, yet 18 scenes changed their outcome against C1; most of that difference therefore
  cannot come from reranking and reflects rendering noise between episodes.
- **PPO weight: 1.00.** It passes the screening (success +0.9 points, motion time −6.4%). The same-scene
  difference in motion time against C4 is −0.19 s [−0.75, +0.24], not distinguishable from zero on development.
- **C3 passes the screening against C1**: success +5.1 points [−0.5, +11.1], motion time −0.40 s
  [−0.73, −0.09].

## 6. The PPO training gate

Rule fixed before the pilot: defer training if the selected PPO reranking passes the screening and is competitive
with Fixed Sequence (success at most 2 points lower, motion time at most 5% higher). Otherwise train once, only if
development shows a plausible benefit of cost-awareness and a validated offline cost representation exists.

| Input (216 development scenes) | Value |
| --- | --- |
| C5 PPO + 1.00 passes the screening | yes |
| C5 against C0: success | 0.894 against 0.898 (within 2 points) |
| C5 against C0: motion time | 2.74 s against 2.55 s, +7.4% (limit +5%) |
| Competitive with Fixed Sequence | **no** |
| Plausible benefit | yes: C5 + 1.00 reduces PPO's motion time by 6.4% within the success tolerance, and C3 passes its screening |
| Cost matrix | 30 of 30 pairs, Spearman 0.97 |
| Decision | **train**, recorded before any dev_test run of this stage |

**The experiment** (`scripts/r2_phase3_stage3c_train_ppo.py`, `ppo_training.json`). One seed (11), the unchanged
v3 PPO-BC-NoSTOP recipe: same training bank, BC initialization, normalization, network, 200 updates of 256
episodes, movement-only actions and training termination. Only the movement term of the reward changes, from
0.02 × normalized Euclidean travel to β_robot × matrix seconds with β_robot = 0.0109 /s (the average directed
move costs the same under both terms). The checkpoint is selected on policy_val with the v3 key and utility =
accuracy − β_robot × seconds. `policy/train_ppo.py` was not edited.

| Run | Selected update | Offline policy_val accuracy | Offline matrix seconds | Note |
| --- | --- | --- | --- | --- |
| Original reward (reproduction) | 150 | 0.917 | 3.20 | Weights bit-identical to the frozen C4 checkpoint |
| Robot-cost reward | 150 | 0.906 | 2.31 | 22 minutes on CPU |

The reproduction is the matched control: the frozen C4 checkpoint is exactly what this harness produces with
the original reward, so C6 differs from C4 by the reward term alone. Offline, under the v3 entropy stop, the
robot-cost reward reduces robot seconds by 28% for one accuracy point (2 of 180 scenes). No second training run
was made and nothing was retrained after dev_test.

## 7. Evaluation (dev_test, 144 scenes per method, one session)

![Task success against motion time](results/r2_phase3_stage3c/task_success_motion_cost.png)

| Method | Task success | Motion time (s) [95%] | Cost per successful task (s) | Views | Normal / Low Light / Occlusion successes of 48 |
| --- | --- | --- | --- | --- | --- |
| C0 Fixed Sequence | 144 (1.000) | 1.92 [1.45, 2.47] | 1.92 | 2.40 | 48 / 48 / 48 |
| C7 Cheapest view | 144 (1.000) | 1.99 [1.53, 2.50] | 1.99 | 2.49 | 48 / 48 / 48 |
| C5 PPO + reranking 1.00 | 144 (1.000) | 2.29 [1.67, 3.05] | 2.29 | 2.32 | 48 / 48 / 48 |
| C4 PPO | 143 (0.993) | 2.68 [1.95, 3.54] | 2.70 | 2.26 | 48 / 48 / 47 |
| C6 Robot-Cost PPO | 140 (0.972) | 2.68 [2.15, 3.26] | 2.76 | 2.52 | 45 / 48 / 47 |
| C3 Robot-Cost BC | 141 (0.979) | 3.39 [2.93, 3.89] | 3.47 | 2.53 | 46 / 48 / 47 |
| C2 BC + reranking 0.05 | 144 (1.000) | 3.59 [3.05, 4.19] | 3.59 | 2.55 | 48 / 48 / 48 |
| C1 BC | 142 (0.986) | 3.69 [3.13, 4.28] | 3.75 | 2.57 | 47 / 48 / 47 |

No motion failure, no unresolved termination and no PhysX contact in 1152 episodes.

![Cost per successful task](results/r2_phase3_stage3c/cost_per_successful_task.png)

**Same-scene comparisons** (`paired_comparisons.csv`; difference of the first method minus the second).

| Comparison | Task success | Motion time (s) [95%] | Relative [95%] |
| --- | --- | --- | --- |
| C2 BC + 0.05 − C1 | +2 episodes | −0.10 [−0.24, +0.02] | −3% [−6%, 0%] |
| C3 Robot-Cost BC − C1 | −1 | −0.30 [−0.46, −0.15] | −8% [−11%, −5%] |
| C3 − C2 | −3 | −0.20 [−0.41, −0.00] | −5% [−11%, 0%] |
| C5 PPO + 1.00 − C4 | +1 | −0.39 [−0.69, −0.10] | −15% [−24%, −5%] |
| C6 Robot-Cost PPO − C4 | −3 | 0.00 [−0.42, +0.45] | 0% [−13%, +22%] |
| C6 − C5 | −4 | +0.39 [−0.01, +0.82] | +17% [0%, +44%] |
| C4 PPO − C1 BC | +1 | −1.01 [−1.72, −0.37] | −27% [−46%, −10%] |
| C1 − C0 Fixed | −2 | +1.77 [+1.19, +2.37] | +92% |
| C4 − C0 | −1 | +0.76 [+0.31, +1.22] | +39% |
| C5 − C0 | 0 | +0.36 [+0.06, +0.71] | +19% [+3%, +35%] |
| C6 − C0 | −4 | +0.76 [+0.48, +1.04] | +39% |
| C7 − C0 | 0 | +0.07 [−0.09, +0.24] | +4% [−4%, +13%] |
| C5 − C7 Cheapest | 0 | +0.30 [−0.11, +0.70] | +15% [−5%, +34%] |

Differences in task success of up to 3 episodes (2 points) are within the tolerance fixed in stage 3B and are not
called differences. The largest one here is 4 episodes (C6 against C0 and C5), interval [−7.6, 0] points.

**Reliability reference on dev_test** (point estimates). Seven methods meet it; C6 does not (Normal 45 of 48,
0.94). With 12 objects this is not a guarantee, and on development no method met it. Zero observed failures of
C0, C2, C5 and C7 do not show perfect reliability.

**Repeat run** (72 scenes per method, second session). Task success differs from the first run by at most one
episode per method; motion time differs by −0.10 to +0.10 s, except C2 (+0.36 s [+0.02, +0.82]). Between 62 and
70 of 72 scenes repeat their view sequence. In the repeat run the method comparisons keep their direction:
C5 − C4 −0.41 s [−0.80, −0.03]; C3 − C1 −0.35 s [−0.75, +0.07]; C6 − C4 +0.34 s [−0.15, +0.83].

**Against the stage-3B session** (historical). The three zero-weight controls are the stage-3B methods. Stage 3B
measured 143, 141 and 144 successes and 1.86, 3.83 and 2.54 s for Fixed, BC move-only and PPO; this session
144, 142, 143 and 1.92, 3.69, 2.68 s. The causal controls of this stage are the ones run in its own session.

## 8. Decision diagnostics

**How reranking and the STOP rule interact** (`rerank_stop_diagnostics.csv`). A cheaper proposed view lowers the
STOP threshold `0.10 × T_planned`, so the rule stops less readily. For every decision with both planned
durations, the STOP decision for the frozen selector's view and for the reranked view were compared on the same
state.

| Method (stage) | Decisions changed | Episodes with a change | STOP decisions compared | Went on where the original view would have stopped | Stopped where the original view would have gone on |
| --- | --- | --- | --- | --- | --- |
| C5 PPO + 1.00 (evaluation) | 67 of 321 | 58 of 144 | 177 | 8 | 0 |
| C5 PPO + 1.00 (development) | 96 of 511 | 90 of 216 | 295 | 15 | 0 |
| C2 BC + 0.05 (evaluation) | 15 of 346 | 15 of 144 | 202 | 1 | 0 |
| C2 BC + 1.00 (development) | 166 of 537 | 127 of 216 | 321 | 24 | 0 |
| C7 Cheapest view (evaluation) | 52 of 330 against the fixed order | 52 of 144 | 186 | 10 | 0 |

- In all 23 C5 episodes that went on only because the reranked view was cheaper, the belief was already correct
  when the original view would have stopped. The extra view cost motion and did not change the result.
- For C2 with weight 1.00 on development, 18 of 22 such episodes were already correct, and none of the four wrong
  ones was corrected.
- Reranking therefore saves time on a move and gives part of it back through later stops. On development the
  planned one-step saving of C5 is 0.87 s per episode while the episode's motion time falls by 0.19 s; on dev_test
  0.91 s against 0.39 s.
- Wrong risk-cost stops on dev_test: one for C4 and one for C6. Errors at the budget: C1 2, C3 3, C6 3.

**Why Robot-Cost PPO does not transfer.** Offline it saves 28% of robot seconds under the entropy stop it was
trained with. On the robot under the risk-cost STOP it takes more views than C4 (2.52 against 2.26) and reaches
the budget more often (30 against 8 of 144 episodes). A policy that prefers cheap moves is stopped later by a
rule whose threshold scales with the planned duration. This is the same interaction as above, here inside a
trained policy. It is a description of the logs, not a tested cause; the training termination was not changed
in this stage.

**Planning overhead** (`overhead_and_safety.csv`, dev_test means per episode).

| Method | Candidate plans | Cost-estimation wall time (s) | Motion saved against its control (simulated s) | Task wall time against its control (s) |
| --- | --- | --- | --- | --- |
| C4 PPO | 1.2 | 0.40 | — | — |
| C5 PPO + 1.00 | 9.5 | 1.87 | 0.39 | +0.95 |
| C1 BC | 1.4 | 0.19 | — | — |
| C2 BC + 0.05 | 10.0 | 1.52 | 0.10 | +1.23 |
| C3 Robot-Cost BC | 1.4 | 0.11 | 0.30 | −0.52 |
| C7 Cheapest view | 9.7 | 1.90 | −0.07 against C0 | +2.17 |

Planning every candidate costs about 1.3 to 1.8 s more computation per episode than the stage-3B single plan.
If one simulated second of motion counts as one real second, online reranking is a net loss for C5 (−1.07 s) and
C2 (−1.22 s). The wall times were measured with three Isaac Sim processes sharing the workstation, so their
absolute values are specific to this setup. A trained selector (C3, C6) adds no planning.

**Safety.** 0 motion failures, 0 PhysX contacts and 0 unresolved terminations in all 4536 episodes. The smallest
executed world clearance is 0.020 m. No safety setting was changed.

## 9. Answers

1. **Can frozen BC or PPO reduce cumulative cost through reranking while preserving recognition?**
   PPO: yes, modestly. Weight 1.00 reduces motion time by 15% on dev_test with the interval excluding zero, in
   both runs, and task success is unchanged. On development the same weight gave −6% with an interval that
   includes zero. BC: the selected weight 0.05 changes 4% of the decisions and its effect is not distinguishable
   from zero. The larger BC weight 1.00 saved 17% on development but was not selected by the rule and was not
   evaluated on dev_test.
2. **Does the PR #17 Robot-Cost BC improve beyond original BC and beyond reranking?**
   Beyond original BC in cost: −8% on dev_test and −9% on development, both intervals excluding zero, with task
   success within the tolerance. Against the selected reranking it is 5% cheaper with 3 fewer successes. It
   remains 76% more expensive than Fixed Sequence.
3. **Was Robot-Cost PPO justified by the gate, and does it improve?**
   The gate opened by the rule fixed in advance. The matched original-reward control reproduced the frozen
   checkpoint bit for bit. On dev_test Robot-Cost PPO is not better than the original PPO (same motion time,
   3 fewer successes) and is worse than reranked PPO (+17% motion time, 4 fewer successes, both intervals touching
   zero). On development it looked slightly better than both, within the intervals and from a later session.
4. **How do learned selectors compare with Fixed Sequence and the cheapest view?**
   None is cheaper than Fixed Sequence. The best learned variant, PPO with reranking, needs 19% more motion time
   (interval +3% to +35%) at the same task success. The cheapest-feasible-view baseline equals Fixed Sequence in
   success and cost on both object sets, and reranked PPO is not distinguishable from it (+15%, interval −5% to
   +34%). The learned preferences therefore add no measurable value over choosing cheap views.
5. **Are effects consistent across visual shifts, and does planning overhead offset the savings?**
   The reranking gain of PPO is in Normal and Low Light (2.62 to 2.08 s and 2.43 to 1.82 s) and absent under
   Partial Occlusion (3.00 to 2.97 s). Robot-Cost BC is cheaper than BC in all three conditions. Online planning
   of all candidates costs more computation time than the motion it saves.
6. **Which frozen methods should advance to stage 3D, and what reliability limits remain?**
   See section 11.

## 10. Limitations

- dev_test has 12 objects and has been reused since stage 2. Every dev_test number is exploratory.
- No method met the reliability reference on development; all selections are fallbacks. Development and dev_test
  differ by about 10 points of task success for every method. That gap was not investigated.
- Development selection has limited resolution. The BC weight was decided by one episode in 216, and episodes
  differ between runs because rendering is not bit-reproducible.
- Robot-Cost PPO is one seed. Its development episodes were run in a later session than its controls; on dev_test
  all eight methods ran in the same session.
- PPO training and deployment end episodes with different rules (entropy stop against risk-cost STOP). This was
  documented and not changed.
- Robot-Cost BC's teacher used costs measured on another robot placement (rank agreement 0.91 to 0.96 with T2-Table).
- policy_val is used for PR #17's rounds, PPO checkpoint selection and every decision of this stage.
- Wall-clock times depend on the workstation and on three simulator processes running together.
- Not done: a matrix-based `T_rank` without online planning, a Robot-Cost BC + reranking combination, a cost-aware
  fixed order, more PPO seeds, any change of the STOP rule.

## 11. Recommendation for stage 3D (not executed)

- **Primary candidate: Fixed Sequence with the risk-cost STOP.** It has the lowest cost at the highest task
  success on both object sets, needs no model beyond the recognizer and adds no planning.
- **Secondary candidates:** PPO with reranking 1.00 (the best learned variant) and the cheapest feasible view
  (the non-learning cost baseline it must beat). Original PPO stays as the control of the reranked one.
- **Do not advance:** Robot-Cost PPO (no gain under the deployed STOP), BC with reranking 0.05 (no measurable
  effect). Robot-Cost BC is a real improvement over BC but remains far from Fixed Sequence; advance it only if a
  BC line is wanted for completeness.
- **Before stage 3D:** fix the primary method, the reliability target and the number of objects in writing. The
  10-point gap between development and dev_test means the final-test result cannot be predicted from dev_test.
- **If learned selection is pursued further:** the remaining specific limitation is that a cheaper next view
  postpones the STOP. A benefit model or R1/R4-style evidence work would have to address that interaction; this
  stage gives no evidence that more reward tuning alone would.

## 12. Reproduction and tests

Commands: [`docs/results/r2_phase3_stage3c/README.md`](results/r2_phase3_stage3c/README.md).
`python -m pytest -q tests/test_r2_phase3_stage3c.py` runs 21 CPU tests: reranking arithmetic and tie-breaks,
zero-weight equivalence with stage 3B, missing-estimate fallback, the cheapest-view selector, STOP on the planned
time of the chosen view, the selection and screening rules, refusal of final_test, unchanged stage-3B files and
STOP parameter, and the robot-cost reward (only the movement term differs).
