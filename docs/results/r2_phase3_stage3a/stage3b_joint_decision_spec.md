# Stage 3B specification: one cost-aware STOP/MOVE decision (proposed, not implemented)

Everything in this file is a proposal. Nothing here was run in Stage 3A. Evidence for each item is in
`docs/r2_phase3_stage3a_cost_benefit_diagnosis.md`.

## 1. Objective and fixed targets

Minimize expected simulated robot motion time subject to P(correct and safe) >= 1 - epsilon.

Fixed now, before any Stage 3B model or threshold is chosen:

| Quantity | Value | Note |
| --- | --- | --- |
| Reliability target | task success >= 0.95 in Normal | task success = correct final class and no motion failure |
| Allowed degradation | at most 0.05 below the same method's Normal value, in Low Light and in Partial Occlusion | |
| Primary cost | mean simulated motion time per scheduled episode | failed episodes included |
| Comparison rule | a candidate "wins" only if it meets both reliability conditions on independent scenes and its cost interval lies below the reference's | object-clustered intervals |

These values were written after the stage-2 results were known, so they are not blind to those results. They are fixed
with respect to everything that Stage 3B will select. No stage-2 method is declared to meet or miss them here: with
12 objects the intervals of every multi-view method include 0.95.

## 2. Information the deployed decision may use

Allowed: the observed images and their recognizer outputs (single-view and fused probabilities, entropy, margin, view
agreement, embeddings), the view history, the measured robot state, the certified set of reachable views with planned
move times, and models fitted on data that does not include the evaluation scenes.

Not allowed: the true label, any image not yet acquired, R4 Teacher scores, the outcome of other episodes of the same scene.

## 3. Decision rule

At each step choose, among STOP and the feasible moves, the action with the lowest estimated loss:

- L(STOP) = c_err x r_stop(s)
- L(move to v) = lambda x T(s, v) + c_err x r_after(s, v) + u(s, v)

| Term | Meaning | Source |
| --- | --- | --- |
| r_stop(s) | calibrated probability that the current fused prediction is wrong | B1 |
| T(s, v) | planned simulated time of the move from the current joint state to v | B3, planner output |
| r_after(s, v) | estimated error probability after also seeing v | B4, validated separately from r_stop |
| u(s, v) | penalty for uncertainty of the benefit estimate (for example an upper confidence bound on r_after) | B4 |
| lambda, c_err | fixed exchange rate between seconds and error | chosen on development scenes, then frozen |

Required handling:

- **Budget reached:** STOP is the only action; the episode is reported with its r_stop.
- **No feasible move:** STOP. An infeasible view is never requested, so it cannot end the episode as a motion failure.
- **Benefit model unavailable or outside its validated range:** fall back to the frozen stage-2 rule (entropy <= 0.70 after >= 2 views, budget 4) with a fixed view order restricted to feasible views.
- **Planner failure for a certified view, or failed execution:** recorded as a motion failure. No substitution, no relaxed margin.

## 4. Candidate experiments, each alone first

Development scenes: objects from the training and validation splits, rendered on T2-Table in the three conditions.
dev_test (the 12 stage-2 objects) is used once per candidate for a final exploratory report and never for selection.
The final test stays locked.

### B1. R3 STOP gate on the frozen policies

| | |
| --- | --- |
| Why | All 8 wrong Full BC learned STOPs have margin below 0.25 and entropy above 0.70 (observed). 25 correct stops also have margin below 0.25. |
| Inputs | fused probabilities, single-view agreement |
| Code | `policy/stop_rules.py` (`GatedStopPolicy`) from R3, wrapped around `bc_full` in `integration/live_policy.py` |
| Roles | gate threshold for BC selected on development scenes; frozen policies unchanged |
| Effort | no training; one closed-loop robot run of Full BC with the gate (144 episodes) |
| Matched control | Full BC without the gate, same scenes, same run |
| Success | fewer wrong learned STOPs with task success not lower; report the added motion time |
| Likely regressions | more views and more motion; more CLOSER requests for the bowl, so more motion failures unless B3 is active |
| Do not proceed unless | the gate signal separates wrong from correct stops on development scenes (not only on the 8 dev_test cases) |

### B2. R1 fusion on matched histories

| | |
| --- | --- |
| Why | On the visited views, R1's rules lower NLL (0.35 to about 0.16) without raising accuracy; `conf_lin` is 8 sequences worse than the mean (observed, R1 parameters from its own validation) |
| Inputs | single-view probabilities; logits and embeddings for `quality_*` (must be stored first) |
| Code | `policy/r1_fusion.py` from R1, offline on a stored observation table |
| Roles | R1 parameters as frozen in R1; no re-selection on robot data |
| Effort | no robot run; needs the six-view table of `counterfactual_coverage.md` for fixed view sets |
| Matched control | mean fusion on the same view sets |
| Success | lower NLL and ECE with accuracy not lower, in all three conditions |
| Likely regressions | sharper beliefs trigger the 0.70 stop earlier; the frozen policies see a belief they were not trained on |
| Do not proceed unless | accuracy is not lower than the mean on fixed view sets; closed-loop use is a separate experiment with the stop threshold re-selected on development scenes |

### B3. Reachability and path-feasibility action mask

| | |
| --- | --- |
| Why | 29 of 30 failed episodes requested a view with no collision-free configuration (CLOSER for one bowl); 22 of the 30 had a correct belief when they failed (observed) |
| Inputs | per-scene view feasibility from the existing IK and collision check; optionally a plan from the current state |
| Code | `ShiftRobotViewEnvironment.q_views` already knows unreachable views; pass it into the legal action mask of `ObservedPolicyWorker` |
| Roles | no fitting |
| Effort | no training; one closed-loop run of the three methods that request CLOSER |
| Matched control | same methods without the mask (the stage-2 episodes) |
| Success | motion failures from unreachable endpoints go to zero; margins unchanged |
| Likely regressions | the policy takes another view where it wanted CLOSER; the single planner failure is not covered by an endpoint mask |
| Do not proceed unless | the mask uses the certified check with the unchanged 0.020 m and 0.005 m margins, and a masked action is logged as masked, not as a success |

### B4. Candidate-view benefit prediction with robot time

| | |
| --- | --- |
| Why | 90 % of executed motion time started from a belief that was already correct, and 59 % of those moves did not raise the true-class probability (observed, retrospective). Whether the benefit can be predicted before the move is not known. |
| Inputs | policy state, candidate view id, planned move time |
| Code | new; R4's `PairLookupPolicy` and BC students are possible starting points, the R4 Teacher is a training signal only |
| Roles | fit on development scenes with six-view tables; validate on held-out development objects |
| Effort | data collection first (`counterfactual_coverage.md`), then a small model; no recognizer or policy retraining |
| Matched control | fixed view order with the same stop rule and the same feasible set |
| Success | predicted benefit ranks views better than the fixed order on held-out objects, measured by realized change of true-class log-probability per second |
| Likely regressions | overfitting to object identity; sensitivity to render noise (FRONT prediction differs between renders in 11 of 144 scenes) |
| Do not proceed unless | the six-view table shows second-view headroom beyond render noise on development scenes |

### B5. Joint STOP/MOVE controller

Combines B1, B3 and B4 through the rule of section 3, with B2 only if it passed its own gate.

| | |
| --- | --- |
| Roles | lambda, c_err and every threshold selected on development scenes, then frozen |
| Matched control | Full BC and Fixed Sequence from stage 2, re-run in the same session |
| Success | the section 1 comparison rule |
| Do not proceed unless | B1, B3 and B4 each passed alone |

Retraining BC or PPO is not part of this plan. It becomes a candidate only if B1 to B4 show that the frozen policies'
view choices, not the stopping or feasibility handling, limit the result.

## 5. Order

1. B3 (no training, removes 29 of 30 failures, needed by every later closed-loop run).
2. Store logits, embeddings and policy logits in the episode log; collect the six-view table.
3. B1 and B2 offline on the new table, then B1 closed loop.
4. B4.
5. B5.

## 6. Evaluation rules for every step

- Report task success and mean motion time per scheduled episode together, per condition, with object-clustered intervals.
- Keep failed episodes in every denominator.
- Run each closed-loop comparison in one session with its control; rendering is not bit-reproducible, so a comparison
  against stored stage-2 episodes mixes render noise into the difference.
- Repeat each closed-loop evaluation at least 3 times and report the spread.
