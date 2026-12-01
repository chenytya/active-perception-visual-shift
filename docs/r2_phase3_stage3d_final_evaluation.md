# R2 Phase 3, stage 3D: matrix reranking check and final evaluation

Closed-loop Panda episodes in the stage-2 scenes (T2-Table; Normal, Low Light, Partial Occlusion). Two things
were done, in this order:

1. A bounded check on policy_val of whether the stage-3C PPO reranking can rank its candidates with the
   stage-3C cost matrix instead of planning the move to every candidate.
2. One matched evaluation of four frozen methods on the 30 final-test objects.

No model was trained, no weight or threshold was searched, and no STOP rule was added. The recognizer, mean
fusion, the six views, the four-view budget, the feasibility mask, the R3 risk model, both STOP rules, the
planner, the collision margins and the execution checks are the stage-3B/3C ones.

Tables and figures: [`docs/results/r2_phase3_stage3d/`](results/r2_phase3_stage3d/README.md).
Consolidated R2 report: [`r2_phase3_final_report.md`](r2_phase3_final_report.md).

## Summary

| Question | Result |
| --- | --- |
| Can the cost matrix replace candidate planning in PPO reranking? | **Rejected** by the rule recorded beforehand. It cut planner calls before the move by 85% and chose the same view as online planning in 97.4% of 1,778 stored decisions, but on the 18 development scenes its mean motion time was 1.18 × online reranking (tolerance 1.10 ×). F3 is the online reranking |
| Does adaptive stopping reduce motion on the final-test objects? | Yes. PPO with Risk-Cost STOP: 2.71 s against 5.60 s with the entropy stop (−52%, interval −58% to −45%), 77 against 76 successes of 90 |
| Does cost-aware selection add to that? | A little. Reranking: 2.40 s against 2.71 s (−11%, interval −22% to −1%), 78 against 77 successes. The gain is in Normal and Low Light, not under Partial Occlusion |
| Is the learned, cost-aware selector better than Fixed Sequence? | No. Fixed Sequence with the same STOP: 81 of 90 at 2.30 s. Reranked PPO: 78 of 90 at 2.40 s. Neither difference is distinguishable from zero, and Fixed Sequence needs no planning of candidates |
| Combined effect (F3 against F1) | −57% motion time (interval −64% to −50%), 78 against 76 successes |
| Reliability reference | **Not met by any method.** Normal task success is 0.90 to 0.93 (reference 0.95) and Partial Occlusion is 7 to 17 points below Normal (reference 5) |
| Safety | 0 motion failures, 0 unresolved terminations and 0 contacts in 360 final episodes; minimum clearance 20 mm |

Final-test numbers: 30 objects, one orientation each, three conditions, 90 scenes per method, one run.
Intervals are object-clustered 95% bootstrap intervals of same-scene differences.

## 1. What was implemented

| File | Content |
| --- | --- |
| `integration/matrix_reranking.py` | New. `load_cost_matrix`, `matrix_costs`, `FinalConfig` (one stage-3D method), `FinalWorker` (the stage-3C worker plus matrix ranking and the entropy control) |
| `configs/r2_phase3_stage3d_final_evaluation.yaml` | Development scenes, methods, acceptance rule, fallback, final methods and scenes, caps. Fixed before the development check |
| `scripts/r2_phase3_stage3d_final_evaluation.py` | Driver: dataset audit, offline check on stored decisions, closed-loop stages, decision, freeze |
| `scripts/r2_phase3_stage3d_analysis.py` | Tables and figures (the stage-3B/3C summaries, bootstrap and paired comparisons) |
| `tests/test_r2_phase3_stage3d.py` | 19 tests |

No existing file was modified. The episode loop is stage 3C's `run_episode`, called unchanged. A test compares
the hashes of the stage-3C decision code with the stage-3C provenance record and checks that nothing under the
stage-3B/3C results, reports, configurations, `integration/` or `policy/` differs from the stage-3C commit.

**Matrix reranking.** Stage 3C ranks the feasible unvisited views by

    score(a) = logit(a) − λ_move × T_rank(a),    λ_move = 1.0 per second,

and gets `T_rank` by planning the move to every candidate. Here `T_rank(a) = M[current view, a]`, the stage-3C
training-object matrix (mean planned duration per directed pair; 12 training objects × 3 conditions, planning
only). The same `rerank` function is called with the matrix seconds; the logits, the candidate order, the
unvisited-view constraint and the feasibility mask are untouched.

| Point | Behaviour |
| --- | --- |
| Table identity | The file must have the recorded SHA-256, the unit `seconds`, and all 30 directed pairs, or the run does not start |
| Invalid entry | Unknown view, self pair, duplicate, non-number, non-finite, ≤ 0 or > 60 s: the table is refused |
| Missing entry at a decision | The decision falls back to the frozen selector's view and is counted (the stage-3C fallback). No duration is invented |
| Selected view | Planned by the unchanged planner. The Risk-Cost STOP uses that planned duration, not the matrix entry |
| Execution | Unchanged: the move is planned and checked again by `move_to`; a failed plan or move ends the episode, no other view is tried |
| Before the second view | STOP is not eligible, so nothing is planned before the first move |
| Weight 0 | Not a matrix method: the worker returns the stage-3B decision |

A matrix entry is an estimate of duration. It says nothing about whether a view is reachable or a path is
collision-free; those come from the feasibility mask and the planner as before.

## 2. Data roles

| Split | Objects | Use in this stage |
| --- | ---: | --- |
| train | 72 | Source of the cost matrix (stage 3C, planning only). Nothing new |
| policy_val | 18 | The matrix decision: stored stage-3C decisions, and 54 new closed-loop episodes on 6 objects. 5 smoke episodes on a seventh object |
| dev_test | 12 | Not run. Stored stage-3C decisions are reported next to the policy_val ones and take no part in the decision |
| final_test | 30 | Read once, by `run --stage eval`, after the manifest was frozen and committed |

New closed-loop episodes: 5 smoke + 54 development + 360 final = 419.

## 3. Matrix check on stored stage-3C decisions (no robot)

Every stored PPO reranking decision of stage 3C has the logits and the planned seconds of all its candidates.
The view the frozen weight chooses with the planned seconds and with the matrix seconds is therefore computed on
the same state; no trajectory is replayed and no unseen candidate is inferred.

| Stored decisions | Split | Decisions | Candidate costs | Mean abs. error | 95th pct. | Max | Same chosen view | Same full ranking | Same STOP decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot + extension | policy_val | 1,778 | 7,602 | 0.11 s | 0.40 s | 0.76 s | 97.4% (1,731) | 93.9% | 99.3% (1,015 of 1,022) |
| evaluation | dev_test | 321 | — | 0.09 s | 0.35 s | 0.77 s | 96.3% | 93.5% | 99.4% |
| repeat | dev_test | 157 | — | 0.09 s | 0.35 s | 0.77 s | 94.3% | 87.9% | 97.6% |

- The STOP column compares the rule applied to the *planned* duration of whichever view each ranking chose, as
  the closed-loop methods do.
- Where the two rankings choose different views (47 policy_val decisions), the planned duration of the
  matrix choice is 0.02 s shorter on average: the disagreements are near-ties, not systematically worse moves.
- The table has no missing entry for any stored decision.

File: `matrix_logged_decisions.json`.

## 4. Closed-loop development check (policy_val, 54 episodes)

Scenes, recorded before the run: the first policy_val object of each class by id (6 objects), orientation 0,
the three conditions: 18 scenes. Each scene was built once and the three methods ran in it in the same order,
one Isaac Sim process per condition.

| Method | Task success | Motion time (sim) | Views | Planner calls before the move | Cost-estimation wall time | Task wall time | Motion failures | Contacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original PPO + Risk-Cost STOP | 17 / 18 | 2.34 s | 2.22 | 1.1 | 0.36 s | 2.78 s | 0 | 0 |
| PPO + Online Reranking | 17 / 18 | 2.63 s | 2.61 | 10.3 | 1.86 s | 4.85 s | 0 | 0 |
| PPO + Matrix Reranking | 18 / 18 | 3.10 s | 2.72 | 1.5 | 0.29 s | 3.74 s | 0 | 0 |

Per episode means. Motion time is simulated seconds; the two wall-time columns are workstation seconds.

**Acceptance rule (in the configuration before the run) and outcome.**

| Check | Rule | Observed | Passed |
| --- | --- | --- | --- |
| Same chosen view on stored policy_val decisions | ≥ 95% | 97.4% | yes |
| Task success | ≥ online − 1 episode | 18 against 17 | yes |
| Mean motion time | ≤ 1.10 × online | 1.18 × (3.10 s against 2.63 s) | **no** |
| Planner calls before the move | fewer than online | 1.5 against 10.3 | yes |
| Cost-estimation wall time | less than online | 0.29 s against 1.86 s | yes |
| Motion failures, contacts | not more than online | 0 and 0 | yes |
| Matrix fallbacks | none | 0 in 45 decisions | yes |

**Matrix reranking is rejected.** All checks must hold and the motion-time check does not. Under the recorded
fallback, F3 of the final evaluation is the stage-3C online reranking (it had no motion failure and no contact
here). The rule was not changed after the result.

What the 18 scenes show, and what they do not:

- The view sequences of the two reranking methods are identical in 15 of 18 scenes. In two of the other three the
  matrix method took one more view from the same sequence (a different STOP decision on a re-rendered image), and
  in one it chose a different third view. Paired difference in motion time: +0.47 s per episode, object-clustered
  95% interval +0.02 s to +1.03 s over 6 objects.
- Rendering is not bit-reproducible, so the two methods do not see identical images in the same scene. With 18
  scenes, one episode that runs to the budget moves the mean by about 10%. The check cannot separate an effect of
  the matrix from this noise, and the stored-decision check (section 3) suggests the rankings themselves rarely
  differ. The rejection is therefore a decision under the recorded rule, not evidence that matrix ranking moves
  the robot more.
- The computational claim is clear: 85% fewer planner calls before the move and 84% less cost-estimation wall
  time than online reranking, and 1.1 s less task wall time per episode, although the matrix episodes were longer.
- On these 18 scenes neither reranking method moved less than the original PPO (2.34 s). Stage 3C's selection of
  online reranking rests on its 216 policy_val scenes, not on this check.

Files: `matrix_validation.json`, and the `development_check` rows of every table.

## 5. Final-test audit and freeze

Done before any final-test image or outcome was read (`dataset_provenance.json`, from the asset manifest and the
repository's own records).

| Item | Finding |
| --- | --- |
| Objects | 30, five per class (mug, bottle, can, bowl, camera, laptop); matches the expected count |
| Identity | Unique ids. No uid, family, geometry hash, USD hash, source hash, source URL or asset path is shared with any other split. No author is shared with another split |
| Earlier use | Evaluated four times in free-camera benchmarks (diversity v3, v4 reference, methodology v2, methodology v3 section E). R2 Phase 2 re-costed the stored v3 final-test view sequences with robot move times; the observation that PPO uses the expensive CLOSER→LEFT move comes from there and motivated robot-time-aware selection |
| Robot protocol | No final-test object was rendered or run in the Panda / T2-Table scenes before this stage. Stage 2, 3A, 3B, 3C, PR #17 and the R1/R3/R4 code paths record that they did not read it |
| Models and parameters | Recognizer, PPO checkpoint, risk model, the 0.10 /s rate, the 1.0 /s weight, the cost matrix and the matrix decision were all fitted or selected on train, recognizer_val, calibration or policy_val |

**Conclusion of the audit.** The final test is held out for every model and parameter used here. It is **not**
an untouched test set. Stage 3D is its first evaluation in the robot protocol and measures object-level
generalization of the frozen methods; it is not an independent replication. No leakage that would invalidate the
evaluation was found.

`final_manifest.json` was written once and committed (`dab6fb9`) before the final run. It records the four
methods and their roles, the comparisons, the checkpoint, recognizer, risk-model and matrix hashes, the weight,
both STOP rules, the candidate order, the 30 object ids, orientation 0, the three conditions, 360 scheduled
episodes, the source-file hashes, the stage-2 scene fingerprint and the limitations. `run --stage eval` refuses
to start unless that file is frozen, matches the configuration and is committed; the analysis refuses final
episodes that do not carry its hash.

## 6. Final evaluation (final_test, 90 scenes per method, one run)

| ID | Method | Role |
| --- | --- | --- |
| F0 | Fixed Sequence + Risk-Cost STOP | Non-learning baseline with the adaptive stop |
| F1 | PPO-BC-NoSTOP + Entropy STOP | Original learned baseline |
| F2 | PPO-BC-NoSTOP + Risk-Cost STOP | Isolates the stopping rule |
| F3 | PPO + Online Reranking (1.0 /s) + Risk-Cost STOP | Adds cost-aware view selection |

Every scene (object, orientation 0, condition) was built once and the four methods ran in it in this order. One
Isaac Sim process per condition, one after the other. 360 of 360 scheduled episodes ran; none was rerun or
discarded; no run error.

### 6.1 Recognition and motion

All three conditions (90 scenes):

| | Task success | 95% interval | Motion time | 95% interval | Motion per successful task | Views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F0 Fixed + Risk-Cost | 81 / 90 (0.900) | 0.81 to 0.97 | 2.30 s | 1.91 to 2.73 | 2.55 s | 2.57 |
| F1 PPO + Entropy | 76 / 90 (0.844) | 0.74 to 0.92 | 5.60 s | 4.81 to 6.32 | 6.63 s | 3.11 |
| F2 PPO + Risk-Cost | 77 / 90 (0.856) | 0.77 to 0.93 | 2.71 s | 2.32 to 3.11 | 3.16 s | 2.33 |
| F3 PPO + Reranking + Risk-Cost | 78 / 90 (0.867) | 0.78 to 0.94 | 2.40 s | 2.03 to 2.79 | 2.77 s | 2.42 |

Motion time is simulated executed seconds per scheduled episode, unsuccessful episodes included. No episode had
a motion failure, so task success equals final classification accuracy here.

By condition (30 scenes each): task successes and mean motion time.

| | Normal | Low Light | Partial Occlusion |
| --- | ---: | ---: | ---: |
| F0 | 28, 1.59 s | 27, 1.88 s | 26, 3.42 s |
| F1 | 27, 3.66 s | 27, 6.18 s | 22, 6.97 s |
| F2 | 27, 1.80 s | 27, 2.81 s | 23, 3.52 s |
| F3 | 28, 1.46 s | 27, 1.97 s | 23, 3.76 s |

![Task success against motion time](results/r2_phase3_stage3d/task_success_motion_cost.png)

### 6.2 Matched comparisons

Same-scene differences, all three conditions, 90 pairs, intervals clustered by object (30 objects).

| Comparison | Task success | Motion time | Relative | Scenes cheaper / costlier |
| --- | ---: | ---: | ---: | ---: |
| Adaptive stopping: F2 − F1 | +1.1 points (−2.2 to +4.4) | −2.89 s (−3.52 to −2.27) | −52% (−58% to −45%) | 53 / 6 |
| Cost-aware selection: F3 − F2 | +1.1 points (0.0 to +3.3) | −0.31 s (−0.62 to −0.02) | −11% (−22% to −1%) | 35 / 20 |
| Combined: F3 − F1 | +2.2 points (0.0 to +5.6) | −3.20 s (−3.89 to −2.54) | −57% (−64% to −50%) | 60 / 4 |
| Learned cost-aware against Fixed: F3 − F0 | −3.3 points (−8.9 to +1.1) | +0.10 s (−0.29 to +0.44) | +4% (−12% to +21%) | 51 / 25 |
| PPO against Fixed, same STOP: F2 − F0 | −4.4 points (−10.0 to 0.0) | +0.41 s (−0.01 to +0.82) | +18% (−1% to +40%) | 43 / 36 |

- **Adaptive stopping** gives the large effect, in every condition (−51%, −55%, −50%), with no loss of success.
- **Reranking** helps in Low Light (−30%, interval −48% to −7%) and points the same way in Normal (−19%, interval
  includes zero). Under Partial Occlusion it does not help (+7%, interval −10% to +32%): the cheaper view lowers
  the STOP threshold and the episode goes on (2.87 against 2.60 views). The pooled interval only just excludes zero.
- **Fixed Sequence** has the most successes and the lowest pooled motion time. F3 is cheaper than F0 in more
  scenes (51 against 25) but more expensive on average, because its expensive episodes are longer; under Partial
  Occlusion F0 succeeds in 3 scenes where F3 does not and never the reverse. None of the F3 − F0 differences is
  distinguishable from zero with 30 objects.

### 6.3 Stopping and recovery

| | Stopped by its rule | of those wrong | Reached the budget | of those wrong | FRONT prediction wrong | of those correct at the end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F0 | 71 | 6 | 19 | 3 | 24 | 15 |
| F1 | 42 | 4 | 48 | 10 | 23 | 12 |
| F2 | 81 | 9 | 9 | 4 | 24 | 12 |
| F3 | 77 | 7 | 13 | 5 | 23 | 12 |

- The FRONT image alone is wrong in about a quarter of the scenes (23 or 24 of 90; 14 or 15 of them under Partial
  Occlusion). Mugs and bottles account for most errors (9 to 12 successes of 15 each; cameras and laptops 14 or
  15 of 15). The same methods reached 143 or 144 of 144 on dev_test in stage 3C: the final-test objects are harder
  for the frozen recognizer.
- Most errors are wrong stops, not exhausted budgets, for the three Risk-Cost methods. The entropy stop makes
  fewer wrong stops (4) because it seldom stops at all: 48 of its 90 episodes run to the budget.
- Reranking changed the chosen view in 53 of 205 decisions (44 of 90 episodes). No decision fell back.

### 6.4 Computation and safety

| | Planner calls before the move | Cost-estimation wall time | Task wall time | Motion failures | Unresolved | Contacts | Min. clearance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F0 | 1.4 | 0.10 s | 2.61 s | 0 | 0 | 0 | 24 mm |
| F1 | 0 | 0 s | 5.82 s | 0 | 0 | 0 | 20 mm |
| F2 | 1.2 | 0.40 s | 3.58 s | 0 | 0 | 0 | 21 mm |
| F3 | 9.8 | 1.71 s | 4.59 s | 0 | 0 | 0 | 22 mm |

Per-episode means on one workstation; wall-clock seconds are not simulated seconds and are not added to them.

- Reranking saves 0.31 s of simulated motion per episode and costs 1.3 s more computation than F2. Its task wall
  time is 1.0 s longer than F2's and 2.0 s longer than Fixed Sequence's.
- The entropy stop plans nothing before a move; it is the slowest in wall time because it moves the most.
- 3 scenes per method had a view without a certified configuration; the mask removed it and no method requested
  it. Zero observed failures in 360 episodes is an observation, not a guarantee.
- The planned duration used by the STOP rule and the plan that was then executed agree to within 0.0003 s.
  Executed time, settling included, is about 0.4 s per episode longer than planned.

![Motion, views and overhead](results/r2_phase3_stage3d/motion_views_overhead.png)

### 6.5 Reliability reference

Reference (stage 3B, unchanged): Normal task success ≥ 0.95, and Low Light and Partial Occlusion each at most
5 points below Normal.

| | Normal | Low Light | Partial Occlusion | Normal ≥ 0.95 | Largest drop | Met |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| F0 | 0.933 | 0.900 | 0.867 | no | 6.7 points | no |
| F1 | 0.900 | 0.900 | 0.733 | no | 16.7 points | no |
| F2 | 0.900 | 0.900 | 0.767 | no | 13.3 points | no |
| F3 | 0.933 | 0.900 | 0.767 | no | 16.7 points | no |

No method meets the reference on the final-test objects. Stage 3B and 3C met it as point estimates on dev_test
and did not meet it on policy_val; the final test agrees with policy_val. No method or threshold was changed in
response.

## 7. Limitations

- One orientation per object. The result is about 30 objects under three conditions, not about orientations.
- One run. Rendering is not bit-reproducible, and methods in the same scene do not see identical images. No
  repeat was made, so run-to-run variation on these objects is not measured here (stage 3C measured it on dev_test).
- 30 objects: intervals are wide. Differences of a few episodes, including every comparison with Fixed Sequence,
  are not resolved.
- The final test is held out but not untouched (section 5).
- The matrix decision rests on 18 scenes and could not separate the matrix from rendering noise (section 4). The
  matrix method was not run on the final test, so nothing is claimed for it there.
- Wall-clock times are from one workstation and one session per condition.
- A cheaper selected view lowers the Risk-Cost threshold and can prolong an episode. This interaction was
  documented in stage 3C and is visible again under Partial Occlusion. A Risk-Only STOP was intentionally not
  investigated.
- Simulation only.

## 8. Tests and reproduction

`tests/test_r2_phase3_stage3d.py` (19 tests): matrix identity, units, completeness and directed lookup; invalid
entries; score arithmetic; zero weight; the feasibility mask; planning of the selected view only and the STOP
rule on its planned time; the missing-entry fallback; equality of the unchanged methods with the stage-3B/3C
workers; minimum observations; the configuration and caps; policy_val-only development; the final-test gate
(frozen, committed, same objects, same count); the stored-decision check; unchanged earlier files.

Outcome: `python -m pytest -q tests\test_r2_phase3_stage3d.py`: 19 passed. Full suite (`python -m pytest -q`):
676 passed, 1 skipped, 0 failed. The skipped test (`tests/test_robot_arm.py`) needs `R2_ISAAC_PYTHON` and was
skipped before this stage too.

Commands: [`docs/results/r2_phase3_stage3d/README.md`](results/r2_phase3_stage3d/README.md).
