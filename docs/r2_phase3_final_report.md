# R2 final report: reliable object recognition with minimal robot motion

Scope: a Franka Panda with an eye-in-hand RGB camera in simulation (Isaac Sim 6.1.0, T2-Table scene), six
discrete viewpoints, at most four observations per episode including FRONT, three visual conditions (Normal,
Low Light, Partial Occlusion), six object classes. The recognizer (Methodology v3 ResNet18), mean probability
fusion, the planner, the collision margins and the execution checks were the same throughout Phase 3.

**Objective.** Recognize the object reliably while moving the robot as little as possible, with unchanged
safety. Robot motion is measured in simulated seconds of executed motion per scheduled episode, failed episodes
included. Computation time is reported separately and is not traded against motion.

This report states the conclusions and the new stage-3D results. Earlier stages are summarized in one table and
linked; their numbers are quoted from their own reports and were not recomputed.

## 1. Findings

Final-test numbers: 30 objects, one orientation each, three conditions, 90 scenes per method, one run
(stage 3D). Intervals are object-clustered 95% bootstrap intervals of same-scene differences.

| # | Question | Answer |
| --- | --- | --- |
| 1 | Can adaptive stopping reduce motion without materially losing recognition? | **Yes.** On the final test the Risk-Cost STOP halves the motion of the PPO selector: 2.71 s against 5.60 s (−52%, interval −58% to −45%), with 77 against 76 successes of 90. dev_test (stage 3B) gave −56% |
| 2 | Does cost-aware view selection add value beyond stopping? | **A little, and not everywhere.** Reranking PPO by robot time: 2.40 s against 2.71 s (−11%, interval −22% to −1%), 78 against 77 successes. The gain is in Normal and Low Light; under Partial Occlusion there is none. dev_test (stage 3C) gave −15% |
| 3 | Does a cost matrix preserve reranking while removing the planning overhead? | **Not established; rejected.** The matrix removed 85% of the planner calls and agreed with online planning on 97.4% of stored decisions, but failed the motion-time check on 18 development scenes (1.18 × against a 1.10 × tolerance). The check could not separate the matrix from rendering noise. Online reranking was kept |
| 4 | Does a Risk-Only STOP improve the interaction between cheap views and stopping? | **Not investigated**, by decision. The interaction itself is visible again: under Partial Occlusion the reranked selector takes more views (2.87 against 2.60) and saves nothing |
| 5 | How do the final methods generalize to the final-test objects? | **Relative effects hold, absolute reliability does not.** The savings from stopping and reranking are close to the dev_test ones. Task success is 0.84 to 0.90, against 0.99 to 1.00 on dev_test. No method meets the reliability reference |
| 6 | Do learned selectors add measurable value over Fixed Sequence? | **No.** Fixed Sequence with the same STOP has the most successes (81 of 90) and the lowest motion time (2.30 s). Reranked PPO: 78 of 90 at 2.40 s. The differences are not distinguishable from zero, and Fixed Sequence needs no candidate planning. On dev_test the cheapest-feasible-view baseline, which uses no learning, also matched it (stage 3C) |
| 7 | Combined effect of stopping and reranking | −57% motion time against the original learned baseline (5.60 s to 2.40 s, interval −64% to −50%), 78 against 76 successes. Measured directly on matched scenes, not obtained by combining the dev_test percentages |
| 8 | Safety | 0 motion failures, 0 unresolved terminations and 0 contacts in the 360 final episodes; minimum clearance 20 mm. Safety settings unchanged since stage 2 |

**What to use.** For this protocol: the endpoint feasibility mask, the Risk-Cost STOP, and Fixed Sequence as the
view selector. It is the simplest method, the cheapest in motion and computation, and no learned selector is
measurably better.

**What is not achieved.** The reliability reference (Normal task success ≥ 0.95, shifted conditions within
5 points of Normal) is not met on the final test by any method: Normal is 0.90 to 0.93 and Partial Occlusion is
7 to 17 points lower. The limit is recognition on harder objects, not view selection: the FRONT prediction is
wrong in about a quarter of the final scenes, and wrong stops at low estimated risk are the most common error.

## 2. How R2 got here

| Step | Question | Result | Report |
| --- | --- | --- | --- |
| Phase 2, motion cost (PR #16) | Does Euclidean camera travel match what the robot spends? | Per move, no: Spearman 0.26 with measured execution time. CLOSER→LEFT is the most expensive move (4.65 s) and the PPO variants use it often | [r2_phase2_motion_cost.md](r2_phase2_motion_cost.md) |
| Robot-Cost BC (PR #17) | Does a BC teacher that prices robot time help? | Small gain: 7.6% less robot time offline on dev_test. Under the stage-3C protocol 8% less motion than the original BC (interval −11% to −5%) at the same task success | `docs/r2_cost_rsi.md` on `feature/r2-cost-rsi`; [stage 3C](r2_phase3_stage3c_cost_aware_selection.md) |
| Stage 2, visual shift (PR #20) | How do the frozen baselines behave on the robot under the three conditions? | 720 episodes. Full BC cheapest (1.20 s, 136 of 144); Fixed Sequence 2.71 s; PPO-BC-NoSTOP 5.2 to 5.3 s. 30 motion failures, 29 of them a view with no collision-free configuration | [r2_phase3_stage2_visual_shift.md](r2_phase3_stage2_visual_shift.md) |
| Stage 3A, diagnosis (PR #21) | Where does the motion go? | 90.5% of the motion time was spent after the fused prediction was already correct. The cost problem is a stopping problem; the failures are a feasibility problem | [r2_phase3_stage3a_cost_benefit_diagnosis.md](r2_phase3_stage3a_cost_benefit_diagnosis.md) |
| Stage 3B, mask and STOP (PR #22) | Do a feasibility mask and an adaptive STOP fix both? | Motion failures 0 in 1,728 episodes. Risk-Cost STOP: PPO 2.54 s against 5.82 s with the entropy stop (−56%, interval 51% to 61%), 144 of 144 in both. Fixed Sequence + Risk-Cost: 143 of 144 at 1.86 s | [r2_phase3_stage3b_adaptive_stop.md](r2_phase3_stage3b_adaptive_stop.md) |
| Stage 3C, cost-aware selection (PR #23) | Does pricing robot time in the choice of the next view help? | PPO reranking: 2.68 s to 2.29 s (−15%, interval −24% to −5%), no loss of success. No learned selector is cheaper than Fixed Sequence (1.92 s); the cheapest-feasible-view baseline matches it (1.99 s). Planning every candidate costs 1.3 to 1.5 s of computation per episode. Robot-Cost PPO (one seed) is not better than the original PPO | [r2_phase3_stage3c_cost_aware_selection.md](r2_phase3_stage3c_cost_aware_selection.md) |
| Stage 3D (this PR) | Can a lookup table replace candidate planning, and how do the frozen methods do on the final-test objects? | Sections 3 and 4 | [r2_phase3_stage3d_final_evaluation.md](r2_phase3_stage3d_final_evaluation.md) |

All stage-2 to stage-3C numbers above are on the 12 dev_test objects, which have been reused since stage 2 and
are exploratory. They come from different sessions and protocols and must not be added or multiplied; the
combined effect is measured directly in section 4.

**Method, as evaluated.** One decision per view: (1) remove views without a certified collision-free
configuration; (2) the selector proposes the next view; (3) the planner plans that move; (4) STOP if the R3
error-risk estimate is at most 0.10 per second × the planned duration, from the second view on; otherwise
execute the move with the unchanged checks. The risk model is R3's, fitted on training objects and never
refitted; the 0.10 rate was selected on policy_val in stage 3B.

**Data roles.** train (72 objects): recognizer, policies, risk model, cost matrix. policy_val (18): every
selection in stages 3B, 3C and 3D. dev_test (12): exploratory evaluation, stages 2 to 3C. final_test (30): read
once, in stage 3D.

## 3. Matrix reranking (stage 3D, policy_val)

The stage-3C reranking plans the move to every candidate to get its ranking cost. Stage 3D replaced only that
cost by a lookup in the stage-3C training-object matrix; the selected view is still planned, the STOP rule uses
that planned duration, and execution is unchanged.

| Evidence | Result |
| --- | --- |
| 1,778 stored policy_val decisions, same state | Matrix error 0.11 s mean, 0.76 s max. Same chosen view 97.4%; same STOP decision 99.3% |
| 18 matched development scenes, closed loop | Matrix: 18 of 18, 3.10 s, 1.5 planner calls, 0.29 s cost estimation. Online: 17 of 18, 2.63 s, 10.3 calls, 1.86 s. Original PPO: 17 of 18, 2.34 s |
| Rule recorded before the run | All checks passed except mean motion time ≤ 1.10 × online (observed 1.18 ×) |

Decision: rejected; online reranking kept as F3. View sequences were identical in 15 of the 18 scenes, and with
18 scenes one longer episode moves the mean by about 10%, so this is a decision under the recorded rule and not
evidence that the matrix makes the robot move more. The overhead reduction is real. Details:
[stage 3D, sections 3 and 4](r2_phase3_stage3d_final_evaluation.md).

## 4. Final evaluation (stage 3D, final_test)

Frozen and committed before the run: four methods, 30 objects, orientation 0, three conditions, 360 episodes,
no repeat. All 360 ran; none was rerun or discarded.

| | Task success | Motion time | Motion per successful task | Views | Planner calls before the move | Task wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F0 Fixed Sequence + Risk-Cost STOP | 81 / 90 (0.900) | 2.30 s | 2.55 s | 2.57 | 1.4 | 2.61 s |
| F1 PPO-BC-NoSTOP + Entropy STOP | 76 / 90 (0.844) | 5.60 s | 6.63 s | 3.11 | 0 | 5.82 s |
| F2 PPO-BC-NoSTOP + Risk-Cost STOP | 77 / 90 (0.856) | 2.71 s | 3.16 s | 2.33 | 1.2 | 3.58 s |
| F3 PPO + Online Reranking + Risk-Cost STOP | 78 / 90 (0.867) | 2.40 s | 2.77 s | 2.42 | 9.8 | 4.59 s |

Motion time is simulated seconds per scheduled episode; wall time is workstation seconds and is a separate
quantity.

| Matched comparison | Task success | Motion time |
| --- | ---: | ---: |
| Adaptive stopping, F2 − F1 | +1.1 points (−2.2 to +4.4) | −52% (−58% to −45%) |
| Cost-aware selection, F3 − F2 | +1.1 points (0.0 to +3.3) | −11% (−22% to −1%) |
| Combined, F3 − F1 | +2.2 points (0.0 to +5.6) | −57% (−64% to −50%) |
| Learned cost-aware against Fixed, F3 − F0 | −3.3 points (−8.9 to +1.1) | +4% (−12% to +21%) |
| PPO against Fixed, same STOP, F2 − F0 | −4.4 points (−10.0 to 0.0) | +18% (−1% to +40%) |

| Task success by condition | Normal | Low Light | Partial Occlusion | Reference met |
| --- | ---: | ---: | ---: | --- |
| F0 | 0.933 | 0.900 | 0.867 | no |
| F1 | 0.900 | 0.900 | 0.733 | no |
| F2 | 0.900 | 0.900 | 0.767 | no |
| F3 | 0.933 | 0.900 | 0.767 | no |

![Task success against motion time](results/r2_phase3_stage3d/task_success_motion_cost.png)

![Motion, views and overhead](results/r2_phase3_stage3d/motion_views_overhead.png)

Reranking costs more computation than the motion it saves: 0.31 s less simulated motion per episode against
1.3 s more planning than F2. Full tables: [stage 3D, section 6](r2_phase3_stage3d_final_evaluation.md) and
[`docs/results/r2_phase3_stage3d/`](results/r2_phase3_stage3d/README.md).

**What kind of evidence this is.** The final test is held out for every model and parameter used, but it is not
untouched: the same 30 objects were evaluated four times in the free-camera benchmarks. This is their first
evaluation in the robot protocol. Methods that were not run here (Full BC, Robot-Cost BC, Robot-Cost PPO, FRONT
Only, Cheapest Feasible View, Matrix Reranking) have dev_test or policy_val results only; no final-test claim is
made for them.

## 5. Limitations

- Simulation only, one robot, one table scene, six discrete views.
- One orientation per final-test object and one run; 30 objects give wide intervals. Comparisons with Fixed
  Sequence are within a few episodes and are not resolved.
- Rendering is not bit-reproducible; methods in the same scene see slightly different images.
- The reliability reference is not met on policy_val or the final test; it was met only as a point estimate on
  the 12 dev_test objects. The gap between object sets was not investigated.
- A cheaper selected view lowers the Risk-Cost threshold and can prolong an episode; reranking therefore does not
  help under Partial Occlusion. Risk-Only STOP was intentionally not investigated.
- The matrix check was too small to decide whether matrix ranking preserves motion performance.
- The risk model was fitted on free-camera renders of training objects and never refitted on robot images.
- Robot-Cost PPO is one seed.

Future work, not part of R2: a model of the expected benefit of a view, continuous camera motion, and physical
hardware.

## 6. Reproduction

Each stage has its own commands, configuration and tests:

| Stage | Commands | Tests |
| --- | --- | --- |
| 3A | [results/r2_phase3_stage3a/](results/r2_phase3_stage3a/) | `tests/test_r2_phase3_stage3a.py` |
| 3B | [results/r2_phase3_stage3b/README.md](results/r2_phase3_stage3b/README.md) | `tests/test_r2_phase3_stage3b.py` |
| 3C | [results/r2_phase3_stage3c/README.md](results/r2_phase3_stage3c/README.md) | `tests/test_r2_phase3_stage3c.py` |
| 3D | [results/r2_phase3_stage3d/README.md](results/r2_phase3_stage3d/README.md) | `tests/test_r2_phase3_stage3d.py` |

Frozen artifacts are identified by SHA-256 in `results/r2_phase3_stage3d/final_manifest.json` (checkpoint,
recognizer, risk model, cost matrix, source files, scene fingerprint). Episode logs and images are in `outputs/`
and are not in git.

R2 ends here for the simulation scope defined above. No further optimization cycle is planned.
