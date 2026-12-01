# R2 Phase 2: recognizer on robot images, motion-cost re-scoring, closed-loop robot episodes

Phase 1 ([r2_phase1_robot_arm.md](r2_phase1_robot_arm.md)) built the eye-in-hand Franka. Phase 2 connects it to the existing research pipeline **without training or changing any model**. Every checkpoint, the temperature, the episode rule and the four-view budget are the frozen methodology-v3 ones from `D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_formal_20261020` (`benchmark/selection_frozen.json`).

| Step | Question | Script | Results |
| --- | --- | --- | --- |
| 1 | Does the frozen recognizer understand eye-in-hand robot images? | `scripts/r2_recognizer_check.py` | [results/r2_phase2/recognizer_check/](results/r2_phase2/recognizer_check/) |
| 2 | Does the v3 movement cost (Euclidean camera travel) match what the robot actually spends, and do method rankings change? | `scripts/r2_motion_cost_analysis.py` | [results/r2_phase2/motion_cost/](results/r2_phase2/motion_cost/) |
| 3 | Can the frozen policies drive the real robot in a closed loop? | `scripts/r2_live_robot_episodes.py` | [results/r2_phase2/live_episodes/](results/r2_phase2/live_episodes/) |

New code:
- `simulation/robot_arm/robot_views.py`: `RobotViewEnvironment` exposes the interface that `integration/live_policy.py` already uses on `IsaacYcbEnvironment`. These are `capture_view`, `actual_camera_pose`, `radius` and `scene_parameters`. Each `capture_view` plans a collision-checked robot motion, executes it under PhysX, logs its cost and then renders.
- `PandaSixViewEnv.set_mug_yaw`: rotates the mug about its fixed vertical axis.
- `tests/test_r2_phase2.py`: CPU tests.

The Phase 1 modules are otherwise unchanged. The one other modification is that `capture_rgb` keeps gravity compensation active during render updates.

## Shared setup

* **Object.** YCB `025_mug`. It is not one of the 132 methodology-v3 objects, so it is an unseen instance of the `mug` class.
* **Start orientations.** The 10 starts come from the dataset protocol's `make_capture_setup("ycb_025_mug", 20261007, "iid_normal", start_index=i, start_count=10)`. The dataset rotates its camera ring by +ψ around a fixed object. The robot instead rotates the mug by −ψ about the mug's yaw-0 vertical axis. This gives the same object-relative views with the same view center and radius. The planner's mug cylinder circumscribes the yaw-0 footprint about that axis, so it covers every yaw.
* **Render settings.** These match the dataset: 512 × 512 RGB, `anti_aliasing: 0`, auto-exposure (`/rtx/post/histogram/enabled`) off, 20 mm focal length, dome light 1000 and key light 1500.
* **Recognizer.** The frozen production ResNet18 (`recognizer/best.pt`) with temperature 1.330 from `recognizer/calibration.json`.

## Step 1: the frozen recognizer on eye-in-hand robot images

The same YCB mug was rendered at the six views from 10 start orientations, giving 60 images per set. There are two sets: the robot's eye-in-hand camera, and the dataset camera protocol as a matched control. The reference is the bank's 5 unseen mug objects in Normal light (`policy_val` + `dev_test`, 50 groups × 6 views).

| Image set | Per-view accuracy (mug) | Mean p(mug) | Mean entropy (nats) | Views with entropy ≤ 0.7 | Nearest-training-embedding cosine |
| --- | --- | --- | --- | --- | --- |
| **Robot eye-in-hand** (60) | **1.00** (60/60) | 0.722 | 0.842 | 33% | 0.805 |
| Dataset protocol, same mug (60) | 0.80 (48/60) | 0.552 | 1.093 | 10% | 0.908 |
| Bank unseen mugs (300) | 0.67 | 0.523 | 1.001 | 24% | 0.905 |

Per view: on the robot images every view of every start was correct. On the protocol renders, FRONT and BACK were 6/10, LEFT and RIGHT 8/10, and TOP and CLOSER 10/10. With the mean of the six views' probabilities, both sets are 10/10. From FRONT alone, the robot images give 10/10 and the protocol renders 6/10. The per-view and fused tables are in [per_view.csv](results/r2_phase2/recognizer_check/per_view.csv) and [fused.csv](results/r2_phase2/recognizer_check/fused.csv).

![Top: dataset protocol, bottom: robot eye-in-hand (start 0; FRONT, LEFT, RIGHT, TOP, BACK, CLOSER)](results/r2_phase2/recognizer_check/robot_vs_protocol_start00.png)

**Reading.** In the robot images the mug fills more of the frame. The robot views use 3.0 × the object size and a real-size mug, while the protocol uses 4.0–5.4 × a 0.25 m normalized size. The protocol's own large view, CLOSER, is also 10/10 with p(mug) 0.86. For this mug, the larger apparent size outweighs the new background: the pedestal, the floor, and the robot in RIGHT and BACK.

**But the inputs are shifted.** Robot-image embeddings are farther from the training embeddings (nearest-neighbor cosine 0.805 vs 0.908). Paired robot and protocol images of the same view have a mean cosine of only 0.79 (range 0.67–0.89). Policies read this 512-d embedding directly, so they see out-of-distribution states even when the class is right. Step 3 shows how they behave on these states.

**Limits.** This is one object instance in Normal light, so it is not a class-level accuracy estimate.

## Step 2: robot motion cost vs the v3 Euclidean movement cost

This step covers all 31,680 frozen v3 episodes: 11,880 from the benchmark and 19,800 from the final test. Each episode's view sequence is kept and re-costed with the 30 robot transitions measured in Isaac Sim. As a check, the v3 stored costs equal the robot's straight-line camera distance divided by the radius to within 5e-4, so the views match.

**How well the Euclidean measure tracks the robot cost (Spearman):**

| Level | Execution time | Joint path | Camera path |
| --- | --- | --- | --- |
| Per transition (30 robot moves) | **0.26** | 0.26 | 0.50 |
| Per episode (all episodes with ≥ 2 views) | 0.93 | 0.93 | 0.94 |

Per move, the Euclidean cost is a poor proxy. For example, CLOSER→LEFT and CLOSER→RIGHT have the same Euclidean cost (1.118 radii), but they take the robot 4.65 s and 2.53 s. Per episode it is a good proxy, because episode cost is dominated by the *number* of moves.

**Method comparison.** The table uses the final test, all three conditions and 19,800 episodes; decisions are unchanged. U_time replaces the Euclidean cost with execution time. Its weight is λ = 0.0108 per second, calibrated so that the average move costs the same as under 0.02 × Euclidean.

| Method | Accuracy | Views | v3 cost (radii) | Robot time (s) | Robot joint (rad) | Time per move (s) | U_v3 | U_time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| front_only | 0.753 | 1.00 | 0.000 | 0.00 | 0.00 | — | 0.7533 | 0.7533 |
| fixed_sequence | 0.878 | 3.05 | 1.829 | 3.11 | 3.63 | 1.51 | **0.8412** | **0.8444** |
| coverage | 0.863 | 3.19 | 4.024 | 5.37 | 6.17 | 2.45 | 0.7829 | 0.8056 |
| random | 0.880 | 3.26 | 3.099 | 5.74 | 6.58 | 2.55 | 0.8184 | 0.8186 |
| oracle | 0.842 | 2.02 | 1.126 | 2.04 | 2.16 | 1.99 | 0.8197 | 0.8203 |
| bc_full | 0.858 | 2.47 | 1.328 | 2.75 | 2.79 | 1.87 | 0.8316 | 0.8286 |
| ppo_bc | 0.821 | 2.09 | 0.819 | 1.63 | 1.61 | 1.49 | 0.8047 | 0.8036 |
| ppo_bc_nostop | 0.877 | 3.05 | 1.964 | 4.12 | 4.32 | 2.01 | 0.8374 | 0.8324 |
| ppo_scratch | 0.814 | 1.96 | 0.716 | 1.40 | 1.46 | 1.46 | 0.7998 | 0.7990 |
| ppo_scratch_nostop | 0.877 | 3.06 | 1.999 | 4.31 | 4.46 | 2.09 | 0.8374 | 0.8311 |

* **Rankings mostly hold.** Spearman between method rankings by U_v3 and by U_time is 0.95 on the final test and 0.98 on dev_test. The changes are small: on the final test, coverage moves up past ppo_bc and ppo_scratch and the two no-STOP PPO variants, which tie under U_v3, separate; on dev_test, the oracle moves to second. Full orders are in [report.json](results/r2_phase2/motion_cost/report.json).
* **Time per move differs a lot.** fixed_sequence follows the cheap robot chain FRONT→CLOSER→TOP→BACK, at 1.51 s per move. Coverage and random average about 2.5 s per move.
* **Learned policies use an expensive move.** CLOSER→LEFT is the robot's most expensive move at 4.65 s, yet it is 11–13% of the no-STOP PPO variants' moves ([transition_usage_final_test.csv](results/r2_phase2/motion_cost/transition_usage_final_test.csv)). They choose it because Euclidean cost rates it the same as CLOSER→RIGHT.

**Limits.** These costs belong to this robot placement: the base sits on the FRONT/LEFT diagonal, which makes LEFT moves long. Re-scoring keeps every decision fixed, so it does not show what a policy that knew the robot cost would do. That is left for the next phase.

## Step 3: closed-loop episodes with the robot

**Setup.** Seven frozen policies were run: the two rule-based baselines (fixed_sequence, coverage) and the seed-11 checkpoint of each learned method (bc_full, ppo_bc, ppo_bc_nostop, ppo_scratch, ppo_scratch_nostop). Each policy ran one live episode per start orientation, giving 70 episodes in total. Each policy runs in its own CPU worker through the existing `integration/live_policy.py` line protocol. The worker sees only the RGB image and the camera state, and it applies the unchanged v3 rule. The robot reaches every requested view by a planned motion executed under PhysX. Oracle was not run, because it needs privileged future views.

**Robot execution.** There were 210 robot moves in total: 131 inside episodes, plus the resets to FRONT and the repositioning between mug orientations. 0 moves failed, PhysX reported 0 robot–scene contacts, every move stayed within the joint limits, and the camera pose error after each move was at most 0.30 mm. All view configurations came from local refinement of the documented configurations.

| Policy | Correct | Views | Robot time (s) | Robot joint (rad) | v3 cost (radii) | Unresolved at end | Termination |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_sequence | 10/10 | 3.0 | 3.00 | 3.49 | 1.77 | 50% | 5 budget, 5 confidence |
| coverage | 10/10 | 3.8 | 6.95 | 8.09 | 5.07 | 90% | 9 budget, 1 confidence |
| bc_full:11 | 10/10 | 1.1 | 0.25 | 0.22 | 0.14 | 90% | 10 policy STOP |
| ppo_bc:11 | 10/10 | 1.8 | 1.57 | 2.20 | 1.13 | 80% | 8 policy STOP, 2 confidence |
| ppo_bc_nostop:11 | 10/10 | 3.6 | 7.17 | 9.46 | 4.06 | 80% | 8 budget, 2 confidence |
| ppo_scratch:11 | 10/10 | 2.8 | 3.83 | 4.97 | 2.57 | 70% | 4 budget, 3 confidence, 3 policy STOP |
| ppo_scratch_nostop:11 | 10/10 | 4.0 | 9.38 | 10.12 | 4.41 | 90% | 10 budget |

![Live episodes at start 0: the views each policy made the robot visit](results/r2_phase2/live_episodes/live_episodes_start00.png)

**Findings**
* **The loop works end to end.** Image → recognizer → policy → planned robot motion → new image ran for 70 episodes with no failure.
* **Every episode was correct (70/70).** This matches step 1: on robot images this mug is recognized from any single view. It is one object, so this is not an accuracy estimate.
* **Correct but not confident.** The final fused entropy ranged from 0.44 to 1.23 nats, mostly above the 0.7 stop threshold. The confidence stop therefore rarely fired, and 50–90% of episodes ended "unresolved". Episodes ended by policy STOP or by the four-view budget.
* **The same accuracy at very different robot cost.** Mean robot motion per episode ranged from 0.25 s (bc_full, which stops at FRONT in 9/10) to 9.38 s (ppo_scratch_nostop, which always uses all 4 views and usually visits LEFT, the robot's most expensive side). On this object, every view after FRONT added cost without changing the answer.
* **Policies behave differently on robot images than on the benchmark.** On the v3 final test, ppo_bc's most common move is FRONT→CLOSER (68% of its moves) and bc_full averages 2.5 views. On the robot, ppo_bc went FRONT→TOP in 8 of 10 episodes, and bc_full stopped at FRONT in 9 of 10. This is consistent with the embedding shift found in step 1, but 10 episodes per policy cannot establish the cause.

**Limits.** These are 10 orientations of one object, in Normal light only, with only the seed-11 checkpoints; there is no low light, no occlusion and no other objects. Robot time is simulated execution time for this placement.

## What this means for the next phase

1. **The frozen models transfer to the robot loop, with caveats.** Recognition on robot images was good for this mug, but the embedding shift and the under-confidence matter. Recalibrating the temperature on robot images, or more objects, would be needed before drawing accuracy conclusions.
2. **The Euclidean cost ranks methods acceptably but is wrong for individual moves** (Spearman 0.26). A cost-aware policy or oracle should use the robot's measured 6 × 6 cost matrix (`docs/results/r2/matrices_isaac/`). The concrete target is to avoid moves such as CLOSER→LEFT (4.65 s) when CLOSER→RIGHT (2.53 s) gives similar information.
3. **Stopping is where most of the robot cost is spent.** With confident-enough recognition, the stopping rule, not the view choice, decided whether an episode cost 0.25 s or 9.4 s.



## Reproduction

Run from the repository root. The Isaac stages need Isaac Sim 6.1 (`D:\IsaacSim\6.1.0`). The CPU stages need the repository requirements, and steps 1 and 3 also need the methodology-v3 output tree at the path above.

```powershell
# Step 1: render (Isaac Sim), then evaluate (CPU)
D:\IsaacSim\6.1.0\python.bat scripts\r2_recognizer_check.py render --output outputs\r2_phase2\recognizer_check
python scripts/r2_recognizer_check.py evaluate --output outputs/r2_phase2/recognizer_check --publish-results docs/results/r2_phase2/recognizer_check

# Step 2: CPU only (reads the v3 episodes and docs/results/r2/transitions_isaac.csv)
python scripts/r2_motion_cost_analysis.py --publish-results docs/results/r2_phase2/motion_cost

# Step 3: Isaac Sim driver; one CPU worker process per policy (default worker Python: miniconda)
D:\IsaacSim\6.1.0\python.bat scripts\r2_live_robot_episodes.py --output outputs\r2_phase2\live_episodes --publish-results docs\results\r2_phase2\live_episodes

# Tests
python -m pytest tests/test_r2_phase2.py tests/test_robot_arm.py -q
```

The rendered images, per-episode images and logs stay in `outputs/r2_phase2/`, which is git-ignored. Only small CSV/JSON summaries and two contact sheets are committed.
