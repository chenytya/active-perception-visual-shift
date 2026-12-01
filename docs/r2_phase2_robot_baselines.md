# R2 Phase 2 report: robot baseline validation

**Question.** Do the frozen Methodology v3 recognizer and view-selection models work on the Franka Panda eye-in-hand camera, and what do the baselines cost in robot execution?

**Answer.** Yes. The closed loop ran for all 245 planned episodes with no motion failure and no collision. Accuracy on the robot matches the offline benchmark on the same objects and orientations. The main costs are over-moving and under-confident recognition, described below.

Nothing was trained or modified. Results: [results/r2_phase2_baselines/](results/r2_phase2_baselines/). Earlier Phase 2 groundwork (single-mug recognizer check, motion-cost re-scoring) is in [r2_phase2_motion_cost.md](r2_phase2_motion_cost.md) and is reused here, not repeated.

## Setup

| Item | Value |
| --- | --- |
| Models | Frozen v3 ResNet18 with temperature 1.330, Full BC seed 11 and PPO-BC-NoSTOP seed 11. Paths and SHA-256 are taken from the v3 `selection_frozen.json` and verified at load. |
| Rule | Unchanged v3: FRONT first, mean fusion, confidence stop at entropy ≤ 0.7 after ≥ 2 views, at most 4 views (`integration/live_policy.py`). |
| Baselines | FRONT only, Random (same per-scene seed as the v3 benchmark, policy seed 11), Fixed sequence (CLOSER, TOP, BACK), Full BC, PPO-BC-NoSTOP. |
| Objects | The 12 v3 `dev_test` instances: 6 classes × 2, disjoint from every training and selection role, USD checksums verified. |
| Orientations | The dataset's own starts 0–3 of each instance. The robot rotates the object by −yaw; the dataset rotates the camera ring by +yaw. |
| Scene | Phase 1 Panda scene, Normal light, dataset render settings (512 × 512, anti-aliasing off, auto-exposure off). |
| Object size | Each object is scaled so its largest dimension is 0.117 m, the YCB mug's size. The view radius stays 0.351 m (3.0 × size). The dataset uses 4.0–5.4 × size, so objects appear larger on the robot. |

Every method sees the same objects, orientations and scene. All runs were made on 2026-11-22 with Isaac Sim 6.1.0; each stage's `run_manifest` in `report.json` records the checkpoints, seeds and config hashes. Code provenance is described under "Verification and provenance" below.

## Completed experiments

| Stage | Planned | Executed |
| --- | --- | --- |
| Smoke (YCB mug, 5 baselines) | 5 | 5 |
| Pilot (12 objects × 1 orientation; 48 active-policy + 12 FRONT-only) | 60 | 60 |
| Extended (12 objects × 4 orientations; 192 active-policy + 48 FRONT-only, pilot included) | 240 | 240 |

No experiment was blocked.

## Reachability and collision safety of the new objects

All 12 objects passed ([objects.csv](results/r2_phase2_baselines/objects.csv)):

- **Reachability.** All six views of every object were reached by local refinement of the Phase 1 joint configurations. No global IK fallback was needed, and IK residuals were below 0.1 mm.
- **Clearance at the views.** The sphere model kept 0.040–0.053 m of clearance at every view, against a 0.02 m margin.
- **Planner object model.** Each object is a vertical cylinder whose radius is the largest distance of any mesh point from the rotation axis, with a 0.065 m floor. It therefore covers the object at every orientation.
- **Execution over all 245 episodes (349 robot moves):**

| Check | Result |
| --- | --- |
| Failed plans | 0 |
| PhysX robot–scene contacts | 0 |
| Joint-limit violations | 0 |
| Minimum planned clearance | 0.0204 m |
| Maximum camera position error after a move | 0.29 mm |
| Maximum joint tracking error | 0.014 rad |
| Moves that needed the RRT-Connect planner | 33% |

## Results: extended validation (48 episodes per method)

| Method | Accuracy | Views | Joint path (rad) | Motion success | Termination |
| --- | --- | --- | --- | --- | --- |
| FRONT only | 0.917 (44/48) | 1.00 | 0.00 | 100% | 48 policy stop |
| Random | 0.938 (45/48) | 3.23 | 6.30 | 100% | 29 budget, 19 confidence |
| Fixed sequence | **1.000** (48/48) | 2.83 | 3.03 | 100% | 19 budget, 29 confidence |
| Full BC | 0.938 (45/48) | 1.73 | 2.13 | 100% | 42 policy stop, 4 confidence, 2 budget |
| PPO-BC-NoSTOP | **1.000** (48/48) | 3.29 | 7.51 | 100% | 31 budget, 17 confidence |

No episode ended in a motion failure.

### Timing (mean seconds per episode)

Simulated time and wall-clock time are different clocks and are reported separately.

| Method | Planned motion (sim) | Executed motion (sim) | Execution (wall) | Planning (wall) | Inference (wall) | Rendering (wall) | Total (wall) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FRONT only | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.17 | 0.22 |
| Random | 5.26 | 5.80 | 3.84 | 0.25 | 0.08 | 1.13 | 5.40 |
| Fixed sequence | 2.33 | 2.79 | 1.84 | 0.05 | 0.07 | 1.00 | 3.05 |
| Full BC | 1.79 | 1.98 | 1.31 | 0.10 | 0.04 | 0.65 | 2.15 |
| PPO-BC-NoSTOP | 6.22 | 6.81 | 4.50 | 0.40 | 0.08 | 1.39 | 6.47 |

- **Planned motion (sim).** Duration of the time-parameterized trajectories.
- **Executed motion (sim).** Simulated seconds the PhysX execution took, including settling at the goal. This is the robot motion time.
- **Execution (wall).** Wall-clock seconds the simulator needed to run that motion. The simulation ran faster than real time, so this is smaller than the simulated value.
- **Planning (wall).** Path planning, time parameterization and the dense collision re-check.
- **Inference (wall).** Measured in the worker: image load, ResNet18 and the policy, on the CPU.
- **Rendering (wall).** Producing the RGB image in the simulator. A real camera does not have this cost.
- **Total (wall).** The whole episode loop, which also includes saving images, process communication and reading back the camera pose.
- **Estimated task time.** `policy_summary.csv` also has `estimated_task_time_s` = executed motion (sim) + planning (wall) + inference (wall). It estimates a real system's task time and mixes the two clocks; it was called "task completion time" in the first version of this report. Robot motion dominates it.
- **Pilot and smoke.** The pilot (12 per method) shows the same pattern: FRONT only and Full BC 11/12, the other three 12/12. The smoke stage was 5/5.

### Robot versus the offline benchmark, paired on object, orientation and method

| Method | Offline accuracy | Robot accuracy | Offline views | Robot views | Offline final entropy | Robot final entropy | Same view sequence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FRONT only | 0.917 | 0.917 | 1.00 | 1.00 | 0.45 | 0.67 | 100% |
| Random | 0.958 | 0.938 | 2.60 | 3.23 | 0.53 | 0.87 | 54% |
| Fixed sequence | 1.000 | 1.000 | 2.31 | 2.83 | 0.40 | 0.75 | 71% |
| Full BC | 0.938 | 0.938 | 2.04 | 1.73 | 0.42 | 0.79 | 15% |
| PPO-BC-NoSTOP | 0.958 | 1.000 | 2.31 | 3.29 | 0.41 | 0.88 | 25% |

"Offline" is the frozen v3 benchmark's own episode for the same 48 object–orientation pairs, with a free camera and dataset renders. Accuracy transfers. Confidence does not: final entropy on the robot is 0.2–0.5 nats higher.

## Analysis

**Recognition failures** ([recognition_failures.csv](results/r2_phase2_baselines/recognition_failures.csv)).
- All 10 wrong episodes are laptops. The other five classes were 40/40 for every method ([per_class.csv](results/r2_phase2_baselines/per_class.csv)).
- The laptops are mistaken for mug (7) or camera (3), with low confidence (0.38–0.62).
- The failing methods are the ones that see few or poorly chosen views: FRONT only (4), Random (3) and Full BC (3). Fixed sequence and PPO-BC-NoSTOP were 8/8 on laptops; both usually include CLOSER.
- In the pilot, one failing start shows the second laptop with its lid seen from behind ([objects_front_closer.png](results/r2_phase2_baselines/objects_front_closer.png)).
- In 4 of the 6 active-policy failures, the fused prediction was correct at some point and a later view made it wrong.

**Viewpoint efficiency** ([efficiency.csv](results/r2_phase2_baselines/efficiency.csv)).
- **Most moves came after the prediction was already stable.** 87–97% of moves, and 89–96% of robot time, came after the fused prediction had reached its final value.
- **This is a retrospective measure, and these moves were not necessarily unnecessary.** Whether a prediction will stay the same is known only after the episode ends. At the time of each move the policy could not tell, and in most of these episodes the belief was still above the 0.7-nat stop threshold, so the frozen rule required more evidence. A later view can also confirm a correct belief or let the confidence stop fire. The number is an upper bound on what a perfect stopping rule could save on these episodes, not a count of mistakes.
- **Extra views rarely fix an error.** Compared with FRONT only on the same scene, extra views corrected 4 errors each for Fixed sequence and PPO-BC-NoSTOP, 2 for Random and 1 for Full BC.
- **The confidence stop fires less on the robot.** Because entropy stays above 0.7 more often, episodes run longer than offline: 3.29 vs 2.31 views for PPO-BC-NoSTOP and 2.83 vs 2.31 for Fixed sequence.
- **Fixed sequence is the cheapest way to reach 100%.** Its chain FRONT→CLOSER→TOP→BACK uses only short robot moves: 1.52 s per move, no move over 4 s and no RRT detour. PPO-BC-NoSTOP reaches the same accuracy at 2.4× the robot time: 2.97 s per move and 33 moves over 4 s, many of them to or from LEFT.
- **Full BC stops early.** It ended by its own STOP in 42 of 48 episodes, and its view sequence matched the offline one in only 15% of episodes.

**Robot execution issues.** None occurred: no failed plan, contact or joint-limit violation, and the camera pose error after every move was at most 0.3 mm. Two cost observations: a third of the moves needed an RRT detour, and moves involving LEFT are slow because the base sits on the FRONT/LEFT diagonal.

## Verification and provenance

After the first version of this report, the implementation was reviewed and the results were re-checked against the original per-episode logs. Nothing was re-run: no confirmed issue invalidates the 245 episodes.

**Verified from the logs** (`python scripts/r2_robot_baselines.py verify`, [verification.json](results/r2_phase2_baselines/verification.json)):
- **Logs available.** All 245 `episode.json` files and all 594 images are present. Their checksums are in [episode_log_checksums.json](results/r2_phase2_baselines/episode_log_checksums.json), and the files were not modified.
- **Exact replay.** Every episode was replayed from its saved images with freshly loaded frozen models. Probabilities, entropy, predictions, chosen actions and termination reasons reproduce exactly for all 594 observations (maximum probability difference 0).
- **Consistent loop.** In every episode the views start at FRONT, never repeat and stay within four; each move goes from the observed view to the chosen action and the next observation is at that view; and the termination reason equals the v3 rule applied to the logged entropy and view count.
- **Published numbers.** Accuracy, views, executed motion time, joint path, motion success and termination counts were recomputed by separate code and match the published table for all 15 rows.
- **Robot state.** 349 moves, 0 failed, 0 PhysX contacts, 0 joint-limit violations, and a minimum planned clearance of 0.0204 m.

**Fixed in the code** (none of these changed any of the 245 episodes, because no move failed in them):
- **Motion failures.** A failed move used to be logged while the episode continued. An episode now ends at once on a planning failure, execution error, contact, joint-limit violation, failure to settle or camera pose error. It is logged with `termination_reason = motion_failure`, `status = failed` and the failure kind, it never counts as correct, and the arm is reset before the next episode.
- **Move success.** A move now also fails if the arm does not settle, ends outside the pose tolerance, or its measured path intersects the sphere model.
- **Resuming.** A run now writes a provenance fingerprint (model hashes, seeds, protocol constants, scene and asset configuration, and hashes of the code files) and refuses to add episodes to a folder whose fingerprint differs or is missing.
- **Object yaw.** The environment now checks that rotating an object leaves its vertical extent unchanged.

**Provenance of the existing runs** ([provenance.json](results/r2_phase2_baselines/provenance.json)):
- **Machine-verifiable.** The checkpoint and calibration hashes recorded by the runs equal the files on disk and the v3 freeze, and the logged decisions replay exactly with them.
- **Not machine-verifiable.** The runs recorded git commit `2fa408c`, the parent commit, because the code was uncommitted when they ran. That working tree was committed as `079f227`. The report stage's CSV writer was fixed between the runs and that commit; the episode code was not edited. This rests on the session record. The backfilled fingerprint uses the code at `079f227`.

**Not verifiable from the logs:**
- **Executed paths.** The runs did not save measured joint trajectories, so the executed paths cannot be re-checked against the sphere model. The supporting evidence is indirect: the tracking error was at most 0.014 rad against a 0.02 m planning margin, and PhysX reported no contact. New runs log the executed-path clearance.
- **Rendering.** The images cannot be re-rendered bit-identically, so the replay verifies everything downstream of the saved images, not the rendering itself.

## Limitations

- **Camera pose at capture.** The pose error measured when each image was taken was at most 1.7 mm and 0.67° (median 0.08 mm; 1.9% of images above 0.5 mm). This is larger than the error right after a move (0.3 mm) because the arm drifts slightly during render updates. It is within the 5 mm / 1° tolerance.

- **Sample size.** 48 episodes per method, from 12 objects × 4 orientations. One episode is 2 percentage points, so the accuracy differences between methods are not statistically established. The four orientations of an object are not independent samples.
- **Seeds.** One policy seed (11) per learned method.
- **Conditions.** Normal light only; low light and partial occlusion were not run.
- **Object scale.** Objects are scaled to 0.117 m and viewed at 3.0 × size, closer than the dataset's 4.0–5.4 ×. This helps recognition (as in the single-mug check) and is not the dataset's framing.
- **Selection history of the objects.** `dev_test` was used repeatedly during v3 development as an evaluation benchmark, though never for training or selection.
- **Simulation only.** Robot time is simulated execution time for this robot placement, with conservative rest-to-rest timing. The camera body has no physics collider.
- **Not done, by scope.** No STOP/NoSTOP study (R3), no new algorithm and no retraining.

## Demo video

`scripts/r2_record_demo.py` records a real closed-loop episode per policy, with the same worker and rule as the baseline runs. The recorded demo shows Fixed Sequence and PPO-BC-NoSTOP on the second held-out laptop at orientation 0. Both start from a wrong belief at FRONT (mug, p ≈ 0.6–0.7) and end correct after four views: FRONT > CLOSER > TOP > BACK and FRONT > CLOSER > LEFT > TOP. There were 0 failed moves. The 44-second demonstration video is archived outside this public release. In the third-person view, a cyan marker shows where the eye-in-hand camera is mounted, an arrow shows its viewing direction and thin lines show its view cone; they are drawn from the measured joint state, so they follow the arm, and they are a 2-D overlay that adds nothing to the simulated scene. Regenerate it with:

```powershell
D:\IsaacSim\6.1.0\python.bat scripts\r2_record_demo.py --output outputs\r2_phase2_demo
ffmpeg -y -framerate 30 -i outputs/r2_phase2_demo/frames/frame_%05d.png -c:v libx264 -pix_fmt yuv420p -crf 20 outputs/r2_phase2_demo/r2_phase2_policy_demo.mp4
```

Frame capture adds render updates during motion, so the video's timing is illustrative; the metrics above come from the baseline runs.

## Reproduction

```powershell
D:\IsaacSim\6.1.0\python.bat scripts\r2_robot_baselines.py run --stage smoke
D:\IsaacSim\6.1.0\python.bat scripts\r2_robot_baselines.py run --stage pilot
D:\IsaacSim\6.1.0\python.bat scripts\r2_robot_baselines.py run --stage extended     # reuses the pilot episodes
python scripts/r2_robot_baselines.py report --publish-results docs/results/r2_phase2_baselines
python -m pytest tests/test_r2_robot_baselines.py tests/test_r2_phase2.py -q
```

The stages need Isaac Sim 6.1, the v3 output tree (`D:\robot_rl\YCB_Camera_Demo\outputs\methodology_v3_formal_20261020`) and the asset bundle (`D:\robot_rl\YCB_Camera_Demo\assets`). Complete per-episode logs are in `outputs/r2_phase2_baselines/` (git-ignored, 46 MB): every image, per-step probabilities, entropy, action, move record and timings in `episodes/<instance>/start_XX/<method>/episode.json`. The committed `episodes.csv` has one row per episode.
