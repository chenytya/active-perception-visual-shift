# R2 Phase 3, stage 1: tabletop environment generalization — results

**Result: the three pedestal sizes (T0, T1-A, T1-B) are fully feasible for all 12 objects. The standard worktable (T2) is fully feasible for 11 of 12 objects; for one bowl the CLOSER view misses the 0.02 m collision margin by 0.1 mm.** Every planned transition that was executed succeeded, with no PhysX contact.

The original development plan and acceptance criteria are archived outside this public release. This stage changes only the tabletop size. No recognizer or policy was run, and no model was retrained.

## What was run

| Item | Status |
| --- | --- |
| Four tabletop configurations, support check, view and transition records, logging, visibility, classification, provenance | Implemented |
| 26 new tests; full suite `pytest -q`: 570 passed, 1 skipped | CPU-tested |
| 48 environment-object configurations: 287 valid views, 1,430 planned transitions | Isaac Sim, planned |
| 1,430 transitions executed with the existing controller; 460,549 physics steps recorded | Isaac Sim, executed |
| All 1,430 executed trajectories present with matching row counts and checksums | Verified from saved logs |
| Recognition, BC/PPO closed loop, other object yaws, other placements, heights or base poses | Not tested |

- **Run identity.** Commit `67a4123`, clean working tree, Isaac Sim 6.1.0 (rc.26), provenance fingerprint `1ed7369ac624…`. Two processes ran side by side (T0 + T1-A, T1-B + T2), about 53 minutes each, with no run error.
- **Raw logs** (716 MB) are in `outputs/r2_phase3_tabletop/` and are not committed. Their checksums are in [raw_log_checksums.json](results/r2_phase3_tabletop/raw_log_checksums.json).
- **Published tables and figures** are in [results/r2_phase3_tabletop/](results/r2_phase3_tabletop/).

## Feasibility comparison

| | T0 | T1-A | T1-B | T2 |
| --- | --- | --- | --- | --- |
| Tabletop (X × Y, m) | 0.13 × 0.13 | 0.20 × 0.20 | 0.26 × 0.26 | 0.40 × 0.30 |
| Objects supported | 12/12 | 12/12 | 12/12 | 12/12 |
| Fully feasible | 12 | 12 | 12 | 11 |
| Partially feasible | 0 | 0 | 0 | 1 |
| Execution failure / not verified | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Views with valid IK and clearance | 72/72 | 72/72 | 72/72 | 71/72 |
| Objects with all six views | 12/12 | 12/12 | 12/12 | 11/12 |
| Transitions planned | 360/360 | 360/360 | 360/360 | 350/360 |
| Transitions executed successfully (of attempted) | 360/360 | 360/360 | 360/360 | 350/350 |
| Planner: direct / RRT-Connect | 216 / 144 | 188 / 172 | 186 / 174 | 162 / 188 |
| PhysX robot-scene contacts | 0 | 0 | 0 | 0 |
| Minimum world clearance, planned / executed (m) | 0.0201 / 0.0200 | 0.0200 / 0.0198 | 0.0205 / 0.0203 | 0.0200 / 0.0199 |
| Minimum self clearance, planned / executed (m) | 0.0249 / 0.0250 | 0.0249 / 0.0250 | 0.0249 / 0.0250 | 0.0249 / 0.0250 |
| Joint path, mean / median (rad) | 2.95 / 2.67 | 2.95 / 2.67 | 2.96 / 2.71 | 3.06 / 2.75 |
| Robot motion time, mean / median (sim s) | 2.63 / 2.52 | 2.66 / 2.53 | 2.67 / 2.60 | 2.78 / 2.65 |
| Visibility checks passed | 72/72 | 72/72 | 72/72 | 71/71 |

Source: [environment_summary.csv](results/r2_phase3_tabletop/environment_summary.csv) and [analysis.json](results/r2_phase3_tabletop/analysis.json).

![Feasibility class per environment](results/r2_phase3_tabletop/figures/feasibility_by_environment.png)

## Six-view reachability

| Environment | FRONT | LEFT | RIGHT | TOP | BACK | CLOSER |
| --- | --- | --- | --- | --- | --- | --- |
| T0 | 12 | 12 | 12 | 12 | 12 | 12 |
| T1-A | 12 | 12 | 12 | 12 | 12 | 12 |
| T1-B | 12 | 12 | 12 | 12 | 12 | 12 |
| T2 | 12 | 12 | 12 | 12 | 12 | **11** |

Objects (of 12) with a valid collision-free configuration. Per-object records are in [view_reachability.csv](results/r2_phase3_tabletop/view_reachability.csv).

- **The one failure.** T2, bowl `…1aea27`, CLOSER: `collision_failure`. The view is kinematically reachable (37 IK solutions), but none keeps the 0.02 m world margin. The best one is 0.0199 m from the tabletop, with the camera body closest. The margin was not relaxed, so the view and its 10 transitions are recorded as failed.
- **CLOSER is the view the tabletop constrains.** Its camera is 0.176 m from the object center, at the object's center height. On T2 the table edge is 0.15 m from the center, so the camera body hangs just outside and above the table edge. The lower the object, the lower the camera.

  | Minimum CLOSER clearance (m) | T0 | T1-A | T1-B | T2 |
  | --- | --- | --- | --- | --- |
  | Over the valid views | 0.040 | 0.040 | 0.038 | 0.020 |
  | Bowl `…d9846c` (height 0.039 m) | 0.041 | 0.041 | 0.039 | 0.0204 |
  | Bowl `…1aea27` (height 0.036 m) | 0.040 | 0.040 | 0.038 | 0.0199 (fails) |

- **The other five views are not affected.** Their clearance at the view is the same on all four tabletops (0.074–0.103 m, set by the object or the robot mount).
- **No IK configuration changed.** All 287 valid views use the documented Phase 2 configuration, refined locally; the joint values are identical on every tabletop. The global IK search ran only for the failed view.

![Six-view reachability](results/r2_phase3_tabletop/figures/view_reachability.png)

## The 30 directed transitions

- **Planning.** Every transition between two valid views was planned: 1,430 of 1,440. The 10 that were not planned all start or end at the infeasible CLOSER view on T2.
- **Execution.** All 1,430 planned transitions were executed and passed every criterion: no execution error, no PhysX contact, joint limits respected, arm settled, final camera pose within tolerance, measured path clear of the sphere model.
- **Directions differ.** The matrices are not symmetric; for example on T0, LEFT → CLOSER takes 5.1 s and CLOSER → LEFT 4.5 s.

![Transition execution success](results/r2_phase3_tabletop/figures/transition_execution_success.png)

![Mean executed motion time](results/r2_phase3_tabletop/figures/transition_motion_time.png)

Matrices per environment (planning success, execution success, motion time, planned duration, joint path, minimum executed clearance) are in [motion_cost_matrices/](results/r2_phase3_tabletop/motion_cost_matrices/). Per-transition rows are in [transition_summary.csv](results/r2_phase3_tabletop/transition_summary.csv).

## Planned versus executed safety

| | T0 | T1-A | T1-B | T2 |
| --- | --- | --- | --- | --- |
| Executed transitions with a verified measured trajectory | 360 | 360 | 360 | 350 |
| Recorded physics steps | 113,612 | 114,849 | 115,366 | 116,722 |
| Largest drop, executed below planned world clearance (mm) | 0.34 | 0.37 | 0.35 | 0.96 |
| Transitions with a sample below the 0.02 m planning margin | 1 | 3 | 0 | 1 |
| Executed minimum closest to the table (transitions) | 26 | 81 | 146 | 234 |
| Maximum joint tracking error (rad) | 0.014 | 0.019 | 0.036 | 0.082 |
| Transitions with tracking error above 0.02 rad | 0 | 0 | 6 | 15 |
| Maximum final camera pose error | 0.34 mm / 0.06° | 0.34 mm / 0.06° | 0.28 mm / 0.06° | 0.37 mm / 0.06° |

- **The executed path follows the plan.** The executed clearance was computed from every recorded physics step, separately from the planned clearance. It never fell below 0.0198 m, and never more than 1 mm below the planned value.
- **Five transitions dip under the planning margin, by at most 0.2 mm.** This is tracking error using part of the margin. The Phase 2 criterion for an executed path is no intersection with the sphere model (clearance ≥ 0), so these pass. They are listed in `transition_summary.csv` (`executed_samples_below_world_margin`).
- **Tracking error grows with the table size.** The maximum is 0.014 rad on T0, as in Phase 2, and 0.082 rad on T2. The large values occur mid-path on multi-segment RRT-Connect trajectories (LEFT → RIGHT and LEFT → FRONT on T2); the worst sample has 0.064 m of clearance. They did not cause a failure, but they are the reason the controller should be watched in the next stage.
- **The table becomes the nearest obstacle.** On T0 the object is the closest obstacle in most transitions. On T2 the tabletop is closest in 234 of 350.
- **The kinematic model matches the simulator.** The simulator's end-effector pose and forward kinematics of the measured joints differ by at most 1.1 µm over all recorded steps.

![Planned versus executed clearance](results/r2_phase3_tabletop/figures/planned_vs_executed_clearance.png)

## Motion cost across environments

Like-for-like comparison, using only transitions that also exist on T0:

| | T1-A | T1-B | T2 |
| --- | --- | --- | --- |
| Transitions compared | 360 | 360 | 350 |
| Mean joint path vs T0 (rad) | 2.948 vs 2.952 | 2.957 vs 2.952 | 3.064 vs 2.958 |
| Mean robot motion time vs T0 (sim s) | 2.659 vs 2.630 | 2.671 vs 2.630 | 2.779 vs 2.630 |
| Change in motion time | +1.1% | +1.5% | +5.7% |

Because no IK configuration changed, every difference comes from the planner reacting to the larger table. Split by planner method on T0 → on this table:

| Group | T1-A | T1-B | T2 |
| --- | --- | --- | --- |
| Direct → direct (identical path and time) | 188 | 186 | 162 |
| Direct → RRT-Connect | 28 | 30 | 48 |
| — mean change | +0.06 rad, +0.29 s | +0.12 rad, +0.32 s | +0.12 rad, +0.35 s |
| RRT-Connect → RRT-Connect | 144 | 144 | 140 |
| — identical path | 78 | 19 | 0 |
| — mean change | −0.02 rad, +0.02 s | −0.01 rad, +0.04 s | +0.22 rad, +0.25 s |
| — range of path change (rad) | −1.05 to +1.72 | −1.71 to +1.17 | −1.93 to +1.64 |

- **Direct paths that stay direct cost exactly the same.** The tabletop only reduces their clearance.
- **Direct paths that the table blocks get a short detour.** The path grows little, but the time grows by about 0.3 s, because the trajectory stops at each intermediate waypoint.
- **RRT-Connect paths change in both directions.** A different obstacle changes which random samples are accepted, so single transitions get up to 1.9 rad shorter or longer. With one planner seed this spread is planner behavior, not a property of the tabletop; only the mean shift on T2 (+0.22 rad) points to the geometry.
- **Planning stays cheap.** Mean planning wall time is 0.13–0.18 s per transition, maximum 0.98 s. Wall-clock values were measured with two processes running at once.

![Motion cost per environment](results/r2_phase3_tabletop/figures/motion_cost_by_environment.png)

## Camera and visibility

- **Images.** 1,717 eye-in-hand images were saved with their camera pose: 287 at the view verification and 1,430 after executed transitions.
- **Camera pose at capture.** Median error 0.07 mm; maximum 2.2 mm and 0.38°, within the 5 mm / 1° tolerance. As in Phase 2, the maximum is larger than right after a move (0.37 mm) because the arm drifts slightly during render updates.
- **Geometric check (no image).** In all 287 views the object center, the whole bounding box and 100% of the projected silhouette are inside the image. No line of sight to the object passes through the table box or the robot's collision spheres.
- **Image-based check.** In all 287 views at least 97.9% of the pixels that show the object when it is rendered alone also show it in the full scene. Neither the tabletop nor the robot hides the object in any environment.
- **Why the reference render is needed.** Some assets do not render from every side: one laptop shows 78% of its silhouette from LEFT, on every tabletop including T0. Compared with the object rendered alone, that view is at least 99.7% unobstructed on every tabletop.
- **What does change in the image.** A larger tabletop fills more of the lower image and replaces the floor behind the object's base (figure below). Whether this affects recognition was not tested here.

![Representative scenes](results/r2_phase3_tabletop/figures/representative_scenes.png)

Rows: T0, T1-A, T1-B, T2 with the same mug. Columns: third-person view with overlays (camera mount and viewing direction, target object, the six views, executed camera paths out of FRONT), then the eye-in-hand image at FRONT, CLOSER and TOP.

## Object support

- **All 48 placements are supported.** The support region is on the tabletop, the bounding-box center is above it, the bottom is at 0.30 m (error below 0.1 mm) and nothing intersects other scene geometry.
- **Margins to the table edge.** The smallest support margin is 6.5 mm on T0, 41.5 mm on T1-A, 71.5 mm on T1-B and 91.9 mm on T2. No object overhangs at the asset pose.
- **A property of the reference pedestal.** If the object is rotated about the vertical axis, the support region of both laptops can reach past the T0 edge, by up to 12.8 mm. Phase 2 rotated objects on this pedestal as static colliders, so it had no effect there. On T1-A and larger the margin is positive for every yaw (at least 22 mm).
- **Limits of this check.** It is geometric. The assets carry no mass data and the objects are static colliders, so stability under contact was not simulated.

Per-object records (asset path and checksum, scale, pose, bounds, center, view radius, collision cylinder, support) are in [objects.csv](results/r2_phase3_tabletop/objects.csv).

## Geometry consistency and T0 regression

- **One tabletop in three places.** In all 48 configurations the table prim's bounds read back from the simulator equal the planner's box obstacle and the configuration, and the prim carries a PhysX collider.
- **PhysX positive control.** On T1-A, T1-B and T2 the arm was driven into the part of the tabletop that the Phase 2 pedestal does not have; PhysX reported 126–152 touching contacts with the table prim. On T0 the control motion hit the object first (86 contacts with the object collider), so it confirms contact detection but not the T0 table collider.
- **T0 reproduces Phase 2.** The 340 episode moves logged by the Phase 2 runs were matched to the same object and directed transition on T0. The planner method is the same in all 340. The joint path differs by 0.0002 rad on average (maximum 0.008 rad), and the executed time by a median of 0.008 s (maximum 0.42 s). Phase 2 moves start from the measured state after the previous move, which explains the small differences. The Phase 2 logs were only read.

## Failures

| Environment | Stage | Type | Count |
| --- | --- | --- | --- |
| T2 | view | `collision_failure` | 1 |
| T2 | transition blocked by that view | `collision_failure` | 10 |

No object-support, IK, joint-limit, planning, execution, contact, pose-tolerance or visibility failure occurred. Records are in [failure_summary.csv](results/r2_phase3_tabletop/failure_summary.csv).

## Limitations

- **One object yaw.** Images, visibility and the yaw-0 support margin were measured at the asset pose. Reachability and collision results hold for every yaw, because the planner's object cylinder covers all of them.
- **One placement, height and robot base.** The object is at the table center, the top at 0.30 m and the base pose is the Phase 2 pose. Off-center placement was not evaluated.
- **Transitions start at rest at the source view.** Each transition was tested alone from the validated source configuration, not chained as in an episode.
- **One planner seed.** RRT-Connect results for a single transition depend on the seed; only aggregate differences are interpreted.
- **T0 contact control.** It did not reach the table (see above). The T0 table is the Phase 2 geometry, which Phase 1 tested with its own positive control.
- **Visibility estimates.** Robot obstruction from collision spheres is an upper estimate. The image-based check depends on a pixel-difference threshold; for objects that look like the floor when rendered alone, fewer pixels enter the comparison (as few as 32% of the silhouette from TOP).
- **Wall-clock times** were measured with two simulator processes running at once. Simulation times are not affected.
- **12 development objects.** The locked final test was not used.

## Recommendations for the closed-loop stage

1. **T0, T1-A and T1-B can proceed as they are.** All six views and all 30 transitions are valid and executed for all 12 objects.
2. **T1-B is the most useful enlarged pedestal.** It is the largest table with every view valid, and its smallest CLOSER clearance (0.038 m) is close to the reference (0.040 m).
3. **T2 can proceed with one known exception.** CLOSER is infeasible for bowl `…1aea27` and has only 0.4 mm to spare for the other bowl. With the Phase 2 failure rule, a policy that chooses CLOSER for that object ends the episode as a motion failure; this should be reported, not hidden by removing the object.
4. **Do not relax the margin to recover T2.** If full feasibility on a worktable is needed, change the scene in a separate, documented step — for example the object placement or the CLOSER distance — and re-run this validation.
5. **Watch tracking error on T2.** It is the one execution metric that degrades with the table size.
6. **Check recognition on the larger tables first.** The images change (more table in view); a recognizer-only check on the saved images is cheaper than a closed-loop run and was deliberately not part of this stage.

## Reproduce

```
D:\IsaacSim\6.1.0\python.bat scripts\r2_phase3_tabletop_feasibility.py run
python scripts/r2_phase3_tabletop_feasibility.py report --publish-results docs/results/r2_phase3_tabletop
python scripts/r2_phase3_tabletop_analysis.py
python -m pytest tests/test_r2_phase3_tabletop.py -q
```

`r2_phase3_tabletop_analysis.py` was added after the run. It only reads the published tables and the Phase 2 move logs, and it is not part of the run's provenance fingerprint. In the published `geometry_vs_ik_effects.csv`, the group "same endpoints, same planner method" includes RRT-Connect paths that differ; `analysis.json` splits it by planner method as shown above.
