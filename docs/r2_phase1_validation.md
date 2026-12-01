# R2 Phase 1 validation: six-view eye-in-hand Franka Panda

This document records what was run, what each run showed, what was not run, and the known limitations. The system design is in [r2_phase1_robot_arm.md](r2_phase1_robot_arm.md). The result files are in [results/r2/](results/r2/).

**Run environment.** The runs used Isaac Sim 6.1.0 standalone (`6.1.0-rc.26+release.49347`) on Windows 11 Pro with an NVIDIA RTX 5070 Ti, headless RTX rendering and PhysX at 120 Hz. The CPU tests ran under Python 3.13.5 with NumPy 2.2.6 and pytest 9.0.3. The recorded runs used code commit `a64da69` on `feature/r2-arm-motion` and were made on 2026-11-19.

## Status at a glance

| Capability | Implemented | CPU-tested | Verified in Isaac Sim |
| --- | --- | --- | --- |
| Six view targets: camera pose (USD and optical) → hand pose → base frame | yes | yes | yes. Measured camera prim pose error ≤ 0.07 mm / 0.005° at all six views |
| Panda FK, Jacobian, joint limits | yes | yes (DH cross-check, finite differences) | yes. FK vs simulated `panda_hand` ≤ 7e-7 m / 5e-5°; simulated joint limits equal the URDF limits |
| IK for all six views (collision-free, ≥ 0.1 rad from limits) | yes | yes | yes. 6/6, with residual ≤ 6.6e-5 m / 0.005° |
| Sphere collision checker (world + self) | yes | yes | Applied to planned and measured paths. PhysX contacts give independent checks. |
| Direct / RRT-Connect planning with dense re-validation | yes | yes (30/30 transitions, obstacle detour test) | yes. 30/30 |
| Trajectory timing within velocity and acceleration limits | yes | yes | yes. Executed on the articulation |
| Execution (PD + velocity feed-forward + gravity compensation) | yes | yes (fake robot) | yes. Tracking ≤ 0.014 rad, final ≤ 5e-4 rad |
| PhysX robot–scene contact monitoring | yes | — (simulator only) | yes. 0 contacts over 30 transitions; positive control detected 76 contacts |
| RGB capture at reached views | yes | camera geometry only (projection and occlusion test) | yes. 6 view images plus 30 arrival images |
| 6 × 6 motion-cost and success matrices | yes | yes | yes. [results/r2/matrices_isaac/](results/r2/matrices_isaac/) |
| Recognition / BC / PPO on robot images | not in scope | — | **NOT RUN** |

## CPU tests executed

`python -m pytest tests/test_robot_arm.py -q` gave **22 passed, 1 skipped**. The skipped test is the opt-in Isaac Sim test, which CI does not run. The full suite, `python -m pytest -q`, gave **524 passed, 1 skipped**. All 502 tests that existed before R2 still pass, and the one skip is the opt-in Isaac test.

| Group | Tests (`tests/test_robot_arm.py`) |
| --- | --- |
| Coordinate transforms | quaternion/rotation round trips including 180°; look-at matches the Isaac camera convention and its fallback; view positions equal `CameraViewPlanner.view_position` and the yaw rotation; targets look at the center and compose with the mount and base; mount transforms match the URDF chain |
| Kinematics / IK | FK = independent DH model (100 random configurations); Jacobian = finite differences; IK recovers 10 random reachable poses within limits; unreachable targets and limit violations are reported; consistent branch selection |
| Planning | obstacle signed distances; world-collision and limit detection; self-collision pairs follow the ignore list; RRT-Connect detours around a blocking box, and the dense check of the path passes; an invalid goal is rejected; time parameterization respects velocity and acceleration limits; executor and cost log run with a fake robot |
| R2 scene | config geometry; documented start configurations reach all six targets (< 1 mm, < 0.1°) with ≥ 0.03 m clearance; IK from scratch finds collision-free solutions for all six views; all 30 directed transitions plan collision-free |
| Camera integration | at every documented configuration the full mug bounding box projects inside the 256 × 256 image, and no robot collision sphere sits in front of the camera inside the view cone |
| Isaac Sim (opt-in) | `test_isaac_sim_demo_end_to_end` runs two transitions in Isaac Sim when `R2_ISAAC_PYTHON` is set. It is skipped in CI and passed locally; see "Opt-in Isaac pytest" below. |

## Isaac Sim validation (executed)

Command: `D:\IsaacSim\6.1.0\python.bat scripts\demo_panda_six_views.py --output-dir outputs\r2_panda_six_views\final_isaac --publish-results docs\results\r2`. The run took about 95 s in total. The results are [summary_isaac.json](results/r2/summary_isaac.json) and [transitions_isaac.csv](results/r2/transitions_isaac.csv).

### Scene checks

* **Robot base.** The simulated `panda_link0` pose differs from the configuration by 2.9e-8 m.
* **Mug.** Measured world bounds are `[-0.0585, -0.0465, 0.300]` to `[0.0585, 0.0465, 0.3813]` m, so the view radius is 3.0 × 0.117 = 0.35097 m. This matches the YCB pilot.
* **FK consistency.** In a one-off development probe that is not part of the committed scripts, the URDF FK matched the simulated `panda_hand` pose to ≤ 7.2e-7 m / 4.8e-5° over 8 random configurations. The simulated joint limits and velocity limits also equal the URDF values. Every committed run reports two final camera errors at all six views and after all 30 transitions: one from FK on the measured joints and one from the USD camera prim. Both are below 0.3 mm, and they differ from each other by at most 0.15 mm.

### Six-view reachability

All six views are reachable without collision. "Sim camera error" is the camera prim pose read from USD after the arm settles at the view, compared with the target pose.

| View | Camera position (m) | IK residual | Sphere clearance (world / self) | Limit margin | Sim camera error |
| --- | --- | --- | --- | --- | --- |
| FRONT | (0.000, −0.351, 0.341) | 7.1e-6 m / 4e-4° | 0.103 / 0.057 m | 0.40 rad | 0.007 mm / 0.0004° |
| LEFT | (−0.351, 0.000, 0.341) | 6.0e-5 m / 5e-3° | 0.103 / 0.057 m | 0.21 rad | 0.060 mm / 0.005° |
| RIGHT | (0.351, 0.000, 0.341) | 4.2e-5 m / 1.5e-3° | 0.092 / 0.057 m | 0.37 rad | 0.043 mm / 0.0015° |
| TOP | (0.000, 0.000, 0.692) | 6.1e-5 m / 2.2e-3° | 0.103 / 0.060 m | 0.18 rad | 0.061 mm / 0.002° |
| BACK | (0.000, 0.351, 0.341) | 4.9e-5 m / 2.0e-3° | 0.103 / 0.058 m | 0.14 rad | 0.049 mm / 0.002° |
| CLOSER | (0.000, −0.176, 0.341) | 6.6e-5 m / 3.7e-3° | 0.050 / 0.058 m | 0.35 rad | 0.066 mm / 0.004° |

The world clearance of 0.103 m is the fixed gap between the `panda_link1` spheres and the mount top. For most configurations it is the closest pair. The documented joint configurations are in `configs/r2_robot_arm.yaml` and in `summary_isaac.json` under `documented_start_configurations`. The images are in [results/r2/images/](results/r2/images/): the mug is centered and unoccluded in all six views, and the robot appears in the background of RIGHT and BACK.

### Thirty directed transitions

**30/30 succeeded** ([transition_success.csv](results/r2/matrices_isaac/transition_success.csv)). Each transition started from its source view's documented configuration. 18 used the direct joint-space segment and 12 used RRT-Connect, with at most 5 waypoints.

* **Collisions:** 0 PhysX robot–scene contacts in any transition. The minimum sphere-model clearance was 0.0219 m along the planned paths and 0.0219 m along the measured paths, against a 0.02 m margin. Self clearance stayed ≥ 0.057 m.
* **Joint limits:** every measured sample stayed within the limits.
* **Tracking:** the maximum tracking error during motion was 0.0021–0.0141 rad. The final joint error was ≤ 5.0e-4 rad.
* **Final camera pose:** 0.06–0.29 mm and ≤ 0.06° by FK on the measured joints, and 0.05–0.30 mm and ≤ 0.13° from the USD camera prim.
* **Positive control:** a deliberately colliding motion into the mug, flagged by the sphere model at −0.043 m, produced 76 touching PhysX contacts with `Mug`. This shows the contact monitor fires in this scene.
* **Determinism:** two full Isaac runs on the same code gave identical metrics for all 30 transitions.

Summary over the 30 transitions:

| Metric | min | median | mean | max |
| --- | --- | --- | --- | --- |
| Joint path length (rad) | 0.726 | 2.659 | 2.929 | 5.838 |
| Camera path length (m) | 0.177 | 0.556 | 0.660 | 1.409 |
| Camera straight-line distance (m) | 0.176 | 0.496 | 0.484 | 0.702 |
| Hand path length (m) | 0.177 | 0.682 | 0.799 | 1.404 |
| Planned duration (s) | 0.72 | 2.29 | 2.37 | 4.71 |
| Simulated execution time incl. settling (s) | 0.87 | 2.48 | 2.56 | 5.12 |
| Planning time (s, CPU) | 0.007 | 0.025 | 0.094 | 0.423 |

Joint path length in rad (rows are source views, columns are target views). The full set of matrices is in [matrices_isaac/](results/r2/matrices_isaac/).

| from \ to | FRONT | LEFT | RIGHT | TOP | BACK | CLOSER |
| --- | --- | --- | --- | --- | --- | --- |
| FRONT | — | 5.215 | 2.242 | 2.747 | 2.483 | 0.726 |
| LEFT | 4.060 | — | 3.620 | 4.527 | 2.606 | 5.838 |
| RIGHT | 2.242 | 3.624 | — | 2.659 | 1.349 | 2.510 |
| TOP | 2.747 | 4.488 | 2.659 | — | 2.886 | 2.647 |
| BACK | 2.556 | 2.606 | 1.349 | 2.886 | — | 3.175 |
| CLOSER | 0.726 | 4.441 | 2.510 | 2.647 | 3.095 | — |

Simulated execution time in s, including settling:

| from \ to | FRONT | LEFT | RIGHT | TOP | BACK | CLOSER |
| --- | --- | --- | --- | --- | --- | --- |
| FRONT | — | 4.65 | 2.53 | 1.96 | 2.26 | 0.87 |
| LEFT | 3.73 | — | 2.93 | 3.92 | 2.32 | 5.12 |
| RIGHT | 2.53 | 2.96 | — | 1.70 | 1.37 | 2.52 |
| TOP | 1.96 | 3.32 | 1.70 | — | 2.43 | 1.83 |
| BACK | 2.69 | 2.31 | 1.37 | 2.42 | — | 2.82 |
| CLOSER | 0.87 | 4.65 | 2.53 | 1.83 | 2.73 | — |

The matrices are not symmetric where RRT-Connect was used: a seeded RRT from A to B finds a different path than one from B to A. LEFT has the highest costs both as a source and as a target. Its documented configuration is strongly folded (q4 = −2.86 rad, q6 = 3.04 rad), and 8 of its 10 transitions needed RRT-Connect detours because the straight joint-space segment violated the clearance margin.

### Opt-in Isaac pytest

`$env:R2_ISAAC_PYTHON = "D:\IsaacSim\6.1.0\python.bat"; python -m pytest tests/test_robot_arm.py -k isaac_sim_demo -q` **passed** in 22 s. The test launches Isaac Sim in a subprocess, runs FRONT→CLOSER and RIGHT→BACK, and asserts that both transitions succeed, that all six view images exist and that the USD camera error is below 5 mm.

## CPU-only planning run

`python scripts/demo_panda_six_views.py --cpu-only ...` gave 6/6 IK-valid views and 30/30 transitions planned collision-free ([transitions_cpu.csv](results/r2/transitions_cpu.csv), [matrices_cpu/](results/r2/matrices_cpu/)). Its planned metrics equal the Isaac run's exactly: the same methods and the same joint-path lengths. Every simulator column in the CPU files reads `NOT RUN`.

## Layout search

`python scripts/r2_layout_search.py --output docs/results/r2/layout_search.csv` took 2 min 9 s on 12 workers and wrote [layout_search.csv](results/r2/layout_search.csv). The scene is the configured table, mount and mug. The grid covers 3 mounts × 4 radii × 4 base distances (0.38–0.55 m) × 2 bearings (−90°, −135°) × 3 base heights. A view counts as reachable when at least one of 32 seeded IK starts converges to a solution that is collision-free and within the joint limits. This is a reachability screen only, without transition planning.

| Mount | r = 0.200 m | 0.250 m | 0.300 m | 0.351 m (pilot) |
| --- | --- | --- | --- | --- |
| Looking along the gripper (cuMotion RealSense mount) | 5/6 | 5/6 | 3/6 | 4/6 |
| Tilted 45° | 5/6 | 6/6 | 5/6 | 4/6 |
| Side-looking 90° (R2) | 5/6 | 6/6 | 6/6 | **6/6** |

The table gives the best placement in the grid for each mount and radius. At the pilot radius, the gripper-looking mount never reaches BACK (0 of 24 placements), and it reaches FRONT in only 12 of 24. With the side mount at r = 0.351 m, five placements reach all six views, all on the −135° bearing at distances of 0.38–0.42 m. The chosen layout (0.42 m, −135°, base 0.10 m below the mug center) found 11/17/7/8/7/10 distinct collision-free IK solutions for FRONT/LEFT/RIGHT/TOP/BACK/CLOSER. At r = 0.2 m, CLOSER (0.1 m from the mug) is unreachable for every mount, because the hand cannot keep the 0.02 m margin there.

## Not run or incomplete

* **Recognition with robot images: NOT RUN.** The ResNet18 recognizer, BC and PPO were not evaluated on the eye-in-hand images, and nothing was retrained, per the Phase 1 constraints. The robot images differ from the dataset renders. They show a real-size mug at the pilot radius (3.0 × size, where the dataset uses 4.0–5.4 × a 0.25 m normalized size) and include a pedestal, the floor and, in RIGHT/BACK, the robot. Their effect on recognition accuracy is unknown.
* **Policy-driven episodes: NOT RUN.** No BC or PPO policy has been connected to the robot. The four-view budget and the protocol are unchanged, and the transition matrix is ready for Phase 2.
* **Other scene conditions: NOT RUN.** Start yaw ≠ 0, other radius scales, other objects, low light and partial occlusion were not run. The code accepts `start_yaw_deg`, but reachability was verified only at yaw 0.
* **cuMotion was not used.** cuMotion's own planners (`GraphBasedMotionPlanner`, `TrajectoryOptimizer`) and its collision inspector (`RobotWorldInspector`) were not used or cross-checked. The repository planner uses the cuMotion collision spheres through its own FK.
* **Camera body is not a PhysX collider.** It is represented only in the sphere model, so PhysX contacts would not detect a camera–scene contact.
* **Robot self-collision in physics was not checked.** Self-collision is checked only by the sphere model.
* **Single platform.** Only Windows was used for Isaac Sim. Linux Isaac Sim was not run. CI runs the CPU tests on Linux.
* **Other settings not exercised.** The GUI mode (`--gui`) and Isaac on a CPU physics device were not run.

## Limitations

* **Side-looking camera.** The camera looks out of the side of the hand, perpendicular to the gripper. With this geometry, a camera looking along the gripper cannot reach FRONT and BACK; the layout search shows the comparison. The mount, a bracket at hand `(0.07, −0.035, 0.03)` m, is a design choice and is not a standard Franka accessory.
* **Pedestal table.** The 0.13 m pedestal top was chosen for reachability. A wide table at mug height would block the hand at the side views.
* **Single viewpoint radius.** The view radius is the YCB pilot's 0.351 m. The formal dataset's 1.0–1.35 m camera distances are not reachable by a fixed-base Panda.
* **Conservative collision models.** The mug is modeled as a cylinder circumscribing its footprint for planning and as a convex hull in PhysX, so both models block the cup opening. Clearances are reported for the sphere model, not for the true meshes.
* **Conservative timing.** Each segment is rest-to-rest at 50% velocity and 30% acceleration. Durations would shrink with blended trajectories and higher limits. Wall-clock times depend on the machine. Simulated times do not.
* **Planner is not optimal.** RRT-Connect paths are shortcut but not optimized, so costs for RRT transitions overstate the shortest feasible motion and are direction-dependent.
* **Dense outputs not committed.** Dense trajectories and the 30 per-transition images are kept in `outputs/r2_panda_six_views/final_isaac/`, about 1.8 MB and git-ignored. They are regenerated by the command above.
