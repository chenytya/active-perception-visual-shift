# R2 Phase 1: six-view eye-in-hand Franka Panda system

R2 Phase 1 replaces the free-floating inspection camera with a camera rigidly mounted on a **Franka Panda 7-DOF arm**. The arm observes a stationary YCB mug (`025_mug`) on a table without grasping it and moves the camera between the six existing named views: `FRONT`, `LEFT`, `RIGHT`, `TOP`, `BACK` and `CLOSER`. This phase covers the robot system and its validation. It does not add a new next-best-view (NBV) algorithm, it does not retrain BC, PPO or ResNet18, and it does not change the recognition protocol or the four-view budget.

Verified results, tests that were not run, and limitations are in [r2_phase1_validation.md](r2_phase1_validation.md). Small result files are in [results/r2/](results/r2/).

![Eye-in-hand RGB at the six views (Isaac Sim 6.1)](results/r2/images/six_views_contact_sheet.png)

*FRONT, LEFT, RIGHT, TOP, BACK, CLOSER, captured by the eye-in-hand camera after the arm reached each view in Isaac Sim (256 × 256).*

## Architecture

```
configs/r2_robot_arm.yaml ──► simulation/robot_arm/panda_env.py   R2SceneConfig (CPU): base pose, mount, obstacles, view radius
                               │                                  PandaSixViewEnv (Isaac): stage, Franka, mug, table, camera,
                               │                                  PD execution, PhysX contact monitor, RGB capture
simulation/camera_views.py ──► simulation/robot_arm/camera_pose.py  six views -> camera pose (USD + optical) -> panda_hand pose
                               simulation/robot_arm/kinematics.py   URDF-exact FK, Jacobian, multi-start DLS IK, limits, validation
configs/r2_panda_collision_spheres.yaml
                           ──► simulation/robot_arm/motion_planner.py  sphere collision checker, direct / RRT-Connect planner,
                                                                         timing, TrajectoryExecutor, motion metrics, MotionCostLog
                               scripts/demo_panda_six_views.py      IK for 6 views, 30 transitions, images, matrices, JSON/CSV
                               scripts/r2_layout_search.py          reachability screen behind the chosen layout
                               tests/test_robot_arm.py              CPU tests (+ one opt-in Isaac Sim end-to-end test)
```

The CPU modules (`camera_pose`, `kinematics`, `motion_planner` and the configuration part of `panda_env`) import only NumPy and PyYAML, so the same code runs under pytest in CI and inside Isaac Sim. Isaac Sim modules are imported only inside `PandaSixViewEnv` after `SimulationApp` has started, which follows the rule used in `isaac_ycb_environment.py`.

The only edit to an existing file is a one-paragraph pointer in `simulation/README.md`. `camera_views.py`, the policies, the recognizer, the dataset protocol and every earlier result are unchanged.

### Interfaces reused

* **View definitions.** `camera_pose.view_camera_position` calls `CameraViewPlanner.view_position` (the `_VIEW_OFFSETS` of `simulation/camera_views.py`) and applies start yaw the same way as `IsaacYcbEnvironment.camera_position`.
* **Camera orientation.** Side views use a NumPy port of Isaac's `look_at_quaternion`, with world-up +Z and its +Y fallback. TOP uses the yaw-only orientation of the offline view bank (`capture_view`), so it looks straight down with image-up equal to world +Y rotated by the start yaw.
* **Intrinsics.** These match the pilot and dataset camera: 20 mm focal length, 20.955 mm aperture, 256 × 256 RGB, dome light at 1000 and key light at 1500.
* **View IDs and policy interface.** `VIEW_IDS` and the `Action` names are reused unchanged. A policy's `LEFT`/`RIGHT`/`TOP`/`BACK`/`CLOSER` action maps to a robot transition from the current view to that view. The transition table is the 6 × 6 matrix produced here, and `STOP` produces no motion. This phase does not connect a policy to the robot.

## Coordinate frames and conventions

| Item | Convention |
| --- | --- |
| World | Z-up, meters. The mug's bounding-box center is at `(0, 0, 0.3407)`, and its bottom rests on the table top at z = 0.30. |
| Quaternions | `(w, x, y, z)` |
| Robot base `panda_link0` | `T_world_base`: translation `(-0.29698, -0.29698, 0.24065)` and yaw +45° (facing the mug) |
| USD camera frame | Looks along −Z with +Y as image up. Isaac `RtxCamera` and `look_at_quaternion` use this frame. |
| Optical camera frame | Looks along +Z, with +X as image right and +Y as image down (ROS/OpenCV). `R_optical = R_usd · diag(1, −1, −1)` |
| Camera mount | `T_hand_optical`: optical axis = `panda_hand` +X, image right = hand +Y, image down = hand +Z (approach), optical center at hand `(0.07, −0.035, 0.03)` m |
| Targets | `T_world_hand = T_world_optical · T_hand_optical⁻¹` and `T_base_hand = T_world_base⁻¹ · T_world_hand` |

Joint order is `panda_joint1 … panda_joint7`. The fingers are held closed at 0 m. The joint limits and velocity limits are copied from the Isaac Sim 6.1 Franka URDF. They match the simulated articulation, which `get_dof_limits` checked. The acceleration limits come from the cuMotion XRDF.

## Scene and layout design

| Element | Value |
| --- | --- |
| Robot | `Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda`, fixed base on a 0.24 × 0.24 m mount box |
| Mug | `Isaac/Props/YCB/Axis_Aligned/025_mug.usd` with the pilot's −90° X pose correction. Measured size 0.117 × 0.093 × 0.081 m. Static convex-hull collider. |
| Table | Pedestal with a 0.13 × 0.13 m top, 0.30 m high |
| View radius | 3.0 × max mug dimension = **0.35097 m**. This equals the YCB pilot (`scripts/run_ycb_pilot.py`, `radius_scale=3.0`), and CLOSER is at half that distance. |
| Camera | `RtxCamera` prim `/World/Panda/panda_hand/EyeInHandCamera` |

Two geometric facts determined the layout:

1. **The formal dataset radii cannot be reached.** Methodology v2/v3 renders objects normalized to 0.25 m at 4.0–5.4 × that size, which puts the camera 1.0–1.35 m from the object. The camera ring would then be 2.0–2.7 m across, while a fixed-base Panda reaches about 0.855 m. R2 therefore uses the real-size mug with the pilot's ratio of 3.0. The view directions, the half-radius CLOSER view, the look-at rule and the intrinsics are the existing ones.
2. **A camera looking along the gripper cannot reach FRONT and BACK.** A camera that looks along the approach axis needs the wrist about 0.16 m *behind* the camera, measured away from the mug. On the far side of the mug, that wrist position is beyond the Panda's reach from any base placement outside the camera ring. The camera is therefore mounted on the side of `panda_hand` and looks out along hand +X. For horizontal views the hand points down from above, so the arm stays outside the image.

`scripts/r2_layout_search.py` reproduces this screen. For each grid point it counts the views that have an IK solution that is collision-free and within joint limits, and it writes [results/r2/layout_search.csv](results/r2/layout_search.csv). The chosen layout places the base 0.42 m from the mug on the FRONT/LEFT diagonal (bearing −135°) and 0.10 m below the mug center. At the six documented configurations, the sphere model keeps 0.050–0.103 m of world clearance and at least 0.057 m of self clearance. The table is a small pedestal so that the hand can work at mug height on every side.

## Kinematics and IK (`kinematics.py`)

* **FK.** Each joint transform is built from the URDF `<origin xyz rpy>` followed by a rotation about z. The fixed frames are `panda_link8`, `panda_hand`, the fingertips and `camera`. A CPU test checks FK against an independent DH model to 1e-12. In Isaac Sim, FK matched the simulated `panda_hand` to at most 7e-7 m and 5e-5° over random configurations.
* **IK.** IK is multi-start damped least squares on the full 6-D pose of the camera frame, with rotation weighted 0.5 m/rad. Joints are clamped to their limits on every iteration, and an optional null-space term pulls toward a reference posture. Each run uses deterministic seeds plus `random_seeds` seeded random starts. A solution is accepted when it is within the joint limits and its error is below 1e-4 m and 0.05°. `solve_ik` returns the best solution that passes a validity callback, normally the collision checker. IK success alone is never treated as evidence of collision-free motion.
* **Validation.** `validate_pose(q, target)` reports joint-limit validity and margin plus position and orientation error for any configuration, including configurations read back from the simulator.
* **Documented start configurations.** These are stored in `configs/r2_robot_arm.yaml` under `views.start_configurations`. They were generated as follows. Every IK solution with at least 0.03 m sphere clearance and at least 0.1 rad joint-limit margin was collected. Then `select_consistent_configurations` chose one per view to minimize the summed pairwise joint distance, so that all six lie on one consistent arm branch. Each run refines them by local IK against the measured targets, and the run JSON records the change. In the reported runs the change was 0 rad, because the documented values were already within the IK tolerance.

## Collision model, planning and execution (`motion_planner.py`)

* **Robot model.** The robot uses the NVIDIA cuMotion Franka collision spheres (Apache-2.0, copied with attribution into `configs/r2_panda_collision_spheres.yaml`) plus three 20 mm spheres for the camera body. Self-collision uses the XRDF ignore list.
* **Scene model.** The scene consists of the floor half-space, the table box, the robot-mount box and the mug. The mug is modeled as a vertical cylinder circumscribing its measured footprint, with radius 0.0747 m including the handle.
* **Validity.** A configuration is valid when it is inside the joint limits, keeps ≥ 0.02 m world clearance and keeps ≥ 0.005 m self clearance. A path is valid when every configuration along it is valid at a 0.02 rad maximum-norm joint step.
* **Planner.** The planner first tries the straight joint-space segment. If that fails, it runs seeded RRT-Connect (step 0.35 rad) followed by shortcutting. Every result is re-checked densely.
* **Timing.** Each segment gets a rest-to-rest, joint-synchronized trapezoidal profile at 50% of the URDF velocity limits and 30% of the XRDF acceleration limits, sampled at 60 Hz.
* **Execution (Isaac Sim).** Physics runs at 120 Hz. The executor sets one position target per physics step and feeds the trajectory velocity forward to the drive's damping term. PhysX gravity-compensation efforts are also fed forward. When the trajectory ends, the executor settles until every joint is within 5e-4 rad of the goal, for at most 600 steps.
* **Contact monitoring.** `PhysxContactReportAPI` is applied to every robot link. Any reported robot–scene contact with separation ≤ 0 counts as a collision. Each Isaac run ends with a **positive control**: the arm is deliberately driven into the mug or table, and PhysX must report the contact.
* **Transition success.** A transition succeeds when all of the following hold: the plan succeeded; the planned path is collision-free under the sphere model; the executed joint path is collision-free under the sphere model; PhysX reports no robot–scene contacts; the measured joints stay within the limits (1e-3 rad tolerance); and the final camera pose is within 5 mm and 1° of the target, both by FK on the measured joints and by the USD camera prim pose.

### Motion-cost metrics (per directed transition)

| Column | Meaning |
| --- | --- |
| `joint_path_length_rad` | Σ ‖Δq‖₂ along the timed trajectory |
| `joint_abs_travel_rad` | Σ Σⱼ \|Δqⱼ\| |
| `camera_path_length_m` / `hand_path_length_m` | Cartesian path length of the camera and the hand |
| `camera_rotation_deg` | Accumulated camera rotation along the path |
| `camera_straight_line_m` | Euclidean distance between the two camera positions. This is the existing `movement_cost` definition in meters. |
| `planned_duration_s` | Duration of the time-parameterized trajectory |
| `sim_execution_time_s` | Simulated execution time including settling |
| `sim_wall_time_s` | Wall-clock time of the simulated execution, which depends on the machine |
| `planning_time_s`, `n_waypoints`, `plan_method` | Planner cost and type (`direct` or `rrt_connect`) |

`MotionCostLog` writes the 6 × 6 matrices (rows are source views, columns are target views, and the diagonal is empty) as `cost_<metric>.csv`, plus `transition_success.csv` and `plan_success.csv`.

## Setup

* **Isaac Sim 6.1.0.** The validated build is the standalone Windows package at `D:\IsaacSim\6.1.0`, version string `6.1.0-rc.26`. Assets resolve from the Isaac Sim asset root, which by default is the NVIDIA S3 content server, so the first load needs network access.
* **CPU environment.** The CPU tests need `pip install -r requirements.txt`. They use NumPy and PyYAML and need no Isaac Sim.

## Reproduction

Run every command from the repository root.

```powershell
# CPU tests (CI runs these on Linux)
python -m pytest tests/test_robot_arm.py -q
python -m pytest -q

# Full Isaac Sim validation: 6 views, 30 transitions, images, matrices, positive contact control
D:\IsaacSim\6.1.0\python.bat scripts\demo_panda_six_views.py --output-dir outputs\r2_panda_six_views\final_isaac --publish-results docs\results\r2

# CPU-only planning of the same 30 transitions (simulator columns written as NOT RUN)
python scripts/demo_panda_six_views.py --cpu-only --output-dir outputs/r2_panda_six_views/final_cpu --publish-results docs/results/r2

# Subset of transitions, or a visible window
D:\IsaacSim\6.1.0\python.bat scripts\demo_panda_six_views.py --transitions FRONT:CLOSER TOP:BACK --gui

# Opt-in Isaac Sim pytest (two transitions end to end)
$env:R2_ISAAC_PYTHON = "D:\IsaacSim\6.1.0\python.bat"; python -m pytest tests/test_robot_arm.py -k isaac_sim_demo -q

# Layout reachability screen
python scripts/r2_layout_search.py --output docs/results/r2/layout_search.csv --workers 12
```

To regenerate the documented start configurations, remove `views.start_configurations` from the config and run the demo. Its output folder will contain `start_configurations.yaml`, ready to paste back into the config.

### Outputs

| Location | Content | Committed |
| --- | --- | --- |
| `outputs/r2_panda_six_views/<run>/` | `run.log`, `transitions.csv/json`, `matrices/`, `images/view_*.png`, `transitions/<a>_to_<b>.png` (30 arrival images), `trajectories.npz` (dense planned and measured joint trajectories), `start_configurations.yaml` | No, `/outputs/` is git-ignored; about 1.8 MB per Isaac run |
| `docs/results/r2/` | `transitions_{isaac,cpu}.csv`, `summary_{isaac,cpu}.json`, `matrices_{isaac,cpu}/`, `images/` (six views and a contact sheet), `layout_search.csv` | Yes, about 0.4 MB |

The dense trajectories and the 30 per-transition images are not committed. Rerunning the Isaac command above regenerates them deterministically: the planner is seeded, and two full runs produced identical metrics.
