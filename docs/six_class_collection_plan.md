# Six-class first collection batch

The existing single-camera capture flow is extended to the six agreed classes.
The user requested direct execution and a folder containing runnable scripts and
logs. Use the existing feature worktree and `D:/robot_rl/YCB_Camera_Demo` for the
portable runtime bundle; no computer-use is needed.

## Collection protocol

- Classes retain the order in `configs/experiment.yaml`.
- Select three independent source models per class: one train, one validation,
  and one unseen-test instance. Preserve UID, author, source URL, license, source
  SHA-256, and a converted geometry fingerprint. Reject repeated identities or
  geometry across partitions. The YCB mug remains the initial rendering pilot.
- Use static, open laptops as authored. Ignore imported animation, lights, and
  cameras. Convert GLB assets to Z-up USD with UsdPreviewSurface materials.
- Uniformly normalize each model's largest dimension to 0.25 m and ground it.
  This changes capture scale, not its instance identity. Record the transform.
- Raw RGB is 512 by 512. Keep camera focal length fixed at 20 mm and turn off
  automatic exposure. Record camera position, wxyz orientation, clipping planes,
  focal length, aperture, and simulator version.
- Seeds 11, 23, and 37 deterministically vary the camera's initial bearing and
  radius. Match those choices across `iid_normal`, `low_light`, and
  `partial_occlusion`; change one factor for each shift.
- Normal dome/key intensities are 1000/1500. Low light uses 10% of both. Partial
  occlusion uses normal light and one opaque, fixed world-space blocker near the
  initial bearing, allowing another camera angle to reveal the object.
- Capture episodes A: FRONT, LEFT, TOP, CLOSER and B: FRONT, RIGHT, BACK, TOP.
  Each episode stays within four observations. The offline classifier/oracle
  index includes six unique views per scene, excluding repeated FRONT and TOP
  images from B. STOP creates no image.
- There are 18 * 3 seeds * 3 visual conditions = 162 scenes, 324 capture episodes,
  1296 raw episode images, and 972 indexed images (324 per instance partition).
  Unseen-instance evaluation is defined by the test-instance partition, not by
  rendering the same model again under an invented fourth visual condition.
- Train the initial recognizer on the training partition's normal-light rows.
  Validation normal-light rows are for thresholds and calibration. Shift rows
  and unseen-test rows are kept identifiable and do not enter that training set.
  This is a minimum first batch, with one validation/test instance per class;
  broader instance coverage is needed for reliable final research estimates.

## Implementation and verification

> Execution: continue directly in the current session, as requested by the user.

1. Add `simulation/dataset_protocol.py`: validate instance partitions and derive
   deterministic, paired capture settings. Tests must reject instance leakage,
   reject duplicate geometry, and prove lighting/occlusion preserve camera starts.
2. Add `scripts/prepare_collection_assets.py`: convert the selected GLBs using
   the installed Isaac asset converter, verify usable bounds and meshes, and
   record fingerprints. Conversion failure exits nonzero and names the asset.
3. Extend `IsaacYcbEnvironment` with optional normalization/pose correction and
   capture settings. Existing YCB CLI behavior remains compatible. Clean up
   sensors between instances. Verify real renders of all 18 models before
   collecting; repair poses or replace unsuitable sources.
4. Add `scripts/collect_six_class_dataset.py`: load validated assets, reuse each
   object's camera across its matched scenes, write episode metadata, the unique
   image index, split manifests, and progress status. Mark completion only after
   every planned image exists with the correct shape. Test the unique-view index
   and parameter metadata with tiny real image captures; replace only the Isaac
   runtime in CPU checks.
5. Package `RUN_COLLECTION.bat`, a log-writing PowerShell launcher, the actual
   Python modules, and Chinese instructions in the user's demo folder. Run the
   installed Isaac Python, inspect category/condition contact sheets, confirm
   disjoint instances and image counts, then open the results for review.

## Review focus

- A recolor/copy cannot silently become an unseen instance.
- Imported cameras/lights and animations cannot change scene conditions.
- A changed light setting must darken actual object pixels, not just metadata.
- A fixed blocker must partly hide the object and allow viewpoint-dependent
  visibility, rather than follow the camera or cover every view completely.
- Renderer failure or a stopped batch cannot leave a misleading COMPLETE flag.

## Execution record

Completed on 2026-10-07. All 18 selected models were converted, visually inspected,
and corrected or replaced where needed. The final native run exited with code 0
and produced 972 indexed / 1296 raw images in
`D:/robot_rl/YCB_Camera_Demo/outputs/six_class_dataset_20261007_155935_041`.
Project instance manifests are populated. All 54 CPU tests passed.

A fresh review identified rotated-copy screening, stale conversion output, and
premature completion markers. Each was reproduced by a failing test and fixed;
the full suite is green. Geometry screening uses an intentionally conservative
rotation-invariant signature; collisions require another candidate or inspection.
The launcher owns the final COMPLETE marker after successful native shutdown.
Startup failures and all raw image checks were included in the completion fix.
Metadata is scoped to the pinned installed Isaac Sim 6.1.0 runtime.

Actual pixel inspection confirmed that low lighting darkens all selected model
starts and the fixed blocker changes only part of the initial object view.
Color-difference checks are heuristic quality diagnostics, not ground-truth
occlusion annotations. Instance partitions, view-index uniqueness, and identical
camera poses across paired conditions were checked against the captured files.
