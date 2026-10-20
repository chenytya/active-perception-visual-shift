# Fixed 60-model, 7200-image collection

The v2 dataset supersedes the 18-model first batch for subsequent experiments.
All older image outputs remain intact. The fixed class order is mug, bottle,
can, bowl, camera, laptop; camera denotes the recognized object.

## Models and counts

Each class has ten independently sourced, visually accepted models: six train,
two validation, two test. Splits are frozen in `assets/frozen_assets_v2.json`
before image collection. Every model and every image belongs to one partition.
Source IDs, author/source/license links, source/USD/dependency checksums,
rotation-invariant geometry screening, and normal six-view acceptance references
are retained. Changes in color, scale, orientation, or view do not create models.

Training: 36 models × 20 starts × six normal-light views = 4320 images / 720 groups.
Validation: 12 models × ten starts × six normal-light views = 720 images / 120 groups.
Test: 12 models × ten starts × six views × three paired conditions = 2160 images /
360 groups. Each test condition contributes 720 images. Total: 1200 groups and
7200 RGB 512×512 PNGs. Each class contributes 720 train, 120 validation, 360 test.

## Offline interface and group layout

`IsaacYcbEnvironment.capture_view(view_id)` is the independent offline interface.
It does not mutate recognition history or consume its four-observation budget.
STOP remains an end action in the recognition controller and produces no image.

Every group is stored at:

```text
<split>/<class>/<instance_id>/start_000/<condition>/
  FRONT.png LEFT.png RIGHT.png TOP.png BACK.png CLOSER.png
  metadata.json
```

There are no episode_a/b folders. The metadata file is published after all six
images and records the actual camera poses/intrinsics, object transform, start
seed/index, lights, blocker, identities, schema/config hash, image-file hashes,
pixel hashes, and its own payload-integrity digest.

## Physical starts and paired shifts

Base seed 20261007 and instance identity deterministically choose stratified
bearings and distance bins. Starts have different actual bearings and distances;
TOP's camera roll also follows the start bearing. Radius scale is 4.0–5.4 relative
to the object's largest normalized dimension. Visible mesh-point bounds are used,
and the largest object dimension is normalized to 0.25 m. Pose corrections are
frozen per instance, and laptop opening stays static.

Normal uses dome/key intensities 1000/1500 and no blocker. Low light changes only
those intensities to 100/150; automatic exposure is disabled. Occlusion uses normal
lighting plus an opaque world-space blocker, fixed throughout the six images.
Matched test triples have identical source, object pose, camera poses, and optics.
Unseen instances are implemented by disjoint test models.

## Execution and resume

Runtime bundle: `D:/robot_rl/YCB_Camera_Demo`. Double-click
`RUN_COLLECTION_V2.bat`, or run locally:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\robot_rl\YCB_Camera_Demo\run_collection_v2.ps1" -Resume
```

Default output: `outputs/six_class_v2_7200_20261007`. Log files receive fresh
timestamps on every invocation. `status.json` shows completed/expected groups,
images and reused groups. `six_class_v2_latest.txt` points to the v2 output.
Older v1 programs are retained under `legacy_v1`; older output folders are kept.

Reuse requires an unchanged frozen source/catalog/config/software fingerprint
and a valid complete six-image group. All image bytes, decoded pixels, dimensions,
view names, metadata integrity, and finite camera poses are checked. Partial or
corrupt groups are rendered again. Changed recipes require another output folder.

The rendering worker marks data CAPTURED. After native renderer shutdown, the
launcher performs the full dataset verification before publishing COMPLETE.
Checks cover exact inventory/index counts, instance leakage, repeated physical
starts or whole six-image groups, paired test geometry/optics/light settings,
pixel-level darkness/blocker changes, exact image duplicates and similarity
diagnostics. Exact unchanged paired occlusion views and genuine symmetry at
different poses are reported explicitly rather than confused with renamed copies.

`dataset_index.jsonl`, `dataset_summary.json`, `quality_report.json`, frozen
`source_assets.json`, run recipe, split manifests, and logs are retained. Visual
acceptance and representative category/condition previews live separately so they
do not inflate the 7200 image count in train/val/test.

## Data use

Use all 4320 training images (normal only) for initial classifier training.
Validation contains 720 normal-light images for model/threshold/calibration
selection. Test contains 720 images per condition from unseen instances and is
reserved for final evaluation. Candidate banks contain six views; evaluated
recognition policies may observe at most four under the common stopping protocol.
