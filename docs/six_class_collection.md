# Six-class RGB collection

The first collection batch contains `mug`, `bottle`, `can`, `bowl`, `camera`, and
`laptop`, in the order owned by `configs/experiment.yaml`. These are recognized
object categories; the sensor remains one movable RGB camera.

## Assets and splits

The runtime folder `D:/robot_rl/YCB_Camera_Demo` contains 18 independent public
Objaverse-LVIS source models and their converted USDs: three models per class,
one in each of train, validation, and unseen test. Source URLs, author credits,
Creative Commons license information, source checksums, conversion receipts, and
geometry signatures are retained in `assets/selected_assets.json`.

Geometry screening is invariant to uniform scale, translation, and rotation.
It uses a conservative covariance and radial-distribution signature; a collision
rejects the candidate for inspection rather than declaring it a new instance.
Separate UIDs and source checksums are also required. Converted files and textures
have receipts linking their bytes to the source checksum and converter settings.

All models are static and uniformly normalized to a largest dimension of 0.25 m.
The normalization and inspected upright corrections are recorded. Laptop lid
geometry is frozen as authored; no animation changes its opening during capture.
The earlier YCB mug rendering pilot is kept separate from these instance splits.

## Matched scenes

Seeds 11, 23, and 37 produce three initial camera bearings/radii per instance.
Each is rendered under normal lighting, 10%-intensity lighting with auto exposure
disabled, and normal lighting with a fixed opaque world-space occluder. The camera
starts and other settings are matched across conditions. Partial occlusion refers
to the initial bearing; moving around the blocker can reveal the object.

Raw images are 512 by 512 RGB PNGs. Episode A visits FRONT, LEFT, TOP, CLOSER;
episode B visits FRONT, RIGHT, BACK, TOP. Both contain at most four observations.
The offline image index selects six unique views from the pair, excluding B's
repeated FRONT and TOP. This image bank supports classifier training and candidate
view inspection; it is not an evaluated recognition-policy rollout. STOP is an
end action and produces no image.

The default batch has 162 matched scenes, 324 episodes, 1296 raw episode images,
and 972 indexed images. There are 324 indexed images per partition and 162 per
class. Unseen instances are the test partition, not a duplicate render condition.

Use only `split == train` and `condition == iid_normal` for initial classifier
training (108 images in this minimum batch). Use validation normal-light rows for
threshold/calibration decisions. Keep shift and unseen-test rows out of that
training subset. One validation/test instance per class is a starting dataset;
final research estimates need more independently sourced instances.

## Running and monitoring

Double-click `RUN_COLLECTION.bat` in the runtime folder, or run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\robot_rl\YCB_Camera_Demo\run_collection.ps1"
```

Every run gets a new directory in `outputs/`. `six_class_dataset_latest.txt`
points to it. `run.log`, `error.log`, and `status.json` expose progress.
The worker marks validated data `CAPTURED`; the launcher marks it `COMPLETE`
only after the native Isaac process exits successfully. A failed capture or
shutdown becomes `FAILED`. Existing output runs are preserved.

The worker entry point is `scripts/collect_six_class_dataset.py`. If invoking it
directly with Isaac Python, its final state is `CAPTURED`; the supplied launcher
also performs `scripts/finalize_collection_run.py` with the observed process exit
code. Asset inspection uses the same launcher with `-PreviewOnly`.

Outputs include `dataset_index.jsonl`, `dataset_summary.json`, frozen
`source_assets.json`, and `manifests/{train,val,test}_instances.json`. Every indexed
image carries class/index, instance/UID, partition, seed, condition, actual scene
parameters, and camera pose. Each episode's `capture.json` also contains the full
camera intrinsics, light settings, object normalization, and occluder placement.

Sources: [Objaverse documentation](https://objaverse.allenai.org/docs/objaverse-1.0/)
and the [Objaverse dataset](https://huggingface.co/datasets/allenai/objaverse).
Individual source and license links are preserved with every selected instance.
