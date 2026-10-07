# Reproduce the six-class ResNet18 baseline

Source: `D:\robot_rl\ycb-camera-pilot`. The existing collection folder remains unchanged.

## Convert PNG images to network inputs

```powershell
& D:\robot_rl\ycb-camera-pilot\.venv\Scripts\python.exe D:\robot_rl\ycb-camera-pilot\scripts\prepare_resnet18_data.py --source-root D:\robot_rl\YCB_Camera_Demo\outputs\six_class_v2_7200_20261007 --output-dir D:\robot_rl\YCB_Camera_Demo\prepared\resnet18_rgb224_v1 --image-size 224
```

Preparation verifies all source byte/pixel checksums, RGB dimensions, labels,
instance partitions and inventory. Whole-frame bilinear resize produces uint8
`[N,3,224,224]` arrays with int64 labels and full source-row provenance, separately
for train/val/test. `PreparedImageDataset` converts each item to float32, divides
by255 and applies ImageNet mean `[.485,.456,.406]` / std `[.229,.224,.225]`.
The output contains separate image/label `.npy` files, row indexes, a checksummed
`prepared_manifest.json`, and `input_preview.png`. No image gets cropped or
reassigned to another split. Existing caches are reused only after verification.
Test conversion is deterministic preprocessing; test labels/images never enter
training, checkpoint choice, or calibration.

## Train and monitor

```powershell
& D:\robot_rl\ycb-camera-pilot\.venv\Scripts\python.exe D:\robot_rl\ycb-camera-pilot\scripts\train_resnet18.py --prepared-dir D:\robot_rl\YCB_Camera_Demo\prepared\resnet18_rgb224_v1 --output-dir D:\robot_rl\YCB_Camera_Demo\outputs\resnet18_baseline_seed42_final --device cuda --resume
```

Or copy `runtime_bundle/run_resnet18.ps1` and `RUN_TRAIN_RESNET18.bat` to
`D:\robot_rl\YCB_Camera_Demo` and double-click the BAT. Launchers refer to the
source checkout directly, so training code has one authoritative copy.

Parameters are in `configs/vision.yaml`. The run uses 4320 normal training images
and720 normal validation images; test2160 is reserved. ImageNet V1 weights are
downloaded from the official PyTorch endpoint on first use. Stage A trains only
the new head for5epochs. Stage B trains layer3/layer4/head for up to25epochs,
with frozen BatchNorm, cosine decay and validation-NLL early stopping (patience7).
AMP is enabled for CUDA; validation is float32. The seed is42. Stage learning
rates and preprocessing match the reviewed design.

TF32 is explicitly disabled for FP32 validation/inference, keeping single-image
predictions consistent with batched evaluation. CUDA recognizer initialization
sets these precision flags process-wide; training still uses explicit FP16 AMP.

Monitor `status.json`, `training.log`, and `metrics.csv` in the output folder.
`best.pt` is the best validation-NLL checkpoint; `last.pt` includes optimizer,
scheduler, scaler, RNG and completed epoch for resumption. An interrupted epoch
restarts from the previous saved epoch. Resume checks preparation/config/code
fingerprints and rejects mismatches. Use a new output folder for another recipe.

After training, the best weights are reloaded and validation logits are saved.
One temperature is fitted using validation labels, with calibrated and raw
metrics retained. Pass `calibration.json` explicitly to `ResNet18Recognizer`;
`best.pt` on its own uses temperature1. Reports contain confusion/reliability
plots, training curves, per-class/view/instance metrics and wrong predictions.
The test partition is not evaluated. Multi-view fusion and stopping thresholds
remain subsequent work; this run trains the single-image recognizer.

`scripts/evaluate_resnet18.py` reloads the best checkpoint and matched calibration,
evaluates only the validation cache and compares one original PNG per class to
cached-batch inference. Supply `--prepared-dir`, `--checkpoint`, `--calibration`,
`--output-dir` (a new empty directory), and `--device cuda`.

## Runtime setup

This machine uses a project `.venv` inheriting the existing base Python packages,
with local CUDA PyTorch wheels: `torch==2.11.0+cu128`,
`torchvision==0.26.0+cu128`. The Isaac Sim installation is separate. A clean
machine can create a normal venv, install `requirements.txt`, then install the
matched CUDA pair from `https://download.pytorch.org/whl/cu128`. Verify a real
CUDA forward/backward before training. Per-run `environment.json` records the
actual Python/PyTorch/CUDA versions.

## Interpretation

There are36 independent training objects, not4320 independent shapes. Validation
contains12 objects and supports model selection/calibration; it is development
evidence, not an unbiased final result. Report class and instance variation.
Full-frame224 input leaves objects relatively small; review cue resolution and
validation mistakes before deciding on a separately recorded384 experiment.
