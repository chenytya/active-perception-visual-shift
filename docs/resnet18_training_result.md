# First ResNet18 training result — 2026-10-07

The run completed on RTX 5070 Ti using seed 42, ImageNet V1 weights and 224-pixel
full-frame RGB inputs. Prepared counts: train 4320, validation 720, test 2160.
Training and validation used only normal lighting and disjoint object instances.
Test images were converted to a separate cache but never evaluated.

An initial run with default TF32 was retained under `resnet18_baseline_seed42`.
The final run in the `_final` directory disables TF32 during FP32 validation and
inference, after a measured single-image/batch probability difference of about
0.0027. Training still uses FP16 AMP. Reload validation reproduces all metrics,
and original-PNG predictions match cached-batch inference within numeric tolerance.

The first 5 epochs trained the new head. Fine-tuning then enabled layer3/layer4
and the head. Validation NLL failed to improve for 7 consecutive epochs, so
training stopped at epoch 12. The best validation-NLL checkpoint is epoch 5.
The actual epoch computation totaled 32.07 seconds; initialization, checkpoints
and reporting made the worker run approximately 34 seconds. Preparation is separate.

## Validation development metrics

- Correct 600/720 images: accuracy 83.33%, macro F1 = 0.8315.
- Raw NLL = 0.45139, ECE = 0.04803 (15 equal-width confidence bins).
- Temperature T = 0.782902: calibrated NLL = 0.43735, ECE = 0.02735.
- Per-class recall: mug 80.83%, bottle 72.50%, can 63.33%, bowl 95.83%, camera 92.50%, laptop 95.00% (120 images/class).
- Fine-tuning accuracy briefly reached 85.42%, while NLL increased; the
  predeclared NLL criterion selects epoch 5, not that higher-accuracy checkpoint.
- Training accuracy reached 100% from epoch 7, with worsening validation NLL.
  This indicates overfitting/overconfidence in later checkpoints. The best
  head-only checkpoint is retained; no extra tuning against the held-out test.

These are validation results used for model selection and calibration, not final
test results. Errors vary across the 12 validation objects (individual instance
accuracy 38.33%–100%). Small full-frame objects and only 36 independent training
instances remain limitations; reports preserve wrong examples for review.

## Files

Prepared dataset:
`D:\robot_rl\YCB_Camera_Demo\prepared\resnet18_rgb224_v1`

Training outputs:
`D:\robot_rl\YCB_Camera_Demo\outputs\resnet18_baseline_seed42_final`

Best checkpoint SHA-256:
`3820399c4ae48f6908db0e21bcf124d04ba2cb7620416b6bda0cea080d1390db`

Prepared fingerprint:
`91e93e6827d02be2fdd46fec7474fea3d075cfefe050988dd65c538c079d3093`

Outputs include best.pt, last.pt, calibration.json, validation_logits.pt,
run_config.json, run_recipe.json, environment.json, training.log, metrics.csv,
status.json, training_summary.json and reports/. The summary records checksums
for final artifacts. Completed-run resume verified these files and returned
without more optimization steps. A missing report is regenerated from saved
best weights; a mismatched best checkpoint is rejected.

Reproduction: [training instructions](resnet18_training.md). CPU tests cover
RGB consistency, instance leakage, cache corruption, six-class interface,
frozen BatchNorm, calibration identity, optimizer/RNG resumption inside
fine-tuning, and missing-report recovery.

Final test suite: 105 passed, including a real GPU batch/single-image regression.
