# Vision & Uncertainty

`ResNet18Classifier` uses ImageNet V1 pretrained weights, a six-class head and
a 512-dimensional pooled embedding. `ResNet18Recognizer` loads saved weights,
accepts uint8 RGB, and returns the shared `RecognitionOutput`. An optional
calibration file must match the exact checkpoint SHA-256. Prediction entropy is
in nats. Multi-view fusion is the arithmetic mean of calibrated probabilities
over observed views, implemented in `policy/offline.py`; `calibration.py` also
provides the 15-bin ECE used for final fused predictions.

`preprocessing.py` contains the shared full-frame resize and ImageNet
normalization. `dataset.py` validates the frozen source index and prepares
separate checksummed uint8 NCHW caches. `train.py` implements two-stage training,
checkpoint recovery, validation-only model selection and temperature calibration.
See [training instructions](../docs/resnet18_training.md) and the
[first run results](../docs/resnet18_training_result.md).

`InspectionVision` and `VisualEncoder` retain the binary dark-patch fixture and
small encoder stub. `FixtureRecognizer` remains for CPU integration tests. Its
confidence values are illustrative; it is separate from the trained ResNet18.
