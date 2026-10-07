# Vision & Uncertainty

Phase 1 plans OpenCV 5 preprocessing and a pretrained ResNet18 fine-tuned for closed-set multiclass classification. Recognition output includes class probabilities, the penultimate embedding, and predictive entropy. Calibration and fusion are TBD; see [the Phase 1 specification](../docs/phase1_spec.md).

`InspectionVision` and `VisualEncoder` retain the binary dark-patch fixture and small encoder stub. `FixtureRecognizer` exposes its probabilities and embedding through `RecognitionOutput`, with predictive entropy. Its confidence values are illustrative. `uncertainty_from_confidence` remains a legacy helper; `predictive_entropy` is the Phase 1 measure.
