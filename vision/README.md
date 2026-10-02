# Vision & Uncertainty

Phase 1 plans OpenCV 5 preprocessing and image-quality cues, followed by a pretrained ResNet18 fine-tuned for **closed-set object classification**. The recognizer should produce class probabilities and a visual embedding for each RGB observation; an uncertainty estimator converts probabilities into a decision score. Define view fusion and calibrate on validation instances only, then report Expected Calibration Error and reliability under IID, low light, occlusion, and unseen instances. Handle BGR-to-RGB conversion explicitly if OpenCV is used internally.

The current `InspectionVision` detects a dark patch in a synthetic binary image. Its confidence is illustrative and uncalibrated. `VisualEncoder` is a small PyTorch stub, not a fine-tuned ResNet18. Neither should be treated as the planned recognizer or research result.
