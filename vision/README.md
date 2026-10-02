# Vision & Uncertainty

Phase 1 plans OpenCV 5 preprocessing and image-quality cues, followed by a pretrained ResNet18 fine-tuned for **closed-set object classification**. The recognizer produces class probabilities and a visual embedding for each RGB observation; an uncertainty estimator converts probabilities into a decision score. Define view fusion, calibrate on validation instances, and report Expected Calibration Error and reliability under IID, low light, occlusion, and unseen instances. Handle BGR-to-RGB conversion explicitly if OpenCV is used internally.

The current `InspectionVision` detects a dark patch in a synthetic binary image. Its confidence is illustrative and uncalibrated. `VisualEncoder` is a small PyTorch stub. Phase 1 introduces the fine-tuned ResNet18 and calibrated uncertainty estimates.
