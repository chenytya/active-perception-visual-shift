# Vision & Uncertainty

The current predictor uses a synthetic image threshold to validate the interface. Its confidence values are illustrative and are not calibrated probabilities. Replace it with a PyTorch model and measure calibration on held-out scenes before interpreting uncertainty as decision reliability.
