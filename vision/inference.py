"""Real and legacy visual predictors implementing the shared vision interface."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from vision.uncertainty import predictive_entropy, uncertainty_from_confidence


class InspectionVision:
    """Use a visible dark patch as an illustrative defect signal."""

    def encode(self, image: np.ndarray) -> np.ndarray:
        """Return image statistics as a two-element visual representation."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return np.array([gray.mean(), gray.std()], dtype=np.float32) / 255.0

    def predict(self, image: np.ndarray) -> tuple[bool, float, float]:
        """Return defect prediction, illustrative confidence, and uncertainty."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        defect = bool(np.count_nonzero(gray < 100) >= 16)
        confidence = 0.95 if defect else 0.55
        return defect, confidence, uncertainty_from_confidence(confidence)


@dataclass(frozen=True)
class RecognitionOutput:
    """Planned per-observation recognizer output; embeddings have a fixed dimension."""

    class_probabilities: np.ndarray
    visual_embedding: np.ndarray
    uncertainty: float


class FixtureRecognizer:
    """Expose binary fixture probabilities through the multiclass output contract."""

    def __init__(self) -> None:
        self.fixture = InspectionVision()

    def predict(self, image: np.ndarray) -> RecognitionOutput:
        defect, confidence, _ = self.fixture.predict(image)
        p = np.array([1 - confidence, confidence] if defect else [confidence, 1 - confidence])
        return RecognitionOutput(p, self.fixture.encode(image), predictive_entropy(p))


class ResNet18Recognizer:
    """Load a trained six-class checkpoint and predict from uint8 RGB images.

    Required checkpoint fields are ``model_state``, ``class_names``, and
    ``image_size``. ``architecture`` defaults to ``resnet18`` and ``temperature``
    to 1. A calibration JSON can override the temperature and must contain the
    matching ``best_checkpoint_sha256``. Checkpoints must use tensors and
    primitive Python values so PyTorch's restricted loader can read them without
    arbitrary pickle execution.

    CUDA construction disables TF32 for cuDNN convolution and CUDA matmul across
    the process. This preserves FP32 inference precision when moving between
    batch validation and single-image prediction; callers sharing the process
    should keep these settings for consistent recognizer outputs.
    """

    def __init__(self, checkpoint_path, device="cpu", calibration_path=None) -> None:
        import torch

        from vision.model import ResNet18Classifier

        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint must be a dictionary")
        if checkpoint.get("architecture", "resnet18") != "resnet18":
            raise ValueError("checkpoint architecture must be resnet18")
        if checkpoint.get("class_names") not in (list(ResNet18Classifier.class_names),
                                                 tuple(ResNet18Classifier.class_names)):
            raise ValueError("checkpoint class_names must match the fixed six-class order")
        image_size = checkpoint.get("image_size")
        if type(image_size) is not int or image_size <= 0:
            raise ValueError("checkpoint image_size must be a positive integer")
        temperature = checkpoint.get("temperature", 1.0)
        self._validate_temperature(temperature)
        if calibration_path is not None:
            calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
            if not isinstance(calibration, dict) or "temperature" not in calibration:
                raise ValueError("calibration must include a temperature")
            if "class_names" in calibration and calibration["class_names"] != list(ResNet18Classifier.class_names):
                raise ValueError("calibration class_names must match the fixed six-class order")
            recorded_hash = calibration.get("best_checkpoint_sha256")
            if (not isinstance(recorded_hash, str) or len(recorded_hash) != 64
                    or any(char not in "0123456789abcdef" for char in recorded_hash)):
                raise ValueError("calibration best_checkpoint_sha256 must be a SHA-256 hash")
            checkpoint_hash = hashlib.sha256()
            with Path(checkpoint_path).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checkpoint_hash.update(chunk)
            if checkpoint_hash.hexdigest() != recorded_hash:
                raise ValueError("calibration checkpoint checksum mismatch")
            temperature = calibration["temperature"]
            self._validate_temperature(temperature)
        if not isinstance(checkpoint.get("model_state"), dict):
            raise ValueError("checkpoint model_state must be a state dictionary")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.image_size = image_size
        self.temperature = float(temperature)
        self.class_names = tuple(ResNet18Classifier.class_names)
        self.model = ResNet18Classifier(pretrained=False)
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.model.to(self.device).eval()

    @staticmethod
    def _validate_temperature(temperature) -> None:
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("temperature must be finite and positive")

    def predict(self, image: np.ndarray) -> RecognitionOutput:
        """Return calibrated probabilities, a 512-vector, and entropy in nats."""
        import torch

        from vision.preprocessing import preprocess_rgb

        inputs = preprocess_rgb(image, image_size=self.image_size).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits, embeddings = self.model.forward_with_embedding(inputs)
            probabilities = torch.softmax(logits / self.temperature, dim=1)
        p = probabilities[0].float().cpu().numpy()
        embedding = embeddings[0].float().cpu().numpy()
        return RecognitionOutput(p, embedding, predictive_entropy(p))
