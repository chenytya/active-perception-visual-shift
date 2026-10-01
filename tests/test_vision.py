"""Vision tuple and uncertainty checks."""

from simulation.environment import InspectionEnvironment
from vision.inference import InspectionVision


def test_predict_detects_visible_defect() -> None:
    vision = InspectionVision()
    prediction, confidence, uncertainty = vision.predict(InspectionEnvironment().get_view(2))
    assert prediction is True
    assert confidence + uncertainty == 1.0
    assert vision.encode(InspectionEnvironment().get_view(0)).shape == (2,)
