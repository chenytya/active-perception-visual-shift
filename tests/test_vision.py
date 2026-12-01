"""Vision tuple and uncertainty checks."""

from simulation.environment import InspectionEnvironment
from vision.inference import InspectionVision


def test_predict_detects_visible_defect() -> None:
    vision = InspectionVision()
    prediction, confidence, uncertainty = vision.predict(InspectionEnvironment().get_view(2))
    assert prediction is True
    assert confidence + uncertainty == 1.0
    assert vision.encode(InspectionEnvironment().get_view(0)).shape == (2,)


def test_entropy_handles_deterministic_and_uniform_predictions():
    import math
    import pytest
    from vision.uncertainty import predictive_entropy

    assert predictive_entropy([1, 0, 0]) == 0
    assert predictive_entropy([0.5, 0.5]) == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        predictive_entropy([0.1, 0.1])
    with pytest.raises(ValueError):
        predictive_entropy([-0.1, 1.1])
