"""Environment interface checks."""

import pytest

from simulation.environment import InspectionEnvironment


def test_get_view_and_invalid_view() -> None:
    env = InspectionEnvironment()
    assert env.get_view(0).shape == (64, 64, 3)
    with pytest.raises(ValueError):
        env.get_view(99)
