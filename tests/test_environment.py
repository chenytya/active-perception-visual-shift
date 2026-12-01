"""Environment interface checks."""

import pytest

from simulation.environment import InspectionEnvironment


def test_get_view_and_invalid_view() -> None:
    env = InspectionEnvironment()
    assert env.get_view(0).shape == (64, 64, 3)
    with pytest.raises(ValueError):
        env.get_view(99)


def test_action_fixture_updates_view_history_and_masks():
    from policy.actions import ACTIONS, Action
    from simulation.environment import ActionFixtureEnvironment

    env = ActionFixtureEnvironment()
    env.reset()
    assert env.history_mask.tolist() == [1, 0, 0]
    env.step(Action.BACK)
    assert env.history_mask.tolist() == [1, 0, 1]
    assert not env.legal_action_mask[ACTIONS.index(Action.BACK)]
    assert env.legal_action_mask[ACTIONS.index(Action.STOP)]
    with pytest.raises(ValueError):
        env.step(Action.BACK)
