"""Deterministic camera-view choices for the Isaac Sim pilot."""

import pytest


def test_reset_starts_at_front_with_matching_state_vectors() -> None:
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    assert planner.reset() == "FRONT"
    assert planner.current_view_id == "FRONT"
    assert planner.current_view == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert planner.history_mask == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert planner.legal_action_mask == (True, True, True, True, True, True)


def test_movement_records_destination_and_masks_visited_action() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    assert planner.step(Action.LEFT) == "LEFT"
    assert planner.current_view_id == "LEFT"
    assert planner.current_view == (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    assert planner.history_mask == (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    assert planner.legal_action_mask == (False, True, True, True, True, True)


def test_revisiting_a_view_is_rejected_without_changing_state() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    planner.step(Action.LEFT)
    with pytest.raises(ValueError):
        planner.step(Action.LEFT)
    assert planner.current_view_id == "LEFT"
    assert planner.history_mask == (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)


def test_stop_is_legal_for_policy_but_controller_handles_it() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    assert planner.legal_action_mask[-1]
    with pytest.raises(ValueError, match="STOP"):
        planner.step(Action.STOP)
    assert planner.current_view_id == "FRONT"


def test_four_observation_budget_blocks_further_movement_until_reset() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    for action in (Action.LEFT, Action.RIGHT, Action.TOP):
        planner.step(action)
    assert planner.legal_action_mask == (False, False, False, False, False, True)
    with pytest.raises(ValueError, match="budget"):
        planner.step(Action.BACK)
    assert planner.current_view_id == "TOP"
    assert planner.history_mask == (1.0, 1.0, 1.0, 1.0, 0.0, 0.0)

    planner.reset()
    assert planner.current_view_id == "FRONT"
    assert planner.legal_action_mask == (True, True, True, True, True, True)


def test_fixed_z_up_view_positions_are_relative_to_object_center() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    center = (1.0, 2.0, 3.0)
    expected = {
        "FRONT": (1.0, 0.0, 3.0),
        "LEFT": (-1.0, 2.0, 3.0),
        "RIGHT": (3.0, 2.0, 3.0),
        "TOP": (1.0, 2.0, 5.0),
        "BACK": (1.0, 4.0, 3.0),
        "CLOSER": (1.0, 1.0, 3.0),
    }
    for view_id, position in expected.items():
        assert planner.view_position(view_id, center, radius=2.0) == position
    assert planner.position(center, radius=2.0) == expected["FRONT"]
    planner.step(Action.TOP)
    assert planner.position(center, radius=2.0) == expected["TOP"]


def test_nonpositive_radius_and_unknown_view_are_rejected() -> None:
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    with pytest.raises(ValueError, match="radius"):
        planner.position((0.0, 0.0, 0.0), radius=0.0)
    with pytest.raises(ValueError, match="radius"):
        planner.view_position("LEFT", (0.0, 0.0, 0.0), radius=-1.0)
    with pytest.raises(ValueError, match="view"):
        planner.view_position("OTHER", (0.0, 0.0, 0.0), radius=1.0)


def test_movement_cost_is_euclidean_distance_between_current_and_target_views() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    assert planner.movement_cost(Action.CLOSER, radius=2.0) == pytest.approx(1.0)
    assert planner.movement_cost(Action.LEFT, radius=2.0) == pytest.approx(2.0 * 2**0.5)
    planner.step(Action.LEFT)
    assert planner.movement_cost(Action.RIGHT, radius=2.0) == pytest.approx(4.0)


def test_stop_has_no_movement_cost_and_bad_radius_is_rejected() -> None:
    from policy.actions import Action
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    with pytest.raises(ValueError, match="STOP"):
        planner.movement_cost(Action.STOP, radius=2.0)
    with pytest.raises(ValueError, match="radius"):
        planner.movement_cost(Action.LEFT, radius=-2.0)


def test_invalid_action_does_not_change_planner_state() -> None:
    from simulation.camera_views import CameraViewPlanner

    planner = CameraViewPlanner()
    with pytest.raises(ValueError, match="action"):
        planner.step("LEFT")
    with pytest.raises(ValueError, match="action"):
        planner.movement_cost("LEFT", radius=1.0)
    assert planner.current_view_id == "FRONT"


def test_view_position_rejects_a_non_3d_center() -> None:
    from simulation.camera_views import CameraViewPlanner

    with pytest.raises(ValueError, match="center"):
        CameraViewPlanner.view_position("FRONT", (0.0, 0.0), radius=1.0)
