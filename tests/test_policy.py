"""End-to-end control flow and policy interface checks."""

from integration.controller import run_inspection
from policy.inference import ActiveViewPolicy
from simulation.environment import InspectionEnvironment
from vision.inference import InspectionVision


def test_active_view_reaches_visible_defect() -> None:
    env = InspectionEnvironment()
    result = run_inspection(env, InspectionVision(), ActiveViewPolicy(env.view_ids))
    assert result.view_history == (0, 2)
    assert result.decision is True
    assert result.human_fallback is False


def test_budget_uses_human_fallback() -> None:
    env = InspectionEnvironment()
    result = run_inspection(env, InspectionVision(), ActiveViewPolicy(env.view_ids), max_observations=1)
    assert result.decision is None
    assert result.human_fallback is True
