"""Run one synthetic inspection from image to decision or fallback."""

from integration.controller import run_inspection
from policy.inference import ActiveViewPolicy
from simulation.environment import InspectionEnvironment
from vision.inference import InspectionVision


def main() -> None:
    """Print the complete placeholder pipeline result."""
    env = InspectionEnvironment()
    result = run_inspection(env, InspectionVision(), ActiveViewPolicy(env.view_ids))
    print(result)


if __name__ == "__main__":
    main()
