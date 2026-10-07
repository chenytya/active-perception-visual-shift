"""Run the CPU synthetic fixture through the action-based recognition loop."""

from integration.controller import run_recognition
from policy.inference import ActiveViewPolicy
from simulation.environment import ActionFixtureEnvironment
from vision.inference import FixtureRecognizer


def main() -> None:
    # This entropy threshold belongs to the binary fixture, not the research config.
    result = run_recognition(
        ActionFixtureEnvironment(), FixtureRecognizer(), ActiveViewPolicy(), stop_threshold=0.25,
    )
    print(result)


if __name__ == "__main__":
    main()
