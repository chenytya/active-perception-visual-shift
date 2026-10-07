"""Capture a four-view YCB RGB pilot with Isaac Sim 6.1."""

import argparse
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ASSET_PATH = "Isaac/Props/YCB/Axis_Aligned/025_mug.usd"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "ycb_camera_pilot"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for four PNGs and capture.json (default: %(default)s)",
    )
    parser.add_argument(
        "--actions",
        nargs="+",
        choices=("LEFT", "RIGHT", "TOP", "BACK", "CLOSER"),
        default=("LEFT", "TOP", "CLOSER"),
        help="Up to three camera movements after FRONT; STOP creates no image",
    )
    args = parser.parse_args()
    if len(args.actions) > 3:
        parser.error("At most three movements are allowed after the initial FRONT view")
    if len(set(args.actions)) != len(args.actions):
        parser.error("A view cannot be repeated within one capture episode")

    # Isaac Sim extensions must be imported only after SimulationApp starts.
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": True})
    environment = None
    exit_code = 0
    try:
        from isaacsim.storage.native import get_assets_root_path, path_join

        from policy.actions import Action
        from simulation.capture_episode import capture_episode
        from simulation.isaac_ycb_environment import IsaacYcbEnvironment

        asset_root = get_assets_root_path()
        if not asset_root:
            raise RuntimeError("Isaac Sim asset root is unavailable")
        asset_uri = path_join(asset_root, ASSET_PATH)
        environment = IsaacYcbEnvironment(
            simulation_app,
            asset_uri,
            resolution=(256, 256),
            radius_scale=3.0,
        )
        if hasattr(environment, "center") and hasattr(environment, "radius"):
            print(f"Object center: {environment.center}; camera radius: {environment.radius}")
        metadata_path = capture_episode(
            environment,
            tuple(Action(name) for name in args.actions),
            args.output_dir,
            asset_uri=asset_uri,
        )
        print(f"Saved output directory: {metadata_path.parent.resolve()}")
        print(f"Saved capture metadata: {metadata_path.resolve()}")
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            if environment is not None:
                environment.close()
        except BaseException:
            traceback.print_exc()
            exit_code = 1
        finally:
            simulation_app.close(exit_code=exit_code)
    # Some test doubles return from close(); Isaac Sim normally exits there.
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
