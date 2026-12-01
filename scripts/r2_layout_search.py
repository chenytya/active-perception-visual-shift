"""R2 layout design search: which robot placements and camera mounts reach all six views?

For every (camera mount, view radius, base distance, base bearing, base height) in the
grid, the scene from ``configs/r2_robot_arm.yaml`` is rebuilt with that placement and
each view is counted as reachable when at least one converged IK solution is within the
joint limits and collision-free under the planner's sphere model (same margins as the
demo). This is a reachability screen only: it does not plan transitions.

    python scripts/r2_layout_search.py --output docs/results/r2/layout_search.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.camera_views import VIEW_IDS  # noqa: E402
from simulation.robot_arm.camera_pose import CameraMount  # noqa: E402

MOUNTS = {
    # name: (tilt from the approach axis in degrees, optical center in the panda_hand frame)
    "forward_realsense": None,                      # cuMotion URDF RealSense mount, looks along the approach
    "tilt45": (45.0, (0.06, -0.035, 0.05)),
    "side90": (90.0, (0.07, -0.035, 0.03)),         # the R2 configuration
}


def evaluate(params):
    from simulation.robot_arm.kinematics import IKSettings, PandaKinematics
    from simulation.robot_arm.motion_planner import CollisionChecker
    from simulation.robot_arm.panda_env import load_scene_config

    mount_name, radius, distance, bearing_deg, base_dz, seeds = params
    config = load_scene_config()
    center = config.mug_center
    bearing = math.radians(bearing_deg)
    base_xy = (center[0] + distance * math.cos(bearing), center[1] + distance * math.sin(bearing))
    base_z = float(center[2] + base_dz)
    yaw = math.degrees(math.atan2(center[1] - base_xy[1], center[0] - base_xy[0]))
    config = replace(config, base_position_m=(base_xy[0], base_xy[1], base_z), base_yaw_deg=yaw)
    spec = MOUNTS[mount_name]
    mount = CameraMount() if spec is None else CameraMount.tilted(*spec)
    kinematics = PandaKinematics(world_to_base=config.world_to_base, mount=mount)
    checker = CollisionChecker(kinematics, config.obstacles(), world_margin_m=config.planning["world_margin_m"],
                               self_margin_m=config.planning["self_margin_m"])
    from simulation.robot_arm.camera_pose import build_view_targets

    targets = build_view_targets(center, radius, mount=mount, world_to_base=config.world_to_base)
    row = {"mount": mount_name, "radius_m": radius, "base_distance_m": distance, "base_bearing_deg": bearing_deg,
           "base_height_minus_mug_center_m": base_dz}
    reachable = 0
    for view in VIEW_IDS:
        solutions = kinematics.solve_ik_all(targets[view].camera_pose_optical, random_seeds=seeds, rng_seed=1,
                                            settings=IKSettings(max_iterations=150))
        valid = [s for s in solutions if checker.is_valid(s.q)]
        row[f"{view}_kinematic"] = len(solutions)
        row[f"{view}_collision_free"] = len(valid)
        reachable += bool(valid)
    row["reachable_views"] = reachable
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_layout_search.csv")
    parser.add_argument("--seeds", type=int, default=32, help="random IK starts per view")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    grid = [(*p, args.seeds) for p in itertools.product(
        MOUNTS, [0.2, 0.25, 0.3, 0.35097], [0.38, 0.42, 0.45, 0.55], [-90.0, -135.0], [-0.3, -0.1, 0.0])]
    with Pool(args.workers) as pool:
        rows = pool.map(evaluate, grid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = {}
    for row in rows:
        key = (row["mount"], row["radius_m"])
        best[key] = max(best.get(key, 0), row["reachable_views"])
    print("max reachable views per (mount, radius):")
    for (mount, radius), count in sorted(best.items()):
        print(f"  {mount:18s} r={radius:.3f} m: {count}/6")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
