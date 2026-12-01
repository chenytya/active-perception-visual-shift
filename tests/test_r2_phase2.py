"""R2 Phase 2 CPU tests: robot-backed view environment and motion-cost re-scoring helpers."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KinematicFakeEnv:
    """Stands in for PandaSixViewEnv: joints follow targets exactly; camera pose from FK."""

    physics_dt = 1.0 / 120.0

    def __init__(self, config, kinematics, q):
        size = np.asarray(config.mug_nominal_size_m)
        lower = config.mug_center - size / 2.0
        self.mug_bounds = self.reference_bounds = (lower, lower + size)
        self.mug_yaw_deg = 0.0
        self.kinematics, self.q = kinematics, np.asarray(q, dtype=float)
        self.monitoring = False

    def get_joint_positions(self):
        return self.q.copy()

    def set_joint_position_targets(self, q, qd=None):
        self.q = np.asarray(q, dtype=float)

    def step(self):
        pass

    def start_contact_monitor(self):
        self.monitoring = True

    def stop_contact_monitor(self):
        self.monitoring = False
        return []

    def capture_rgb(self):
        return np.zeros((512, 512, 3), dtype=np.uint8)

    def camera_world_pose_usd(self):
        from simulation.robot_arm.camera_pose import USD_TO_OPTICAL

        pose = self.kinematics.camera_pose(self.q)
        pose[:3, :3] = pose[:3, :3] @ USD_TO_OPTICAL  # optical -> USD (the diagonal flip is its own inverse)
        return pose

    def set_mug_yaw(self, yaw):
        self.mug_yaw_deg = yaw

    def scene_parameters(self):
        return {"fake": True}

    def close(self):
        pass


@pytest.fixture(scope="module")
def robot():
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.panda_env import load_scene_config
    from simulation.robot_arm.robot_views import RobotViewEnvironment

    config = load_scene_config()
    kinematics = PandaKinematics(world_to_base=config.world_to_base, mount=config.mount)
    q_front = config.raw["views"]["start_configurations"]["FRONT"]
    return RobotViewEnvironment(KinematicFakeEnv(config, kinematics, q_front), config)


def test_robot_view_environment_moves_between_views_with_logged_costs(robot) -> None:
    robot.current_view_id = "FRONT"
    first = len(robot.moves)
    for view in ("CLOSER", "TOP", "BACK"):
        image = robot.capture_view(view)
        assert image.shape == (512, 512, 3)
        move = robot.moves[-1]
        assert move["success"] and move["moved"] and move["target"] == view
        assert move["final_camera_position_error_m"] < 1e-3 and move["within_joint_limits"]
        assert move["joint_path_length_rad"] > 0 and move["planned_duration_s"] > 0
        position, orientation = robot.camera_pose_error(view)
        assert position < 1e-3 and orientation < 0.1
    assert [m["source"] for m in robot.moves[first:]] == ["FRONT", "CLOSER", "TOP"]
    robot.capture_view("BACK")  # already there: no motion, zero cost
    assert robot.moves[-1]["moved"] is False and robot.moves[-1]["joint_path_length_rad"] == 0.0


def test_robot_view_environment_live_interface(robot) -> None:
    position, orientation = robot.actual_camera_pose
    assert len(position) == 3 and len(orientation) == 4 and np.isclose(np.linalg.norm(orientation), 1.0)
    assert np.isclose(robot.radius, 3.0 * max(robot.config.mug_nominal_size_m))
    assert robot.scene_parameters["observer"] == "franka_eye_in_hand"
    assert all(r["source"].startswith("local refinement") for r in robot.ik_report.values())


def test_robot_view_environment_drives_the_live_episode_loop(robot, tmp_path) -> None:
    from integration.live_policy import MatchedLiveEnvironment, run_live_episode

    class ScriptedBridge:
        """Two observations: move to LEFT, then stop on budget-like termination."""

        def __init__(self):
            self.calls = 0

        def request(self, payload):
            if payload["operation"] == "reset":
                return {"reset": True}
            self.calls += 1
            done = self.calls == 2
            return {"probabilities": [1, 0, 0, 0, 0, 0], "entropy": 0.0, "prediction": 0, "num_views": self.calls,
                    "unresolved": False, "action": None if done else "LEFT",
                    "termination_reason": "confidence_threshold" if done else None}

    record = run_live_episode(MatchedLiveEnvironment(robot), ScriptedBridge(), tmp_path / "episode")
    assert [t["view_id"] for t in record["trace"]] == ["FRONT", "LEFT"]
    assert record["total_cost_normalized"] > 0.9   # FRONT -> LEFT is sqrt(2) radii in a straight line


def test_spearman_and_robot_cost_table() -> None:
    analysis = _load_script("r2_motion_cost_analysis")
    assert np.isclose(analysis.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert np.isclose(analysis.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert np.isclose(analysis.spearman([1, 1, 2], [1, 1, 2]), 1.0)  # ties averaged
    costs = analysis.load_robot_costs(ROOT / "docs" / "results" / "r2" / "transitions_isaac.csv")
    assert len(costs["time_s"]) == 30 and all(v > 0 for v in costs["time_s"].values())
    assert ("FRONT", "CLOSER") in costs["joint_rad"] and ("FRONT", "FRONT") not in costs["joint_rad"]
    # Straight-line camera distances are symmetric even where the executed paths are not.
    for (a, b), value in costs["euclid_norm"].items():
        assert np.isclose(value, costs["euclid_norm"][(b, a)], atol=1e-6)
