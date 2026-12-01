"""Regression tests for the R2 Phase 2 finalization: motion-failure handling, resume validation,
timing fields, log verification and the demo camera indicator projection."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
META = {"instance_id": "obj", "class_name": "mug", "class_index": 0, "stage_object": "dev_test", "start_index": 0}


def _script():
    spec = importlib.util.spec_from_file_location("r2_robot_baselines", ROOT / "scripts" / "r2_robot_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeEnv:
    def __init__(self):
        self.captures = 0
        self.teleports = 0

    def capture_rgb(self):
        self.captures += 1
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def teleport(self, q, settle_steps=0):
        self.teleports += 1


class FakeRobot:
    """Stands in for RobotViewEnvironment; ``outcomes`` gives each move's result (dict, or an exception to raise)."""

    def __init__(self, outcomes):
        self.env = FakeEnv()
        self.outcomes = list(outcomes)
        self.current_view_id = "FRONT"
        self.phase = "episode"
        self.q_views = {"FRONT": np.zeros(7)}
        self.requested = []

    def camera_pose_error(self, view):
        return 1e-4, 0.01

    def move_to(self, view):
        self.requested.append(view)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            self.current_view_id = None
            raise outcome
        record = {"source": self.current_view_id, "target": view, "moved": True, "plan_method": "direct",
                  "planned_duration_s": 1.0, "sim_execution_time_s": 1.2, "joint_path_length_rad": 2.0, "camera_path_length_m": 0.4,
                  "planning_wall_s": 0.05, "execution_wall_s": 0.3, "physx_robot_scene_contacts": 0, "within_joint_limits": True,
                  "final_camera_position_error_m": 1e-4, "final_camera_orientation_error_deg": 0.01,
                  "planned_min_world_clearance_m": 0.03, "success": True, "failure_reasons": [], **outcome}
        self.current_view_id = view if record["success"] else None
        return record


class ScriptedBridge:
    """Always asks for the next view of a fixed order and never stops by itself before the budget."""

    ORDER = ("CLOSER", "TOP", "BACK")

    def __init__(self):
        self.observations = 0

    def request(self, payload):
        if payload["operation"] == "configure":
            self.observations = 0
            return {"configured": payload["method"]}
        self.observations += 1
        done = self.observations >= 4
        return {"probabilities": [0.5, 0.1, 0.1, 0.1, 0.1, 0.1], "entropy": 1.5, "prediction": 0, "num_views": self.observations,
                "unresolved": True, "action": None if done else self.ORDER[self.observations - 1],
                "termination_reason": "budget_exhausted" if done else None, "inference_wall_s": 0.02}


def test_successful_episode_logs_consistent_chain_and_timing(tmp_path) -> None:
    script = _script()
    robot = FakeRobot([{}, {}, {}])
    episode = script.run_episode(robot, ScriptedBridge(), tmp_path / "ok", "fixed_sequence", dict(META))
    assert episode["views"] == ["FRONT", "CLOSER", "TOP", "BACK"] and episode["status"] == "completed"
    assert episode["termination_reason"] == "budget_exhausted" and episode["motion_success"] and episode["correct"]
    assert np.isclose(episode["planned_motion_time_s"], 3.0) and np.isclose(episode["robot_sim_time_s"], 3.6)
    assert np.isclose(episode["compute_wall_s"], episode["planning_wall_s"] + episode["inference_wall_s"])
    assert np.isclose(episode["estimated_task_time_s"], episode["robot_sim_time_s"] + episode["compute_wall_s"])
    assert {"render_wall_s", "execution_wall_s", "request_wall_s", "task_wall_s"} <= set(episode)
    assert script.check_episode_structure(episode) == []
    assert json.loads((tmp_path / "ok" / "episode.json").read_text())["views"] == episode["views"]


@pytest.mark.parametrize("outcome, kind", [
    ({"success": False, "failure_reasons": ["physx_contact"], "physx_robot_scene_contacts": 3}, "physx_contact"),
    ({"success": False, "failure_reasons": ["did_not_settle", "camera_pose_error"]}, "did_not_settle+camera_pose_error"),
    (RuntimeError("planner exploded"), "execution_error"),
])
def test_failed_move_ends_the_episode_immediately(tmp_path, outcome, kind) -> None:
    script = _script()
    robot = FakeRobot([{}, outcome, {}])            # second move fails; a third must never be requested
    bridge = ScriptedBridge()
    episode = script.run_episode(robot, bridge, tmp_path / "fail", "fixed_sequence", dict(META))
    assert robot.requested == ["CLOSER", "TOP"]      # no move after the failure
    assert robot.env.captures == 2 and bridge.observations == 2   # no image or classification after the failure
    assert episode["views"] == ["FRONT", "CLOSER"]   # the unreached view is not counted as observed
    assert episode["status"] == "failed" and episode["termination_reason"] == "motion_failure"
    assert episode["motion_success"] is False and episode["motion_failure"] == kind
    assert episode["correct"] is False and episode["belief_correct_at_end"] is True
    assert episode["steps"][-1]["move"]["success"] is False
    assert robot.env.teleports == 1 and robot.current_view_id == "FRONT"   # recovered for the next episode
    assert script.check_episode_structure(episode) == []


def test_structure_check_flags_an_episode_that_continued_after_a_failed_move(tmp_path) -> None:
    script = _script()
    episode = script.run_episode(FakeRobot([{}, {}, {}]), ScriptedBridge(), tmp_path / "e", "fixed_sequence", dict(META))
    episode["steps"][0]["move"]["success"] = False     # what the pre-fix loop could produce
    assert any("continued after a failed move" in text for text in script.check_episode_structure(episode))
    episode["steps"][0]["move"]["success"] = True
    episode["termination_reason"] = "confidence_threshold"
    assert any("logged values imply budget_exhausted" in text for text in script.check_episode_structure(episode))


def test_move_success_requires_settling_and_pose(tmp_path) -> None:
    """RobotViewEnvironment.move_to: a robot that does not reach the goal must not report success."""
    from simulation.robot_arm.kinematics import PandaKinematics
    from simulation.robot_arm.panda_env import load_scene_config
    from simulation.robot_arm.robot_views import MotionError, RobotViewEnvironment
    # Loaded by path: an installed third-party package named ``tests`` can shadow this folder.
    spec = importlib.util.spec_from_file_location("r2_phase2_fixtures", ROOT / "tests" / "test_r2_phase2.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    KinematicFakeEnv = fixtures.KinematicFakeEnv

    config = load_scene_config()
    kinematics = PandaKinematics(world_to_base=config.world_to_base, mount=config.mount)
    q_front = config.raw["views"]["start_configurations"]["FRONT"]

    class Stuck(KinematicFakeEnv):
        def set_joint_position_targets(self, q, qd=None):
            self.q = self.q + 0.5 * (np.asarray(q, dtype=float) - self.q) * 0.0   # joints never move

    robot = RobotViewEnvironment(Stuck(config, kinematics, q_front), config)
    robot.current_view_id = "FRONT"
    move = robot.move_to("CLOSER")
    assert move["success"] is False and {"did_not_settle", "camera_pose_error"} <= set(move["failure_reasons"])
    assert robot.current_view_id is None

    class Contact(KinematicFakeEnv):
        def stop_contact_monitor(self):
            return [{"min_separation_m": -0.001, "robot_actor": "/World/Panda/panda_hand", "scene_collider": "/World/Mug"}]

    robot = RobotViewEnvironment(Contact(config, kinematics, q_front), config)
    robot.current_view_id = "FRONT"
    move = robot.move_to("CLOSER")
    assert move["success"] is False and move["failure_reasons"] == ["physx_contact"]

    class Crash(KinematicFakeEnv):
        def step(self):
            raise OSError("physics stepped into a wall")

    robot = RobotViewEnvironment(Crash(config, kinematics, q_front), config)
    robot.current_view_id = "FRONT"
    with pytest.raises(MotionError) as caught:
        robot.move_to("CLOSER")
    assert caught.value.kind == "execution_error" and robot.current_view_id is None


def test_resume_is_refused_when_the_experiment_definition_differs(tmp_path) -> None:
    script = _script()
    models = {"recognizer": "a" * 64, "calibration": "b" * 64, "bc_full": "c" * 64, "ppo_bc_nostop": "d" * 64}
    provenance = script.build_provenance(model_hashes=models)
    script.check_resume(tmp_path, provenance)                  # empty folder: writes the record
    saved = json.loads((tmp_path / "provenance.json").read_text())
    assert saved["fingerprint"] == provenance["fingerprint"] and "commit" in saved["git"]
    script.check_resume(tmp_path, provenance)                  # same definition: accepted
    other = script.build_provenance(model_hashes={**models, "bc_full": "e" * 64})
    assert script.provenance_differences(provenance, other) == ["models_sha256.bc_full"]
    with pytest.raises(SystemExit, match="different experiment definition"):
        script.check_resume(tmp_path, other)
    changed_code = script.build_provenance(read=lambda path: b"changed" if path.endswith("robot_views.py") else (ROOT / path).read_bytes(),
                                           model_hashes=models)
    with pytest.raises(SystemExit):
        script.check_resume(tmp_path, changed_code)
    # An episode that carries another fingerprint cannot be mixed in either.
    episode = tmp_path / "episodes" / "obj" / "start_00" / "random"
    episode.mkdir(parents=True)
    (episode / "episode.json").write_text(json.dumps({"provenance_fingerprint": "0" * 64}))
    with pytest.raises(SystemExit, match="different provenance fingerprint"):
        script.check_resume(tmp_path, provenance)


def test_resume_is_refused_without_a_provenance_record(tmp_path) -> None:
    script = _script()
    episode = tmp_path / "episodes" / "obj" / "start_00" / "random"
    episode.mkdir(parents=True)
    (episode / "episode.json").write_text("{}")
    with pytest.raises(SystemExit, match="no provenance.json"):
        script.check_resume(tmp_path, script.build_provenance(model_hashes={"recognizer": "a"}))


def test_provenance_ignores_line_endings() -> None:
    script = _script()
    assert script.text_sha(b"a\r\nb\r\n") == script.text_sha(b"a\nb\n") != script.text_sha(b"a\nc\n")


def test_recomputed_summary_matches_aggregate(tmp_path) -> None:
    script = _script()
    good = script.run_episode(FakeRobot([{}, {}, {}]), ScriptedBridge(), tmp_path / "a", "fixed_sequence", dict(META))
    bad = script.run_episode(FakeRobot([{"success": False, "failure_reasons": ["physx_contact"]}]), ScriptedBridge(),
                             tmp_path / "b", "fixed_sequence", {**META, "start_index": 1})
    table = script.recompute_summary([good, bad])[("extended", "fixed_sequence")]
    row = script.aggregate([good, bad])
    for key in ("accuracy", "mean_views", "robot_sim_time_s", "joint_path_length_rad", "motion_success_rate"):
        assert np.isclose(table[key], row[key]), key
    assert table["accuracy"] == 0.5 and row["failed_episodes"] == 1
    assert table["terminations"] == {"budget_exhausted": 1, "motion_failure": 1}


def test_camera_indicator_projection() -> None:
    from simulation.robot_arm.camera_pose import look_at_rotation_usd, project_points_usd_camera

    eye, target = np.array([1.0, -1.0, 1.0]), np.array([0.0, 0.0, 0.3])
    rotation = look_at_rotation_usd(eye, target)
    kwargs = dict(focal_length_mm=18.0, horizontal_aperture_mm=20.955, width=704, height=528)
    pixels, depth = project_points_usd_camera([target, target + [0, 0, 0.1], eye - 0.5 * (target - eye)], eye, rotation, **kwargs)
    assert np.allclose(pixels[0], (352.0, 264.0))                 # the look-at point is the image center
    assert pixels[1, 1] < pixels[0, 1] and np.isclose(pixels[1, 0], 352.0, atol=1e-6)   # world up is image up
    assert depth[0] > 0 and depth[2] < 0                          # behind the camera -> negative depth
    right = target + 0.1 * rotation[:, 0]
    assert project_points_usd_camera(right, eye, rotation, **kwargs)[0][0, 0] > 352.0
