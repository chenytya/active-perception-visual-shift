"""CPU tests for the R2 Phase 2 robot baseline script (object set, seeds, aggregation, obstacle model)."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("r2_robot_baselines", ROOT / "scripts" / "r2_robot_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_object_set_is_the_twelve_dev_test_instances_disjoint_from_training() -> None:
    import json

    script = _script()
    objects = script.dev_test_objects()
    assert len(objects) == 12
    assert [o["class_name"] for o in objects] == [c for c in script.CLASS_NAMES for _ in range(2)]
    manifest = json.loads(script.MANIFEST.read_text(encoding="utf-8"))
    other = {i["instance_id"] for i in manifest["instances"] if i["split"] != "dev_test"}
    assert not other & {o["instance_id"] for o in objects}
    assert all(len(o["usd_sha256"]) == 64 for o in objects)


def test_random_seed_and_start_yaw_match_the_v3_benchmark() -> None:
    from evaluation.robustness import random_scene_seed
    from simulation.dataset_protocol import BASE_SEED, make_capture_setup

    script = _script()
    assert script.BASE_SEED == BASE_SEED
    group = {"instance_id": "objaverse_x", "start_index": 3, "seed": BASE_SEED + 3}
    assert script.random_scene_seed("objaverse_x", 3) == random_scene_seed(script.POLICY_SEED, group)
    a = make_capture_setup("objaverse_x", BASE_SEED + 2, "iid_normal", start_index=2, start_count=script.START_COUNT)
    b = make_capture_setup("objaverse_x", BASE_SEED + 2, "iid_normal", start_index=2, start_count=script.START_COUNT)
    assert a.start_yaw_degrees == b.start_yaw_degrees and 0 <= a.start_yaw_degrees < 360


def test_stage_definitions_and_methods() -> None:
    script = _script()
    assert script.STAGES["pilot"] == [0] and script.STAGES["extended"] == [0, 1, 2, 3]
    assert script.METHODS == ("front_only", "random", "fixed_sequence", "bc_full", "ppo_bc_nostop")
    assert len(script.ACTIVE) == 4 and 12 * 4 * len(script.ACTIVE) == 192


def test_aggregate_reports_required_metrics() -> None:
    script = _script()
    episodes = [
        {"correct": True, "num_views": 1, "robot_sim_time_s": 0.0, "planned_motion_time_s": 0.0, "task_completion_time_s": 0.1,
         "joint_path_length_rad": 0.0, "planning_wall_s": 0.0, "inference_wall_s": 0.1, "task_wall_s": 0.5, "robot_moves": 0,
         "render_wall_s": 0.2, "execution_wall_s": 0.0,
         "motion_success": True, "physx_contacts": 0, "final_entropy": 0.9, "unresolved": True, "termination_reason": "policy_stop"},
        {"correct": False, "num_views": 3, "robot_sim_time_s": 4.0, "planned_motion_time_s": 3.6, "task_completion_time_s": 4.5,
         "joint_path_length_rad": 5.0, "planning_wall_s": 0.2, "inference_wall_s": 0.3, "task_wall_s": 6.0, "robot_moves": 2,
         "render_wall_s": 0.6, "execution_wall_s": 2.5,
         "motion_success": True, "physx_contacts": 0, "final_entropy": 0.5, "unresolved": False, "termination_reason": "budget_exhausted"},
    ]
    row = script.aggregate(episodes)
    assert row["episodes"] == 2 and row["accuracy"] == 0.5 and row["mean_views"] == 2.0
    assert np.isclose(row["robot_sim_time_s"], 2.0) and np.isclose(row["sim_time_per_move_s"], 2.0)
    assert row["motion_success_rate"] == 1.0 and '"policy_stop": 1' in row["terminations"]
    assert np.isclose(row["estimated_task_time_s"], 2.3)   # legacy field name (task_completion_time_s) is still read


def test_object_radius_override_tightens_the_planner_cylinder() -> None:
    from simulation.robot_arm.panda_env import load_scene_config

    config = load_scene_config()
    bounds = (np.array([-0.0585, -0.0585, 0.30]), np.array([0.0585, 0.0585, 0.339]))   # bowl-like footprint
    boxed = next(o for o in config.obstacles(bounds) if o.name == "mug")
    tight = next(o for o in config.obstacles(bounds, 0.0585) if o.name == "mug")
    assert np.isclose(boxed.radius, 0.5 * np.hypot(0.117, 0.117)) and tight.radius == config.mug_collision_radius_m
    assert tight.height >= 0.039
