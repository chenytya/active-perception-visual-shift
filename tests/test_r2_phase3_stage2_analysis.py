"""CPU tests for the R2 Phase 3 stage-2 analysis: per-episode rows, cell summaries, paired comparison, failure attribution."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("mug", "bottle", "can", "bowl", "camera", "laptop")


@pytest.fixture(scope="module")
def analysis():
    spec = importlib.util.spec_from_file_location("r2_phase3_stage2_analysis", ROOT / "scripts" / "r2_phase3_stage2_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _move(target, success=True, failure=None, sim=2.0):
    if failure == "infeasible_viewpoint":
        return {"source": "FRONT", "target": target, "success": False, "failure_reasons": [failure], "error": "x"}
    return {"source": "FRONT", "target": target, "success": success, "failure_reasons": [] if success else [failure], "moved": True,
            "planned_duration_s": sim - 0.3, "sim_execution_time_s": sim, "joint_path_length_rad": 2.5, "planning_wall_s": 0.1,
            "execution_wall_s": 1.0, "planned_min_world_clearance_m": 0.03, "executed_min_world_clearance_m": 0.029,
            "executed_min_self_clearance_m": 0.05, "sim_max_tracking_error_rad": 0.004, "final_camera_position_error_m": 1e-4,
            "physx_robot_scene_contacts": 0 if success else 2}


def _episode(condition, method, instance="obj", start=0, class_index=0, predictions=(0,), reason="policy_stop", failed_move=None, views=None):
    """An episode whose fused prediction after each view is ``predictions``; ``failed_move`` ends it with a motion failure."""
    views = views or ["FRONT", "LEFT", "TOP", "BACK"][:len(predictions)]
    steps = []
    for k, (view, prediction) in enumerate(zip(views, predictions)):
        p = [0.02] * 6
        p[prediction] = 0.9
        last = k == len(predictions) - 1
        move = None
        if not last:
            move = _move(views[k + 1])
        elif failed_move:
            move = _move("CLOSER", success=False, failure=failed_move)
        steps.append({"index": k, "view_id": view, "probabilities": p, "prediction": prediction, "entropy": 0.5,
                      "action": None if last and not failed_move else "X", "move": move})
    failed = failed_move is not None
    correct = predictions[-1] == class_index and not failed
    moves = [s["move"] for s in steps if s["move"] and "planned_duration_s" in s["move"]]
    return {"condition": condition, "method": method, "class_name": CLASSES[class_index], "class_index": class_index, "instance_id": instance,
            "start_index": start, "status": "failed" if failed else "completed", "views": views, "num_views": len(views),
            "termination_reason": "motion_failure" if failed else reason, "motion_failure": failed_move, "predicted_class": CLASSES[predictions[-1]],
            "correct": correct, "belief_correct_at_end": predictions[-1] == class_index, "final_entropy": 0.5,
            "planned_motion_time_s": sum(m["planned_duration_s"] for m in moves), "robot_sim_time_s": sum(m["sim_execution_time_s"] for m in moves),
            "joint_path_length_rad": 2.5 * len(moves), "planning_wall_s": 0.1 * len(moves), "execution_wall_s": 1.0 * len(moves),
            "inference_wall_s": 0.05, "render_wall_s": 0.3, "physx_contacts": sum(m["physx_robot_scene_contacts"] for m in moves),
            "max_camera_position_error_m": 2e-4, "steps": steps}


def test_episode_row_separates_stops_failures_and_first_view(analysis) -> None:
    row = analysis.episode_row(_episode("normal", "bc_full", predictions=(1, 0), reason="confidence_threshold"))
    assert row["task_success"] and row["confidence_stop"] and not row["learned_stop"] and not row["first_view_correct"]
    assert row["moves_requested"] == row["moves_planned"] == row["moves_succeeded"] == 1 and row["robot_sim_time_s"] == 2.0
    wrong_stop = analysis.episode_row(_episode("low_light", "bc_full", predictions=(1,), reason="policy_stop"))
    assert wrong_stop["wrong_learned_stop"] and wrong_stop["learned_stop"] and not wrong_stop["task_success"] and wrong_stop["moves_requested"] == 0
    # An infeasible view: requested, never planned or executed, and the episode fails even though the belief is right.
    infeasible = analysis.episode_row(_episode("normal", "ppo_bc_nostop", predictions=(0,), failed_move="infeasible_viewpoint"))
    assert not infeasible["task_success"] and infeasible["belief_correct_at_end"] and infeasible["infeasible_viewpoint"] == 1
    assert infeasible["moves_requested"] == 1 and infeasible["moves_planned"] == 0 and infeasible["robot_sim_time_s"] == 0.0
    contact = analysis.episode_row(_episode("normal", "random", predictions=(0, 0), failed_move="physx_contact"))
    assert contact["moves_planned"] == 2 and contact["moves_succeeded"] == 1 and contact["physx_contacts"] == 2 and contact["infeasible_viewpoint"] == 0


def test_summary_uses_all_scheduled_episodes_as_the_denominator(analysis) -> None:
    episodes = [_episode("normal", "x", predictions=(0,)), _episode("normal", "x", predictions=(1, 0), reason="confidence_threshold"),
                _episode("normal", "x", predictions=(1,)), _episode("normal", "x", predictions=(0,), failed_move="infeasible_viewpoint"),
                _episode("normal", "x", predictions=(0, 0, 0, 1), reason="budget_exhausted")]
    s = analysis.summarize([analysis.episode_row(e) for e in episodes])
    assert s["episodes"] == 5 and s["completed"] == 4 and s["failed"] == 1 and s["failure_kinds"] == {"infeasible_viewpoint": 1}
    assert s["task_success"] == 2 and s["task_success_rate"] == pytest.approx(0.4)        # the failed episode stays in the denominator
    assert s["accuracy_completed"] == pytest.approx(0.5) and s["belief_accuracy_at_end"] == pytest.approx(0.6)
    assert (s["learned_stop"], s["confidence_stop"], s["budget_exhausted"], s["motion_failure"]) == (2, 1, 1, 1)
    assert s["wrong_learned_stop"] == 1 and s["wrong_learned_stop_rate"] == pytest.approx(0.2) and s["wrong_confidence_stop"] == 0
    assert s["first_view_accuracy"] == pytest.approx(0.6) and s["wrong_first_view_recovered"] == 1 and s["correct_first_view_lost"] == 1
    assert s["moves_requested"] == 5 and s["moves_planned"] == 4 and s["planning_success_rate"] == pytest.approx(0.8)
    assert s["execution_success_rate"] == 1.0 and s["infeasible_viewpoint_requests"] == 1 and s["physx_contacts"] == 0
    assert s["robot_sim_time_s"] == pytest.approx((0 + 2 + 0 + 0 + 6) / 5) and s["mean_views"] == pytest.approx((1 + 2 + 1 + 1 + 4) / 5)


def test_paired_comparison_matches_object_orientation_and_method(analysis) -> None:
    rows = {}
    for start in range(4):
        for instance, good in (("a", True), ("b", False)):
            normal = _episode("normal", "bc_full", instance, start, predictions=(0,))
            shifted = _episode("low_light", "bc_full", instance, start, predictions=(0, 0) if good else (1,), reason="policy_stop")
            other = _episode("normal", "random", instance, start, predictions=(1,))       # another method: never mixed in
            for e in (normal, shifted, other):
                rows[(e["condition"], instance, start, e["method"])] = analysis.episode_row(e)
    p = analysis.paired(rows, "low_light", "bc_full", samples=200, seed=0)
    assert p["pairs"] == 8 and p["task_success_normal"] == 8 and p["task_success_shift"] == 4
    assert p["task_success_difference"] == pytest.approx(-0.5) and p["success_to_failure"] == 4 and p["failure_to_success"] == 0
    # Resampling whole objects: with two objects that differ completely the interval spans both extremes.
    assert p["task_success_difference_ci95"][0] == pytest.approx(-1.0) and p["task_success_difference_ci95"][1] == pytest.approx(0.0)
    assert p["mean_views_difference"] == pytest.approx(0.5) and p["robot_sim_time_difference_s"] == pytest.approx(1.0)
    assert p["different_view_sequence"] == 4 and p["same_view_sequence"] == 4 and p["different_second_action"] == 4
    assert analysis.paired(rows, "partial_occlusion", "bc_full", samples=10, seed=0)["pairs"] == 0


def test_failures_are_attributed_without_blaming_recognition_for_motion(analysis) -> None:
    row = lambda **kw: analysis.episode_row(_episode("normal", **kw))   # noqa: E731
    assert analysis.attribute(row(method="ppo_bc_nostop", predictions=(0,), failed_move="infeasible_viewpoint"), False) == "infeasible_viewpoint"
    assert analysis.attribute(row(method="random", predictions=(0,), failed_move="planning_failed"), False) == "planning_failure"
    assert analysis.attribute(row(method="random", predictions=(0, 0), failed_move="physx_contact"), False) == "physx_collision"
    assert analysis.attribute(row(method="random", predictions=(0, 0), failed_move="did_not_settle"), False) == "execution_failure"
    assert analysis.attribute(row(method="front_only", predictions=(1,)), True) == "single_view_recognition_error"
    assert analysis.attribute(row(method="bc_full", predictions=(1,), reason="policy_stop"), True) == "premature_learned_stop"
    assert analysis.attribute(row(method="bc_full", predictions=(0, 1), reason="confidence_threshold"), True) == "confident_wrong_recognition"
    exhausted = row(method="random", predictions=(0, 0, 0, 1), reason="budget_exhausted")
    assert analysis.attribute(exhausted, True) == "poor_viewpoint_choice" and analysis.attribute(exhausted, False) == "recognition_error"
