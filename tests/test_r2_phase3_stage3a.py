"""CPU tests for the R2 Phase 3 stage-3A diagnosis: outcome labels, recovery denominators, clustered uncertainty, fusion, risk signals."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def d():
    spec = importlib.util.spec_from_file_location("r2_phase3_stage3a_diagnosis", ROOT / "scripts" / "r2_phase3_stage3a_diagnosis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(first, last, status="completed", instance="a"):
    return {"first_correct": first, "last_observed_correct": last, "execution_status": status, "task_success": last and status == "completed",
            "instance_id": instance}


def test_recognition_labels_are_exhaustive_and_independent_of_execution(d) -> None:
    assert [d.recognition_label(a, b) for a in (True, False) for b in (True, False)] == ["CC", "CW", "WC", "WW"]
    assert d.transition_class(False, True, 0.3) == "wrong_to_correct" and d.transition_class(True, False, -0.3) == "correct_to_wrong"
    assert d.transition_class(True, True, 0.1) == "correct_unchanged_p_true_up" and d.transition_class(True, True, 0.0) == "correct_unchanged_p_true_not_up"
    assert d.transition_class(False, False, -0.1) == "wrong_unchanged_p_true_not_up"


def test_recovery_rates_use_their_own_denominators(d) -> None:
    rows = [_row(False, True), _row(False, False), _row(False, True, "failed"), _row(True, True), _row(True, False)]
    r = d.recovery_rates(rows)
    # An aborted episode is not a completed recovery and not a task-level recovery, although its last observed belief was correct.
    assert (r["initial_wrong_scheduled"], r["initial_wrong_completed"], r["initial_wrong_completed_final_correct"], r["initial_wrong_task_success"]) == (3, 2, 1, 1)
    assert r["R_completed"] == pytest.approx(0.5) and r["R_task"] == pytest.approx(1 / 3)
    empty = d.recovery_rates([_row(True, True)])
    assert empty["R_completed"] is None and empty["R_task"] is None      # undefined, not zero


def test_cluster_bootstrap_resamples_objects_not_episodes(d) -> None:
    rows = [{"instance_id": "a", "v": 1.0}] * 4 + [{"instance_id": "b", "v": 0.0}] * 4
    low, high = d.cluster_bootstrap(rows, lambda x: float(np.mean([r["v"] for r in x])), samples=300, seed=1)
    assert (low, high) == (0.0, 1.0)                                      # with two objects the mean can only be 0, 0.5 or 1
    assert d.cluster_bootstrap(rows, lambda x: None, samples=10) is None
    assert d.cluster_bootstrap([], lambda x: 1.0) is None


def test_fusion_rules_and_signals(d) -> None:
    single = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    assert d.fuse(single, "mean") == pytest.approx([0.4, 0.5, 0.1])
    geometric = d.fuse(single, "geometric_mean")
    assert geometric.sum() == pytest.approx(1.0) and geometric.argmax() == 1
    assert d.fuse(single, "most_confident_view") == pytest.approx(single[1]) and d.fuse(single, "last_view_only") == pytest.approx(single[1])
    weighted = d.fuse(single, "entropy_weighted_mean")
    assert weighted.sum() == pytest.approx(1.0) and weighted[1] > 0.5     # the sharper view weighs more
    assert d.margin([0.6, 0.3, 0.1]) == pytest.approx(0.3) and d.entropy([1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        d.fuse(single, "unknown")


def test_risk_coverage_auroc_and_calibration(d) -> None:
    signal, correct = [0.9, 0.8, 0.7, 0.2], [True, True, True, False]
    rc = d.risk_coverage(signal, correct)
    assert rc["errors"] == 1 and rc["risk_at_coverage_0.5"] == 0.0 and rc["risk_at_coverage_1"] == pytest.approx(0.25)
    assert d.auroc([-s for s in signal], [not c for c in correct]) == 1.0 and d.auroc([1, 2], [False, False]) is None
    c = d.calibration([0.9, 0.9, 0.6, 0.6], [True, True, True, False])
    assert c["accuracy"] == 0.75 and c["ece_10_bins"] == pytest.approx(0.5 * 0.1 + 0.5 * 0.1)


def test_failed_moves_are_classified_by_cause_and_cost_nothing_when_not_executed(d) -> None:
    assert d.move_status({"success": True}) == "executed_ok" and d.move_status(None) is None
    assert d.move_status({"success": False, "failure_reasons": ["infeasible_viewpoint"]}) == "unreachable_endpoint"
    assert d.move_status({"success": False, "failure_reasons": ["planning_failed"]}) == "planner_failure"
    assert d.move_status({"success": False, "failure_reasons": ["physx_contact"]}) == "unsafe_or_failed_execution"
    episode = {"steps": [{"move": {"sim_execution_time_s": 1.5}}, {"move": {"success": False, "failure_reasons": ["infeasible_viewpoint"]}}, {"move": None}]}
    assert d.episode_cost(episode) == 1.5
