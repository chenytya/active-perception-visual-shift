"""Stage 3B: endpoint feasibility mask, stopping mechanisms and the replay of logged rollouts (CPU only)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from integration.adaptive_stop import (BUDGET, ENTROPY_STOP, MARGIN_STOP, NO_FEASIBLE_VIEW, POLICY_STOP, RISK_COST_STOP,
                                       AdaptiveStopWorker, StopConfig, decide_before_move, feasibility_mask, replay_prefix,
                                       risk_cost_stop)
from policy.actions import ACTIONS, Action
from policy.offline import FixedSequencePolicy
from policy.stop_rules import RiskModel, StopRule, signals_from_fused
from simulation.camera_views import VIEW_IDS, CameraViewPlanner
from vision.inference import RecognitionOutput

ROOT = Path(__file__).resolve().parents[1]
ALL_BUT_CLOSER = [v for v in VIEW_IDS if v != "CLOSER"]
UNSURE = [0.4, 0.3, 0.1, 0.1, 0.05, 0.05]          # entropy 1.4, margin 0.1
SURE = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]        # entropy 0.28, margin 0.94


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Recognizer:
    def __init__(self, rows):
        self.rows, self.calls = list(rows), 0

    def predict(self, image):
        row = self.rows[min(self.calls, len(self.rows) - 1)]
        self.calls += 1
        return RecognitionOutput(np.array(row, dtype=float), np.full(512, float(self.calls)), 0.0)


class LogitPolicy:
    """A frozen-checkpoint stand-in: fixed preferences, illegal actions masked to -inf (as the real networks do)."""

    def __init__(self, preferences):
        self.preferences = np.array(preferences, dtype=float)
        self.masks = []

    def logits(self, state):
        self.masks.append(np.asarray(state.legal_action_mask).copy())
        values = self.preferences.copy()
        values[~np.asarray(state.legal_action_mask, dtype=bool)] = -np.inf
        return values

    def select(self, state):
        return ACTIONS[int(np.argmax(self.logits(state)))]


def risk_model():
    return RiskModel.from_json(json.loads((ROOT / "configs" / "r2_phase3_stage3b_r3_risk_model.json").read_text(encoding="utf-8")))


def make_worker(rows, *, bc=None, ppo=None):
    movers = {"bc_full": bc or LogitPolicy([0, 0, 0, 0, 5, 9]), "ppo_bc_nostop": ppo or LogitPolicy([1, 2, 3, 4, 5, -np.inf]),
              "fixed_sequence": FixedSequencePolicy()}
    return AdaptiveStopWorker(Recognizer(rows), movers, risk_model())


def run_closed_loop(worker, config, feasible, *, planned_time=lambda source, target: 1.0, fail_at=None, seed=None):
    """The driver loop of scripts/r2_phase3_stage3b_adaptive_stop.run_episode without a robot."""
    worker.configure(config, seed)
    planner = CameraViewPlanner()
    planner.reset()
    steps = []
    while True:
        protocol_legal = [bool(v) for v in planner.legal_action_mask]
        legal = feasibility_mask(protocol_legal, feasible).tolist()
        result = worker.observe(None, current_view=list(planner.current_view), history_mask=list(planner.history_mask),
                                legal_action_mask=legal, protocol_legal_action_mask=protocol_legal)
        if result["needs_planned_time"]:
            result = worker.resolve(planned_time(planner.current_view_id, result["proposed_move"]))
        step = {**result, "view_id": planner.current_view_id, "move": None}
        steps.append(step)
        if result["termination_reason"]:
            return steps, result["termination_reason"]
        target = result["action"]
        assert target in feasible, "an infeasible view was requested"
        duration = planned_time(planner.current_view_id, target)
        ok = fail_at != len(steps) - 1
        step["move"] = {"source": planner.current_view_id, "target": target, "success": ok, "planned_duration_s": duration,
                        "sim_execution_time_s": duration + 0.1, "failure_reasons": [] if ok else ["physx_contact"]}
        if not ok:
            return steps, "motion_failure"
        planner.step(Action(target))


# --------------------------------------------------------------------------- feasibility mask

def test_infeasible_closer_is_masked_and_stop_is_untouched():
    planner = CameraViewPlanner()
    planner.reset()
    mask = feasibility_mask(planner.legal_action_mask, ALL_BUT_CLOSER)
    assert not mask[ACTIONS.index(Action.CLOSER)]
    assert mask[ACTIONS.index(Action.STOP)] and mask[:4].all()
    assert feasibility_mask(planner.legal_action_mask, VIEW_IDS).tolist() == list(planner.legal_action_mask)
    with pytest.raises(ValueError):
        feasibility_mask(planner.legal_action_mask, ["SIDE"])


def test_visited_views_stay_masked():
    planner = CameraViewPlanner()
    planner.reset()
    planner.step(Action.LEFT)
    mask = feasibility_mask(planner.legal_action_mask, ALL_BUT_CLOSER)
    assert not mask[ACTIONS.index(Action.LEFT)] and not mask[ACTIONS.index(Action.CLOSER)]
    assert mask[ACTIONS.index(Action.RIGHT)] and mask[ACTIONS.index(Action.TOP)] and mask[ACTIONS.index(Action.BACK)]


def test_fixed_sequence_skips_the_infeasible_view_and_keeps_its_order():
    config = StopConfig(mover="fixed_sequence", external_rule="none")
    steps, reason = run_closed_loop(make_worker([UNSURE]), config, ALL_BUT_CLOSER)
    assert [s["view_id"] for s in steps] == ["FRONT", "TOP", "BACK", "LEFT"] and reason == BUDGET
    assert steps[0]["unmasked_move"] == "CLOSER" and steps[0]["mask_changed_choice"] and steps[0]["masked_infeasible_views"] == ["CLOSER"]
    steps, _ = run_closed_loop(make_worker([UNSURE]), config, VIEW_IDS)
    assert [s["view_id"] for s in steps] == ["FRONT", "CLOSER", "TOP", "BACK"] and not steps[0]["mask_changed_choice"]


def test_learned_selectors_choose_only_feasible_legal_actions_and_the_mask_is_applied_before_selection():
    bc, ppo = LogitPolicy([1, 2, 3, 4, 9, 0]), LogitPolicy([1, 2, 3, 4, 9, -np.inf])   # both prefer CLOSER
    for mover, policy in (("bc_full", bc), ("ppo_bc_nostop", ppo)):
        config = StopConfig(mover=mover, external_rule="none", learned_stop="mask" if mover == "bc_full" else "accept")
        steps, reason = run_closed_loop(make_worker([UNSURE], bc=bc, ppo=ppo), config, ALL_BUT_CLOSER)
        assert [s["view_id"] for s in steps] == ["FRONT", "BACK", "TOP", "RIGHT"] and reason == BUDGET
        assert steps[0]["unmasked_move"] == "CLOSER" and steps[0]["mask_changed_choice"]
        # The selector was called with CLOSER already masked: it never saw it as an option.
        first_decision_mask = policy.masks[0]
        assert not first_decision_mask[ACTIONS.index(Action.CLOSER)]
        assert steps[0]["policy_logits"][ACTIONS.index(Action.CLOSER)] is None


def test_random_samples_only_feasible_views():
    config = StopConfig(mover="random", external_rule="none")
    for seed in range(20):
        steps, _ = run_closed_loop(make_worker([UNSURE]), config, ALL_BUT_CLOSER, seed=seed)
        assert "CLOSER" not in [s["view_id"] for s in steps] and len(steps) == 4


def test_an_infeasible_view_does_not_use_the_observation_budget():
    worker = make_worker([UNSURE])
    steps, reason = run_closed_loop(worker, StopConfig(mover="fixed_sequence", external_rule="none"), ALL_BUT_CLOSER)
    assert len(steps) == 4 and worker.recognizer.calls == 4 and reason == BUDGET     # four real observations, none for CLOSER
    assert len(set(s["view_id"] for s in steps)) == 4


def test_no_feasible_view_ends_the_episode_explicitly():
    for mover in ("fixed_sequence", "ppo_bc_nostop", "bc_full"):
        config = StopConfig(mover=mover, external_rule="entropy")
        steps, reason = run_closed_loop(make_worker([UNSURE], bc=LogitPolicy([1, 2, 3, 4, 5, 0])), config, ["FRONT", "LEFT"])
        assert [s["view_id"] for s in steps] == ["FRONT", "LEFT"] and reason == NO_FEASIBLE_VIEW
        assert steps[-1]["action"] is None and steps[-1]["proposed_move"] is None
    # With nothing but FRONT the episode ends after one observation, also for a selector that could output STOP.
    steps, reason = run_closed_loop(make_worker([UNSURE]), StopConfig(mover="bc_full"), ["FRONT"])
    assert len(steps) == 1 and reason == NO_FEASIBLE_VIEW and not steps[0]["learned_stop_proposed"]


# --------------------------------------------------------------------------- stopping

def test_external_stops_need_the_minimum_number_of_views():
    signals = signals_from_fused([np.array(SURE)])
    for rule, threshold, reason in (("entropy", 0.7, ENTROPY_STOP), ("margin", 0.5, MARGIN_STOP)):
        two = StopConfig(mover="ppo_bc_nostop", external_rule=rule, threshold=threshold, min_views=2)
        one = StopConfig(mover="ppo_bc_nostop", external_rule=rule, threshold=threshold, min_views=1)
        assert decide_before_move(two, views=1, signals=signals, has_legal_move=True, learned_stop_proposed=False)[0] is None
        assert decide_before_move(one, views=1, signals=signals, has_legal_move=True, learned_stop_proposed=False)[0] == reason
        assert decide_before_move(two, views=2, signals=signals, has_legal_move=True, learned_stop_proposed=False)[0] == reason
        assert decide_before_move(two, views=4, signals=signals, has_legal_move=False, learned_stop_proposed=False)[0] == BUDGET


def test_margin_gate_accepts_or_refuses_the_learned_stop_and_the_entropy_stop_is_kept():
    unsure, sure = signals_from_fused([np.array(UNSURE)]), signals_from_fused([np.array(SURE)])
    gate = StopConfig(mover="bc_full", learned_stop="gate", gate_margin=0.25)
    reason, events = decide_before_move(gate, views=1, signals=unsure, has_legal_move=True, learned_stop_proposed=True)
    assert reason is None and events == {"external_stop": False, "learned_stop_proposed": True, "learned_stop_accepted": False}
    assert decide_before_move(gate, views=1, signals=unsure, has_legal_move=True, learned_stop_proposed=False)[1]["learned_stop_proposed"] is False
    reason, events = decide_before_move(gate, views=1, signals=sure, has_legal_move=True, learned_stop_proposed=True)
    assert reason == POLICY_STOP and events["learned_stop_accepted"] is True
    accept = StopConfig(mover="bc_full")
    assert decide_before_move(accept, views=1, signals=unsure, has_legal_move=True, learned_stop_proposed=True)[0] == POLICY_STOP
    mask = StopConfig(mover="bc_full", learned_stop="mask")
    assert decide_before_move(mask, views=1, signals=unsure, has_legal_move=True, learned_stop_proposed=True)[0] is None
    # The automatic entropy stop still fires first from the second view on.
    assert decide_before_move(gate, views=2, signals=sure, has_legal_move=True, learned_stop_proposed=True)[0] == ENTROPY_STOP


def test_gate_refusal_moves_to_the_best_feasible_view_in_the_closed_loop():
    bc = LogitPolicy([1, 2, 3, 4, 5, 9])                        # STOP first, then CLOSER, BACK, ...
    gate = StopConfig(mover="bc_full", learned_stop="gate", gate_margin=0.25)
    steps, reason = run_closed_loop(make_worker([UNSURE, UNSURE, SURE, SURE], bc=bc), gate, ALL_BUT_CLOSER)
    assert steps[0]["learned_stop_proposed"] and steps[0]["learned_stop_accepted"] is False and steps[0]["action"] == "BACK"
    assert [s["view_id"] for s in steps] == ["FRONT", "BACK", "TOP"] and reason == POLICY_STOP    # fused margin passes the gate at view 3
    accepted, reason = run_closed_loop(make_worker([UNSURE], bc=bc), StopConfig(mover="bc_full"), ALL_BUT_CLOSER)
    assert len(accepted) == 1 and reason == POLICY_STOP


def test_risk_cost_stop_is_the_r3_rule_with_seconds_as_cost():
    model = risk_model()
    config = StopConfig(mover="ppo_bc_nostop", external_rule="risk_cost", threshold=0.05)
    rule = StopRule("risk_cost", 0.05, risk_model=model, cost_weight=1.0)
    for row in (UNSURE, SURE, [0.6, 0.2, 0.1, 0.05, 0.03, 0.02]):
        signals = signals_from_fused([np.array(row), np.array(row)])
        risk = model.predict(signals)
        for seconds in (0.5, 1.0, 3.0, 6.0):
            assert risk_cost_stop(config, views=2, risk=risk, planned_time_s=seconds) == rule.should_stop(signals, seconds)
    risk = model.predict(signals_from_fused([np.array(SURE), np.array(SURE)]))
    assert not risk_cost_stop(config, views=1, risk=risk, planned_time_s=100.0)          # not eligible before min_views
    assert not risk_cost_stop(config, views=2, risk=risk, planned_time_s=None)           # no plan: the rule cannot stop
    assert risk_cost_stop(config, views=2, risk=risk, planned_time_s=100.0)


def test_risk_cost_decision_waits_for_the_planned_time():
    worker = make_worker([SURE])
    worker.configure(StopConfig(mover="ppo_bc_nostop", external_rule="risk_cost", threshold=10.0))
    kwargs = dict(current_view=[1, 0, 0, 0, 0, 0], history_mask=[1, 0, 0, 0, 0, 0], legal_action_mask=[True] * 5 + [True],
                  protocol_legal_action_mask=[True] * 6)
    first = worker.observe(None, **kwargs)
    assert not first["needs_planned_time"] and first["action"] == "CLOSER"                 # one view: not eligible, no plan needed
    second = worker.observe(None, **{**kwargs, "history_mask": [1, 0, 0, 0, 0, 1], "legal_action_mask": [True] * 4 + [False, True]})
    assert second["needs_planned_time"] and second["action"] is None and second["termination_reason"] is None
    with pytest.raises(ValueError):
        worker.observe(None, **kwargs)
    final = worker.resolve(2.0)
    assert final["termination_reason"] == RISK_COST_STOP and final["planned_time_s"] == 2.0 and final["external_stop"]


def test_worker_rejects_a_feasible_mask_that_is_not_a_subset_of_the_protocol_mask():
    worker = make_worker([UNSURE])
    worker.configure(StopConfig(mover="fixed_sequence"))
    with pytest.raises(ValueError):
        worker.observe(None, current_view=[1, 0, 0, 0, 0, 0], history_mask=[1, 0, 0, 0, 0, 0],
                       legal_action_mask=[True] * 6, protocol_legal_action_mask=[False] + [True] * 5)


def test_stop_config_validation():
    with pytest.raises(ValueError):
        StopConfig(mover="ppo_bc_nostop", learned_stop="gate", gate_margin=0.25)     # PPO-BC-NoSTOP has no learned STOP
    with pytest.raises(ValueError):
        StopConfig(mover="bc_full", learned_stop="gate")
    with pytest.raises(ValueError):
        StopConfig(mover="bc_full", min_views=5)
    config = StopConfig(mover="bc_full", learned_stop="gate", gate_margin=0.3)
    assert StopConfig.from_dict(config.to_dict()) == config


# --------------------------------------------------------------------------- replay of rollouts

def rollout_rows(seed):
    rng = np.random.default_rng(seed)
    rows = rng.dirichlet(np.full(6, 0.35), size=4)
    return rows.tolist()


CANDIDATES = [
    StopConfig(mover="bc_full"),
    StopConfig(mover="bc_full", learned_stop="gate", gate_margin=0.25),
    StopConfig(mover="bc_full", learned_stop="mask", external_rule="margin", threshold=0.4),
    StopConfig(mover="ppo_bc_nostop"),
    StopConfig(mover="ppo_bc_nostop", external_rule="margin", threshold=0.3),
    StopConfig(mover="ppo_bc_nostop", external_rule="margin", threshold=0.3, min_views=1),
    StopConfig(mover="ppo_bc_nostop", external_rule="risk_cost", threshold=0.08),
    StopConfig(mover="fixed_sequence"),
    StopConfig(mover="fixed_sequence", external_rule="risk_cost", threshold=0.05),
]


class BeliefBC(LogitPolicy):
    """Proposes STOP when the fused belief is peaked, so that learned STOPs occur at different steps."""

    def logits(self, state):
        values = super().logits(state)
        if state.legal_action_mask[-1]:
            values[-1] = 10.0 if float(np.max(state.class_probabilities)) > 0.45 else -10.0
        return values


@pytest.mark.parametrize("config", CANDIDATES, ids=lambda c: f"{c.mover}-{c.external_rule}-{c.learned_stop}-{c.min_views}")
def test_replay_of_a_move_only_rollout_equals_the_closed_loop_episode(config):
    """Every stopping mechanism of this stage ends at the same step, for the same reason, as the replayed prefix."""
    time_of = lambda source, target: 0.8 + 0.7 * VIEW_IDS.index(target) + 0.3 * VIEW_IDS.index(source)   # noqa: E731
    rollout_config = StopConfig(mover=config.mover, external_rule="none", learned_stop="mask" if config.mover == "bc_full" else "accept")
    for seed in range(40):
        rows = rollout_rows(seed)
        feasible = ALL_BUT_CLOSER if seed % 3 else list(VIEW_IDS)
        fail_at = 1 if seed % 7 == 0 else None
        make = lambda: make_worker(rows, bc=BeliefBC([1, 2, 3, 4, 5, 0]))   # noqa: E731
        rollout, _ = run_closed_loop(make(), rollout_config, feasible, planned_time=time_of, fail_at=fail_at)
        online, reason = run_closed_loop(make(), config, feasible, planned_time=time_of, fail_at=fail_at)
        replay = replay_prefix(rollout, config, risk_model())
        assert replay["last_step"] == len(online) - 1, seed
        assert replay["termination_reason"] == reason, seed
        assert [s["view_id"] for s in rollout[: len(online)]] == [s["view_id"] for s in online]
        assert np.allclose(rollout[len(online) - 1]["probabilities"], online[-1]["probabilities"])


def test_replay_refuses_a_rollout_that_was_stopped_early():
    steps, _ = run_closed_loop(make_worker([SURE]), StopConfig(mover="fixed_sequence"), VIEW_IDS)    # entropy stop at view 2
    assert len(steps) == 2
    with pytest.raises(ValueError):
        replay_prefix(steps, StopConfig(mover="fixed_sequence", external_rule="none"), risk_model())


# --------------------------------------------------------------------------- script: outcomes, selection, safety

@pytest.fixture(scope="module")
def script():
    return load_script("r2_phase3_stage3b_adaptive_stop")


def episode_from(steps, reason, class_index=0):
    failed = reason == "motion_failure"
    correct = steps[-1]["prediction"] == class_index
    return {"condition": "normal", "instance_id": "obj", "class_name": "mug", "class_index": class_index, "start_index": 0,
            "method": "m", "num_views": len(steps), "views": [s["view_id"] for s in steps], "steps": steps,
            "status": "failed" if failed else "completed", "termination_reason": reason, "motion_failure": "physx_contact" if failed else None,
            "belief_correct_at_end": correct, "correct": correct and not failed, "unresolved_termination": reason == NO_FEASIBLE_VIEW,
            "task_success": correct and not failed and reason != NO_FEASIBLE_VIEW, "infeasible_views": ["CLOSER"]}


def test_outcomes_count_executed_time_and_never_count_failed_or_unresolved_episodes_as_success(script):
    rows = [SURE, SURE, SURE, SURE]
    rollout, reason = run_closed_loop(make_worker(rows), StopConfig(mover="fixed_sequence", external_rule="none"), ALL_BUT_CLOSER)
    full = script.outcome_from_episode(episode_from(rollout, reason))
    assert full["task_success"] and full["motion_time_s"] == pytest.approx(3 * 1.1) and full["decisions_with_masked_view"] == 3
    entropy = script.outcome_from_replay(episode_from(rollout, reason), "m", StopConfig(mover="fixed_sequence"), risk_model())
    assert entropy["num_views"] == 2 and entropy["motion_time_s"] == pytest.approx(1.1) and entropy["termination_reason"] == ENTROPY_STOP
    failed, reason = run_closed_loop(make_worker(rows), StopConfig(mover="fixed_sequence", external_rule="none"), ALL_BUT_CLOSER, fail_at=1)
    outcome = script.outcome_from_episode(episode_from(failed, reason))
    assert not outcome["task_success"] and outcome["belief_correct_at_end"] and outcome["motion_time_s"] == pytest.approx(2.2)
    # A mechanism that stops before the failing move does not inherit the failure; one that goes on does.
    assert script.outcome_from_replay(episode_from(failed, reason), "m", StopConfig(mover="fixed_sequence"), risk_model())["task_success"]
    later = script.outcome_from_replay(episode_from(failed, reason), "m", StopConfig(mover="fixed_sequence", external_rule="margin", threshold=0.99), risk_model())
    assert not later["task_success"] and later["failed"] and later["motion_time_s"] == pytest.approx(2.2)
    unresolved, reason = run_closed_loop(make_worker(rows), StopConfig(mover="fixed_sequence", external_rule="none"), ["FRONT", "TOP"])
    outcome = script.outcome_from_episode(episode_from(unresolved, reason))
    assert reason == NO_FEASIBLE_VIEW and outcome["belief_correct_at_end"] and not outcome["task_success"] and outcome["unresolved_termination"]
    summary = script.summarize([full, outcome])
    assert summary["scheduled"] == 2 and summary["task_successes"] == 1 and summary["unresolved_terminations"] == 1
    assert summary["cost_per_successful_task_s"] == pytest.approx(3.3 + 1.1)       # all executed time over the successes
    assert script.summarize([outcome])["cost_per_successful_task_s"] is None        # undefined without a success


def test_selection_rule(script):
    reference = {"normal_task_success_min": 0.95, "max_drop_below_normal": 0.05}
    cell = lambda v: {"task_success": v}   # noqa: E731
    assert script.meets_reference({"normal": cell(0.96), "low_light": cell(0.91), "partial_occlusion": cell(0.93)}, reference)
    assert not script.meets_reference({"normal": cell(0.94), "low_light": cell(0.94), "partial_occlusion": cell(0.94)}, reference)
    assert not script.meets_reference({"normal": cell(1.0), "low_light": cell(0.94), "partial_occlusion": cell(1.0)}, reference)
    rows = [{"parameter": 0.2, "task_success": 0.93, "mean_motion_time_s": 1.0, "meets_reference": False},
            {"parameter": 0.4, "task_success": 0.96, "mean_motion_time_s": 2.0, "meets_reference": True},
            {"parameter": 0.5, "task_success": 0.96, "mean_motion_time_s": 2.0, "meets_reference": True},
            {"parameter": 0.6, "task_success": 0.97, "mean_motion_time_s": 3.0, "meets_reference": True}]
    best = script.choose(rows, "larger")
    assert best["parameter"] == 0.5 and best["targets_met_on_development"]          # cheapest admissible, tie to the larger margin
    assert script.choose(rows, "smaller")["parameter"] == 0.4
    none = script.choose([{**r, "meets_reference": False} for r in rows], "larger")
    assert none["parameter"] == 0.6 and not none["targets_met_on_development"]      # nothing admissible: highest task success


def test_methods_keep_the_frozen_budget_and_only_development_and_dev_test_objects_are_read(script):
    cfg = script.load_config()
    methods = {**script.control_methods(cfg), **script.rollout_methods(cfg), **script.smoke_methods(cfg)}
    assert all(m.max_views == 4 for m in methods.values())
    assert all(m.min_views == 2 for m in methods.values())
    control = script.control_methods(cfg)["control_ppo_entropy"]
    assert control.external_rule == "entropy" and control.threshold == 0.7000000000000001
    assert script.rollout_methods(cfg)["rollout_bc_full"].learned_stop == "mask"
    base = script.load_script("r2_robot_baselines")
    with pytest.raises(SystemExit):
        script.objects_for(base, "final_test")
    if base.MANIFEST.exists():
        dev, test = script.objects_for(base, "policy_val"), script.objects_for(base, "dev_test")
        assert len(dev) == 18 and len(test) == 12 and not {o["instance_id"] for o in dev} & {o["instance_id"] for o in test}
        assert all(o["split"] == "policy_val" for o in dev)


def test_risk_model_is_the_frozen_r3_record(script):
    cfg = script.load_config()
    assert script.text_sha(ROOT / cfg["risk_model"]["path"]) == cfg["risk_model"]["sha256"]
    assert script.load_risk_model(cfg).features == ("entropy", "confidence", "margin", "agreement", "latest_agrees",
                                                    "latest_view_entropy", "views_1", "views_2", "views_3")


def test_motion_safety_code_and_scene_configuration_are_the_published_stage_2_ones(script):
    """The planner, collision model, margins, execution checks and scene files have the hashes of the stage-2 run."""
    record = ROOT / "docs" / "results" / "r2_phase3_stage2" / "provenance.json"
    if not record.exists():
        pytest.skip("stage-2 provenance record not available")
    details = json.loads(record.read_text(encoding="utf-8"))["details"]
    published = {**details["phase2"]["files_sha256"], **details["stage2_files_sha256"]}
    safety = ["simulation/robot_arm/motion_planner.py", "simulation/robot_arm/robot_views.py", "simulation/robot_arm/kinematics.py",
              "simulation/robot_arm/panda_env.py", "simulation/robot_arm/visual_shift.py", "simulation/robot_arm/visual_shift_env.py",
              "simulation/robot_arm/tabletop.py", "configs/r2_robot_arm.yaml", "configs/r2_panda_collision_spheres.yaml",
              "configs/r2_phase3_stage2_visual_shift.yaml", "configs/r2_phase3_tabletop.yaml", "scripts/r2_robot_baselines.py",
              "integration/live_policy.py"]
    for path in safety:
        assert script.text_sha(ROOT / path) == published[path], path


def test_the_driver_executes_moves_only_through_the_unmodified_robot_interface(script):
    source = (ROOT / "scripts" / "r2_phase3_stage3b_adaptive_stop.py").read_text(encoding="utf-8")
    body = source.split("def run_episode(")[1].split("\ndef run(")[0]
    assert "robot.move_to(action.value)" in body and "TrajectoryExecutor" not in source and "teleport" not in body
    assert "world_margin" not in source.replace("robot.checker.world_margin_m", "")     # margins are read for the record, never set
