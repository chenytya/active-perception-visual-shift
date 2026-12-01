"""Stage 3C: robot-time reranking of the frozen selectors under the shared risk-cost STOP (CPU only)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from integration.adaptive_stop import AdaptiveStopWorker, StopConfig, feasibility_mask
from integration.cost_aware_selection import MOVES, SLOT, CostAwareWorker, SelectionConfig, cheapest, rerank
from policy.actions import ACTIONS, Action
from policy.offline import FixedSequencePolicy
from policy.stop_rules import RiskModel
from simulation.camera_views import VIEW_IDS, CameraViewPlanner
from vision.inference import RecognitionOutput

ROOT = Path(__file__).resolve().parents[1]
UNSURE = [0.4, 0.3, 0.1, 0.1, 0.05, 0.05]
SURE = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
INF = -np.inf
# Planned seconds from any view: LEFT is far, CLOSER is near.
SECONDS = {"LEFT": 4.0, "RIGHT": 2.0, "TOP": 1.5, "BACK": 2.5, "CLOSER": 0.7}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return load_script("r2_phase3_stage3c_cost_aware_selection")


class Recognizer:
    def __init__(self, rows):
        self.rows, self.calls = list(rows), 0

    def predict(self, image):
        row = self.rows[min(self.calls, len(self.rows) - 1)]
        self.calls += 1
        return RecognitionOutput(np.array(row, dtype=float), np.full(512, float(self.calls)), 0.0)


class LogitPolicy:
    def __init__(self, preferences):
        self.preferences = np.array(preferences, dtype=float)

    def logits(self, state):
        values = self.preferences.copy()
        values[~np.asarray(state.legal_action_mask, dtype=bool)] = -np.inf
        return values

    def select(self, state):
        return ACTIONS[int(np.argmax(self.logits(state)))]


def risk_model():
    return RiskModel.from_json(json.loads((ROOT / "configs" / "r2_phase3_stage3b_r3_risk_model.json").read_text(encoding="utf-8")))


BC = [3.0, 1.0, 2.0, 0.5, 2.5, 9.0]            # prefers LEFT, then CLOSER; STOP logit highest (must be masked)
PPO = [1.0, 2.0, 3.0, 4.0, 3.5, -np.inf]       # prefers BACK, then CLOSER


def make_worker(rows, **policies):
    defaults = {"bc_move_only": LogitPolicy(BC), "ppo_bc_nostop": LogitPolicy(PPO), "robot_cost_bc": LogitPolicy(BC[::-1][1:] + [9.0])}
    return CostAwareWorker(Recognizer(rows), {**defaults, **policies}, risk_model())


def drive(worker, config, feasible=VIEW_IDS, seconds=SECONDS, unplannable=()):
    """The driver loop of the stage-3C script without a robot. Returns the logged steps and the plans requested."""
    worker.configure(config)
    planner = CameraViewPlanner()
    planner.reset()
    steps, plans = [], []
    while True:
        protocol_legal = [bool(v) for v in planner.legal_action_mask]
        legal = feasibility_mask(protocol_legal, feasible).tolist()
        result = worker.observe(None, current_view=list(planner.current_view), history_mask=list(planner.history_mask),
                                legal_action_mask=legal, protocol_legal_action_mask=protocol_legal)
        if result["needs_candidate_costs"]:
            plans.append(list(result["candidates"]))
            result = worker.resolve_costs({v: None if v in unplannable else seconds[v] for v in result["candidates"]})
        elif result["needs_planned_time"]:
            plans.append([result["proposed_move"]])
            result = worker.resolve(seconds[result["proposed_move"]])
        steps.append({**result, "view_id": planner.current_view_id})
        if result["termination_reason"]:
            return steps, plans
        assert result["action"] in feasible
        planner.step(Action(result["action"]))


# --------------------------------------------------------------------------- reranking

def legal_mask(*illegal):
    return [a.value not in illegal for a in MOVES]


def test_zero_weight_reranking_returns_the_frozen_choice_and_its_tie_break():
    logits = [1.0, 2.0, 2.0, 0.0, 1.5, 7.0]
    for weight in (0.0,):
        choice = rerank(logits, legal_mask(), SECONDS, weight)
        assert choice["move"] == choice["original_move"] == MOVES[int(np.argmax(logits[:-1]))] == Action.RIGHT   # first of the tie
    masked = [INF, 2.0, 2.0, 0.0, 1.5, 7.0]
    assert rerank(masked, legal_mask("LEFT"), {k: v for k, v in SECONDS.items() if k != "LEFT"}, 0.0)["move"] == Action.RIGHT


def test_reranking_subtracts_weight_times_seconds_over_feasible_views_only():
    choice = rerank(BC, legal_mask(), SECONDS, 0.25)       # LEFT 3-1=2.0, CLOSER 2.5-0.175=2.325
    assert choice["move"] == Action.CLOSER and choice["original_move"] == Action.LEFT and not choice["fallback"]
    assert choice["scores"] == pytest.approx([2.0, 0.5, 1.625, -0.125, 2.325])
    # The STOP logit never takes part, whatever its value.
    assert rerank(BC[:-1] + [100.0], legal_mask(), SECONDS, 0.25)["move"] == Action.CLOSER
    # An infeasible view cannot be chosen however cheap it would be.
    masked = [3.0, 1.0, 2.0, 0.5, INF, 9.0]
    choice = rerank(masked, legal_mask("CLOSER"), {k: v for k, v in SECONDS.items() if k != "CLOSER"}, 5.0)
    assert choice["move"] == Action.TOP and choice["scores"][4] is None
    with pytest.raises(ValueError):
        rerank([3.0, 1.0, 2.0, 0.5, 2.5, 9.0], legal_mask("CLOSER"), SECONDS, 0.25)     # finite logit on a masked view
    with pytest.raises(ValueError):
        rerank(BC, legal_mask(), SECONDS, -1.0)


def test_missing_estimate_falls_back_to_the_frozen_choice_and_invents_no_duration():
    costs = {**SECONDS, "TOP": None}
    choice = rerank(BC, legal_mask(), costs, 1.0)
    assert choice["fallback"] and choice["move"] == Action.LEFT and choice["scores"] is None
    assert rerank(BC, legal_mask(), {**SECONDS, "TOP": float("inf")}, 1.0)["fallback"]
    cheap = cheapest(legal_mask(), costs, Action.CLOSER)
    assert cheap["fallback"] and cheap["move"] == Action.CLOSER


def test_cheapest_view_takes_the_shortest_planned_move_with_a_deterministic_tie_break():
    assert cheapest(legal_mask(), SECONDS, Action.TOP)["move"] == Action.CLOSER
    tie = {"LEFT": 1.0, "RIGHT": 1.0, "TOP": 1.0, "BACK": 1.0, "CLOSER": 1.0}
    assert cheapest(legal_mask(), tie, Action.TOP)["move"] == Action.LEFT
    assert cheapest(legal_mask("LEFT", "CLOSER"), {"RIGHT": 2.0, "TOP": 1.5, "BACK": 2.5}, Action.TOP)["move"] == Action.TOP


# --------------------------------------------------------------------------- configuration

def test_selection_config_validation_and_the_frozen_stop_rule():
    config = SelectionConfig("bc_move_only", 0.25)
    stop = config.stop_config()
    assert stop == StopConfig(mover="bc_full", external_rule="risk_cost", threshold=0.10, min_views=2, learned_stop="mask", max_views=4)
    assert SelectionConfig("ppo_bc_nostop").stop_config().learned_stop == "accept"
    assert SelectionConfig.from_dict(config.to_dict()) == config
    assert not SelectionConfig("fixed_sequence").plans_all_candidates and SelectionConfig("cheapest_feasible").plans_all_candidates
    for bad in (dict(selector="oracle"), dict(selector="fixed_sequence", move_weight=0.1), dict(selector="cheapest_feasible", move_weight=0.1),
                dict(selector="bc_move_only", move_weight=-0.1), dict(selector="bc_move_only", move_weight=float("nan")),
                dict(selector="bc_move_only", min_views=5)):
        with pytest.raises(ValueError):
            SelectionConfig(**bad)
    assert set(SLOT.values()) == {"fixed_sequence", "bc_full", "ppo_bc_nostop"}


# --------------------------------------------------------------------------- closed loop

@pytest.mark.parametrize("selector,slot,prefs", [("bc_move_only", "bc_full", BC), ("ppo_bc_nostop", "ppo_bc_nostop", PPO), ("fixed_sequence", "fixed_sequence", None)])
def test_zero_weight_episode_is_the_stage_3b_episode(selector, slot, prefs):
    """Same observations and masks: the stage-3C worker at weight 0 and the stage-3B worker decide identically."""
    rows = [UNSURE, UNSURE, [0.5, 0.3, 0.1, 0.05, 0.03, 0.02], SURE]
    config = SelectionConfig(selector)
    steps, plans = drive(make_worker(rows), config, feasible=[v for v in VIEW_IDS if v != "CLOSER"])
    reference = AdaptiveStopWorker(Recognizer(rows), {slot: LogitPolicy(prefs) if prefs else FixedSequencePolicy()}, risk_model())
    reference.configure(config.stop_config())
    planner = CameraViewPlanner()
    planner.reset()
    for step in steps:
        protocol_legal = [bool(v) for v in planner.legal_action_mask]
        legal = feasibility_mask(protocol_legal, [v for v in VIEW_IDS if v != "CLOSER"]).tolist()
        expected = reference.observe(None, current_view=list(planner.current_view), history_mask=list(planner.history_mask),
                                     legal_action_mask=legal, protocol_legal_action_mask=protocol_legal)
        if expected["needs_planned_time"]:
            expected = reference.resolve(SECONDS[expected["proposed_move"]])
        for key in ("action", "termination_reason", "proposed_move", "planned_time_s", "risk", "probabilities", "policy_logits", "external_stop"):
            assert step[key] == expected[key], key
        if expected["action"]:
            planner.step(Action(expected["action"]))
    assert all(len(p) == 1 for p in plans)                 # zero weight never plans the other candidates
    assert not any(s["action_changed"] or s["cost_fallback"] for s in steps)


def test_positive_weight_changes_the_view_and_logs_both_decisions():
    steps, plans = drive(make_worker([UNSURE] * 4), SelectionConfig("bc_move_only", 0.25))
    first = steps[0]
    assert first["original_move"] == "LEFT" and first["action"] == "CLOSER" and first["action_changed"]
    assert first["candidate_costs"] == SECONDS and plans[0] == [a.value for a in MOVES]
    assert first["stop_changed"] is None and first["original_stop"] is None and first["planned_time_s"] is None   # one view: STOP not eligible
    second = steps[1]
    assert second["num_views"] == 2 and "CLOSER" not in second["candidates"]
    assert second["planned_time_s"] == second["candidate_costs"][second["proposed_move"]]
    assert second["original_stop"] in (True, False) and second["stop_changed"] in (True, False)
    assert steps[-1]["termination_reason"] in ("budget_exhausted", "risk_cost_stop")
    assert len({s["view_id"] for s in steps}) == len(steps)                 # no view twice


def test_a_cheaper_view_lowers_the_stop_threshold_on_the_same_state():
    # After two views the risk of this belief is between 0.10 x 0.7 s and 0.10 x 4 s: the frozen rule stops
    # before the far view and goes on to the near one.
    rows = [UNSURE, [0.86, 0.06, 0.03, 0.02, 0.02, 0.01]]
    seconds = {**SECONDS, "RIGHT": 0.1}                   # RIGHT is taken first by any positive weight
    worker = make_worker(rows + [SURE, SURE], bc_move_only=LogitPolicy([3.0, 2.95, 0.0, 0.0, 2.9, 9.0]))
    steps, _ = drive(worker, SelectionConfig("bc_move_only", 0.25), seconds=seconds)
    second = steps[1]
    risk = second["risk"]
    assert 0.10 * 0.7 < risk <= 0.10 * 4.0, risk
    assert second["original_move"] == "LEFT" and second["proposed_move"] == "CLOSER"
    assert second["original_stop"] is True and second["external_stop"] is False and second["stop_changed"] is True
    assert second["action"] == "CLOSER" and second["termination_reason"] is None


def test_stop_uses_the_planned_time_of_the_chosen_view_and_never_a_missing_one():
    rows = [UNSURE, [0.86, 0.06, 0.03, 0.02, 0.02, 0.01], SURE, SURE]
    worker = make_worker(rows)
    worker.configure(SelectionConfig("bc_move_only", 0.25))
    planner = CameraViewPlanner()
    planner.reset()

    def observe():
        legal = [bool(v) for v in planner.legal_action_mask]
        return worker.observe(None, current_view=list(planner.current_view), history_mask=list(planner.history_mask),
                              legal_action_mask=legal, protocol_legal_action_mask=legal)

    first = observe()
    first = worker.resolve_costs({v: SECONDS[v] for v in first["candidates"]})
    planner.step(Action(first["action"]))
    second = observe()
    with pytest.raises(ValueError):
        worker.resolve_costs({"LEFT": 1.0})                                   # not exactly the candidates
    worker.waiting = second
    resolved = worker.resolve_costs({v: None for v in second["candidates"]})   # no plan for any candidate
    assert resolved["cost_fallback"] and resolved["external_stop"] is False and resolved["planned_time_s"] is None
    assert resolved["action"] == resolved["original_move"] and resolved["termination_reason"] is None


def test_cheapest_view_selector_and_its_fallback_in_the_closed_loop():
    steps, plans = drive(make_worker([UNSURE] * 4), SelectionConfig("cheapest_feasible"))
    assert [s["action"] for s in steps[:3]] == ["CLOSER", "TOP", "RIGHT"] and steps[-1]["termination_reason"] in ("budget_exhausted", "risk_cost_stop")
    assert len(plans[0]) == 5
    steps, _ = drive(make_worker([UNSURE] * 4), SelectionConfig("cheapest_feasible"), unplannable=("LEFT",))
    assert steps[0]["cost_fallback"] and steps[0]["action"] == FixedSequencePolicy().order[0].value


def test_no_feasible_view_and_the_budget_end_the_episode_as_in_stage_3b():
    steps, _ = drive(make_worker([UNSURE] * 4), SelectionConfig("ppo_bc_nostop", 1.0), feasible=["FRONT", "TOP"])
    assert [s["view_id"] for s in steps] == ["FRONT", "TOP"] and steps[-1]["termination_reason"] in ("no_feasible_view", "risk_cost_stop")
    steps, _ = drive(make_worker([UNSURE] * 4), SelectionConfig("ppo_bc_nostop", 1.0), seconds={k: 0.0 for k in SECONDS})
    assert len(steps) == 4 and steps[-1]["termination_reason"] == "budget_exhausted"   # zero-second moves never satisfy risk <= 0


def test_a_selector_without_a_checkpoint_is_refused_not_substituted():
    worker = CostAwareWorker(Recognizer([UNSURE]), {"bc_move_only": LogitPolicy(BC)}, risk_model())
    with pytest.raises(ValueError):
        worker.configure(SelectionConfig("ppo_robot_cost"))
    with pytest.raises(ValueError):
        worker.configure(SelectionConfig("robot_cost_bc"))


# --------------------------------------------------------------------------- script rules

def row(success, time, weight=0.0, meets=False):
    return {"task_success": success, "mean_motion_time_s": time, "move_weight": weight, "meets_reference": meets}


def test_selection_order(script):
    rows = [row(0.96, 2.0, 0.1, True), row(0.97, 1.5, 0.5, True), row(0.99, 3.0, 0.25, False)]
    assert script.rank(rows)[0]["move_weight"] == 0.5                       # admissible: lowest cost
    rows = [row(0.90, 2.0, 0.5), row(0.92, 3.0, 1.0), row(0.92, 3.0, 0.25), row(0.92, 2.5, 2.0)]
    assert [r["move_weight"] for r in script.rank(rows)] == [2.0, 0.25, 1.0, 0.5]   # success, then cost, then smaller weight


def test_relative_screening(script):
    rule = {"success_tolerance": 0.02, "cost_ratio_max": 0.95, "success_gain": 0.02}
    control = {"pooled": row(0.90, 2.0)}
    assert script.passes_screening({"pooled": row(0.88, 1.9)}, control, rule)["passes"]         # 2 points lower, 5% cheaper
    assert not script.passes_screening({"pooled": row(0.87, 1.0)}, control, rule)["passes"]     # too much success lost
    assert not script.passes_screening({"pooled": row(0.90, 1.95)}, control, rule)["passes"]    # neither cheaper nor better
    assert script.passes_screening({"pooled": row(0.92, 2.5)}, control, rule)["passes"]         # 2 points higher


def test_methods_use_the_frozen_stop_and_only_permitted_objects(script):
    cfg = script.load_config()
    methods = script.pilot_methods(cfg)
    assert len(methods) == 15 and set(script.CONTROLS) <= set(methods)
    assert all(m.stop_rate == 0.10 and m.min_views == 2 and m.max_views == 4 for m in methods.values())
    assert all(m.move_weight == 0 for n, m in methods.items() if n in script.CONTROLS or n.startswith(("c3", "c7")))
    assert sorted(m.move_weight for n, m in methods.items() if n.startswith("c2_bc_w")) == cfg["grids"]["bc_move_only"]
    assert cfg["evaluation"]["split"] == "dev_test" and cfg["development"]["split"] == "policy_val" and cfg["roles"]["final_test"] == "never_read"
    assert not set(cfg["development"]["pilot_starts"]) & set(cfg["development"]["extension_starts"])
    base = load_script("r2_robot_baselines")
    with pytest.raises(SystemExit):
        script.split_objects(base, "final_test")
    train = script.split_objects(base, "train", 2)
    assert len(train) == 12 and {i["split"] for i in train} == {"train"}
    assert len(script.split_objects(base, "policy_val")) == 18 and len(script.split_objects(base, "dev_test")) == 12
    budget = cfg["budget"]
    assert budget["pilot"] == 15 * 108 and budget["evaluation"] == 8 * 144


def test_stage_3b_files_and_frozen_parameters_are_unchanged(script):
    b3 = json.loads((ROOT / "docs/results/r2_phase3_stage3b/selected_stop_config.json").read_text(encoding="utf-8"))
    assert b3["methods"]["e3_ppo_risk_cost"]["threshold"] == script.load_config()["protocol"]["stop_rate_per_s"] == 0.10
    recorded = json.loads((ROOT / "docs/results/r2_phase3_stage3b/provenance.json").read_text(encoding="utf-8"))
    text = json.dumps(recorded)
    for name in ("integration/adaptive_stop.py", "policy/stop_rules.py", "configs/r2_phase3_stage3b_r3_risk_model.json"):
        assert script.text_sha(ROOT / name) in text, name


def test_spearman_and_matrix_validation(script):
    assert script.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert script.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    matrix = {"pairs": {"FRONT>TOP": {"mean_s": 1.7}, "TOP>BACK": {"mean_s": 2.5}, "FRONT>CLOSER": {"mean_s": 0.7}}}
    moves = [("FRONT", "TOP", 1.72), ("TOP", "BACK", 2.54), ("FRONT", "CLOSER", 0.71), ("FRONT", "LEFT", 4.0)]
    episodes = [{"steps": [{"move": {"source": a, "target": b, "success": True, "planned_duration_s": t}} for a, b, t in moves] + [{"move": None}]}]
    result = script.matrix_validation(matrix, episodes)
    assert result["moves"] == 3 and result["spearman"] == pytest.approx(1.0) and result["mean_abs_error_s"] == pytest.approx((0.02 + 0.04 + 0.01) / 3)


# --------------------------------------------------------------------------- conditional Robot-Cost PPO reward

def tiny_bank():
    from types import SimpleNamespace

    probabilities = np.zeros((1, 6, 6), dtype=np.float32)
    probabilities[:, :, :2] = (0.5, 0.5)
    probabilities[0, 3:5, :2] = (1.0, 0.0)
    embeddings = np.zeros((1, 6, 512), dtype=np.float32)
    group = dict(group_id="g0", instance_id="mug_instance", class_index=0, class_name="mug", split="train", condition="iid_normal",
                 start_index=3, seed=20261007, images=[f"{v}.png" for v in VIEW_IDS], source_root="fixture")
    positions = np.array([[(0, 0, 0), (3, 4, 0), (6, 8, 0), (0, 0, 10), (0, -10, 0), (1, 0, 0)]], np.float32)
    return SimpleNamespace(groups=[group], probabilities=probabilities, embeddings=embeddings, positions=positions, radii=np.array([10], np.float32))


def test_robot_cost_reward_replaces_only_the_movement_term():
    from policy.offline import ShiftProtocol
    from simulation.offline_ppo_environment import PPOEpisode

    trainer = load_script("r2_phase3_stage3c_train_ppo")
    bank, protocol = tiny_bank(), ShiftProtocol(0.65, max_views=4, min_views=2)
    matrix = np.arange(36, dtype=float).reshape(6, 6) / 10 + 0.5
    np.fill_diagonal(matrix, 0.0)
    beta, weight = 0.0109, 0.02
    original, robot = PPOEpisode(bank, 0, protocol, weight), trainer.robot_cost_episode(matrix, beta)(bank, 0, protocol, weight)
    original.reset()
    robot.reset()
    source = 0
    for action in (Action.LEFT, Action.TOP):
        target = VIEW_IDS.index(action.value)
        euclid = original._episode.action_cost(action, normalized=True)
        _, r_original, done_a, info_a = original.step(action)
        _, r_robot, done_b, info_b = robot.step(action)
        assert done_a == done_b and r_robot == pytest.approx(r_original + weight * euclid - beta * matrix[source, target])
        assert info_b["reward"] == pytest.approx(r_robot)
        source = target
    # Termination and the recognition reward are the parent's: same record, +1 for the correct class.
    assert done_a and info_a["record"]["termination_reason"] == info_b["record"]["termination_reason"] == "confidence_threshold"
    assert info_a["record"]["prediction"] == info_b["record"]["prediction"] == 0
    assert r_robot == pytest.approx(1.0 - beta * matrix[VIEW_IDS.index("LEFT"), VIEW_IDS.index("TOP")])


def test_beta_calibration_and_matrix_loading():
    trainer = load_script("r2_phase3_stage3c_train_ppo")
    pairs = {f"{a}>{b}": {"mean_s": 2.0} for a in VIEW_IDS for b in VIEW_IDS if a != b}
    matrix = trainer.matrix_from_manifest({"cost_matrix": {"pairs": pairs}})
    assert matrix.shape == (6, 6) and (np.diag(matrix) == 0).all() and matrix.sum() == pytest.approx(60.0)
    calibration = trainer.calibrate_beta(tiny_bank(), matrix, 0.02)
    # Average directed move: same penalty under both terms.
    assert calibration["beta_robot_per_s"] * calibration["mean_matrix_seconds"] == pytest.approx(0.02 * calibration["mean_normalized_euclidean"])
    del pairs["FRONT>LEFT"]
    with pytest.raises(SystemExit):
        trainer.matrix_from_manifest({"cost_matrix": {"pairs": pairs}})
    record = {"trace": [{"view_id": "FRONT"}, {"view_id": "TOP"}, {"view_id": "BACK"}]}
    assert trainer.robot_seconds(record, matrix) == pytest.approx(4.0)
