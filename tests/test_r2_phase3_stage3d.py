"""Stage 3D: matrix-based reranking, the final-test gate and the frozen protocol (CPU only)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from integration.adaptive_stop import AdaptiveStopWorker, StopConfig, feasibility_mask
from integration.cost_aware_selection import MOVES, CostAwareWorker, SelectionConfig, rerank
from integration.matrix_reranking import FinalConfig, FinalWorker, current_view_id, load_cost_matrix, matrix_costs
from policy.actions import ACTIONS, Action
from policy.offline import FixedSequencePolicy
from policy.stop_rules import RiskModel
from simulation.camera_views import VIEW_IDS, CameraViewPlanner
from vision.inference import RecognitionOutput

ROOT = Path(__file__).resolve().parents[1]
MATRIX_FILE = ROOT / "docs/results/r2_phase3_stage3c/cost_matrix_training_objects.csv"
STAGE3C_COMMIT = "e73789a"
UNSURE = [0.4, 0.3, 0.1, 0.1, 0.05, 0.05]
SURE = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
PPO = [1.0, 2.0, 3.0, 4.0, 3.5, -np.inf]       # prefers BACK, then CLOSER, then TOP


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return load_script("r2_phase3_stage3d_final_evaluation")


@pytest.fixture(scope="module")
def matrix():
    return load_cost_matrix(MATRIX_FILE)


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


def make_worker(rows, matrix, prefs=PPO):
    return FinalWorker(Recognizer(rows), {"ppo_bc_nostop": LogitPolicy(prefs)}, risk_model(), matrix)


def planned(source: str, target: str, matrix: dict, offset: float = 0.25) -> float:
    """A stand-in for the planner: deliberately not the matrix value."""
    return matrix[(source, target)] + offset


def drive(worker, config, matrix, feasible=VIEW_IDS):
    """The stage-3C driver loop without a robot. Returns the logged steps and the views planned at each decision."""
    worker.configure(config)
    planner = CameraViewPlanner()
    planner.reset()
    steps, plans = [], []
    while True:
        view = planner.current_view_id
        protocol_legal = [bool(v) for v in planner.legal_action_mask]
        legal = feasibility_mask(protocol_legal, feasible).tolist()
        result = worker.observe(None, current_view=list(planner.current_view), history_mask=list(planner.history_mask),
                                legal_action_mask=legal, protocol_legal_action_mask=protocol_legal)
        if result["needs_candidate_costs"]:
            plans.append(list(result["candidates"]))
            result = worker.resolve_costs({v: planned(view, v, matrix) for v in result["candidates"]})
        elif result["needs_planned_time"]:
            plans.append([result["proposed_move"]])
            result = worker.resolve(planned(view, result["proposed_move"], matrix))
        else:
            plans.append([])
        steps.append({**result, "view_id": view})
        if result["termination_reason"]:
            return steps, plans
        assert result["action"] in feasible
        planner.step(Action(result["action"]))


def write_matrix(path: Path, rows: list[tuple]) -> Path:
    path.write_text("source,target,training_objects_mean_planned_s\n" + "".join(f"{a},{b},{v}\n" for a, b, v in rows), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- the matrix table

def test_matrix_is_the_recorded_stage_3c_table_in_seconds_with_all_directed_pairs(script, matrix):
    cfg = script.load_config()
    assert script.text_sha(MATRIX_FILE) == cfg["reranking"]["matrix"]["sha256"] and cfg["reranking"]["matrix"]["unit"] == "seconds"
    assert script.cost_matrix(cfg) == matrix
    assert set(matrix) == {(a, b) for a in VIEW_IDS for b in VIEW_IDS if a != b} and len(matrix) == 30
    assert all(0.5 < v < 6.0 for v in matrix.values())                        # planned seconds of this arm, not steps or milliseconds
    assert matrix[("CLOSER", "LEFT")] == pytest.approx(4.60207) and matrix[("LEFT", "CLOSER")] == pytest.approx(4.08206)   # directed
    assert matrix[("FRONT", "CLOSER")] == min(matrix[("FRONT", v)] for v in VIEW_IDS if v != "FRONT")
    # The same numbers as the frozen stage-3C manifest (the table the reward of Robot-Cost PPO used).
    frozen = json.loads((ROOT / "docs/results/r2_phase3_stage3c/experiment_manifest.json").read_text(encoding="utf-8"))["cost_matrix"]["pairs"]
    assert all(matrix[tuple(k.split(">"))] == pytest.approx(v["mean_s"], abs=5e-6) for k, v in frozen.items()) and len(frozen) == 30


def test_matrix_lookup_follows_the_shared_action_order_and_the_mask(matrix):
    assert current_view_id([0, 0, 0, 1, 0, 0]) == "TOP" == VIEW_IDS[3]
    for bad in ([0] * 6, [1, 1, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0], [1, 0, 0]):
        with pytest.raises(ValueError):
            current_view_id(bad)
    legal = [a.value not in ("LEFT", "TOP") for a in MOVES]
    costs = matrix_costs(matrix, "FRONT", legal)
    assert list(costs) == [a.value for a in MOVES if a.value not in ("LEFT", "TOP")]      # candidate order, masked views absent
    assert costs == {v: matrix[("FRONT", v)] for v in costs}
    assert matrix_costs(matrix, "LEFT", [True] * 5)["CLOSER"] == matrix[("LEFT", "CLOSER")] != matrix[("CLOSER", "LEFT")]


def test_invalid_matrix_entries_are_refused_and_a_missing_one_has_no_estimate(tmp_path):
    full = [(a, b, 2.0) for a in VIEW_IDS for b in VIEW_IDS if a != b]
    assert len(load_cost_matrix(write_matrix(tmp_path / "ok.csv", full))) == 30
    for name, rows in {"nan": [*full[:-1], (*full[-1][:2], "nan")], "negative": [*full[:-1], (*full[-1][:2], -1.0)],
                       "zero": [*full[:-1], (*full[-1][:2], 0.0)], "milliseconds": [*full[:-1], (*full[-1][:2], 2300.0)],
                       "text": [*full[:-1], (*full[-1][:2], "fast")], "self": [*full, ("TOP", "TOP", 1.0)],
                       "unknown": [*full, ("FRONT", "SIDE", 1.0)], "duplicate": [*full, full[0]]}.items():
        with pytest.raises(ValueError):
            load_cost_matrix(write_matrix(tmp_path / f"{name}.csv", rows))
    partial = write_matrix(tmp_path / "partial.csv", full[:-1])
    with pytest.raises(ValueError):
        load_cost_matrix(partial)                                             # the final protocol requires a complete table
    loose = load_cost_matrix(partial, require_complete=False)
    assert full[-1][:2] not in loose and len(loose) == 29
    with pytest.raises(ValueError):
        load_cost_matrix(write_matrix(tmp_path / "column.csv", full), column="seconds")


# --------------------------------------------------------------------------- reranking with the matrix

def test_score_is_logit_minus_weight_times_matrix_seconds(matrix):
    legal = [True] * 5
    costs = matrix_costs(matrix, "FRONT", legal)
    choice = rerank(PPO, legal, costs, 1.0)
    assert choice["scores"] == pytest.approx([PPO[i] - 1.0 * matrix[("FRONT", a.value)] for i, a in enumerate(MOVES)])
    # FRONT: BACK 4 - 2.36 = 1.64, CLOSER 3.5 - 0.73 = 2.77 -> the near view replaces the frozen choice.
    assert choice["original_move"] == Action.BACK and choice["move"] == Action.CLOSER
    assert rerank(PPO, legal, costs, 0.0)["move"] == Action.BACK              # zero weight: the frozen selector


def test_config_validation_and_the_frozen_stop_parameters():
    matrix_config = FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix")
    assert matrix_config.uses_matrix and matrix_config.selection_config() == SelectionConfig("ppo_bc_nostop")
    stop = matrix_config.stop_config()
    assert (stop.external_rule, stop.threshold, stop.min_views, stop.max_views) == ("risk_cost", 0.10, 2, 4)
    entropy = FinalConfig("ppo_bc_nostop", stop_rule="entropy").stop_config()
    assert entropy == StopConfig(mover="ppo_bc_nostop")                       # the stage-3B default: entropy <= 0.70 from the second view
    assert FinalConfig("ppo_bc_nostop", move_weight=1.0).selection_config().move_weight == 1.0
    assert FinalConfig.from_dict({**matrix_config.to_dict(), "extra": 1}) == matrix_config
    for bad in (dict(selector="ppo_bc_nostop", rank_cost="matrix"),                         # a matrix needs a positive weight
                dict(selector="fixed_sequence", move_weight=1.0, rank_cost="matrix"),       # nothing to rerank
                dict(selector="ppo_bc_nostop", move_weight=1.0, stop_rule="entropy"),
                dict(selector="ppo_bc_nostop", rank_cost="table"), dict(selector="ppo_bc_nostop", stop_rule="risk_only"),
                dict(selector="bc_move_only", stop_rule="entropy"), dict(selector="ppo_bc_nostop", move_weight=-1.0)):
        with pytest.raises(ValueError):
            FinalConfig(**bad)


def test_matrix_episode_ranks_with_the_table_and_stops_with_the_planned_time(matrix):
    steps, plans = drive(make_worker([UNSURE] * 4, matrix), FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix"), matrix)
    first = steps[0]
    assert first["rank_cost"] == "matrix" and first["rank_costs"] == matrix_costs(matrix, "FRONT", [True] * 5)
    assert first["original_move"] == "BACK" and first["action"] == first["proposed_move"] == "CLOSER" and first["action_changed"]
    assert first["candidate_costs"] is None and not first["cost_fallback"]
    assert plans[0] == [] and first["planned_time_s"] is None                 # one view: STOP not eligible, nothing is planned before the move
    for step, plan in zip(steps[1:], plans[1:]):
        if step["num_views"] == 4:
            assert step["termination_reason"] == "budget_exhausted" and plan == []
            continue
        assert plan == [step["proposed_move"]]                                # only the selected view is planned
        assert step["planned_time_s"] == pytest.approx(planned(step["view_id"], step["proposed_move"], matrix))
        assert step["planned_time_s"] != step["rank_costs"][step["proposed_move"]]          # STOP sees the plan, not the table
        assert step["external_stop"] == bool(step["risk"] <= 0.10 * step["planned_time_s"])
        assert step["original_stop"] is None and step["stop_changed"] is None               # the frozen view was not planned
        assert set(step["rank_costs"]) == {a.value for i, a in enumerate(MOVES) if step["legal_action_mask"][i]}
    assert len({s["view_id"] for s in steps}) == len(steps)                   # no view twice


def test_matrix_and_online_ranking_agree_when_the_planned_seconds_are_the_table(matrix):
    rows = [UNSURE, UNSURE, [0.5, 0.3, 0.1, 0.05, 0.03, 0.02], SURE]
    feasible = [v for v in VIEW_IDS if v != "TOP"]
    worker = make_worker(rows, matrix)
    a, plans_a = drive(worker, FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix"), matrix, feasible)
    b, plans_b = drive(make_worker(rows, matrix), FinalConfig("ppo_bc_nostop", move_weight=1.0), matrix, feasible)
    assert [s["view_id"] for s in a] == [s["view_id"] for s in b] and "TOP" not in [s["view_id"] for s in a]
    assert [s["termination_reason"] for s in a] == [s["termination_reason"] for s in b]
    assert sum(len(p) for p in plans_a) < sum(len(p) for p in plans_b)        # the point of the table: fewer plans
    assert all(s["rank_cost"] == "online_plan" and s["rank_costs"] is None for s in b)


def test_missing_matrix_entry_falls_back_to_the_frozen_view_and_is_counted(matrix):
    holed = {k: v for k, v in matrix.items() if k != ("FRONT", "TOP")}
    steps, plans = drive(make_worker([UNSURE] * 4, holed), FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix"), matrix)
    first = steps[0]
    assert first["cost_fallback"] and first["action"] == first["original_move"] == "BACK" and not first["action_changed"]
    assert first["rank_costs"]["TOP"] is None and first["rerank_scores"] is None and plans[0] == []
    assert not steps[1]["cost_fallback"]                                      # the next decision has all its entries again
    with pytest.raises(ValueError):
        FinalWorker(Recognizer([UNSURE]), {"ppo_bc_nostop": LogitPolicy(PPO)}, risk_model(), None).configure(
            FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix"))


def test_infeasible_views_stay_masked_however_cheap_the_table_says_they_are(matrix):
    cheap = {**matrix, ("FRONT", "CLOSER"): 0.01}
    steps, _ = drive(make_worker([UNSURE] * 4, cheap), FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix"), matrix,
                     feasible=[v for v in VIEW_IDS if v != "CLOSER"])
    assert "CLOSER" not in [s["view_id"] for s in steps] and all("CLOSER" not in (s["rank_costs"] or {}) for s in steps)
    assert steps[0]["masked_infeasible_views"] == ["CLOSER"]


@pytest.mark.parametrize("config", [FinalConfig("ppo_bc_nostop"), FinalConfig("fixed_sequence"), FinalConfig("ppo_bc_nostop", move_weight=1.0)])
def test_risk_cost_methods_without_the_matrix_are_the_stage_3c_methods(config, matrix):
    rows = [UNSURE, UNSURE, [0.5, 0.3, 0.1, 0.05, 0.03, 0.02], SURE]
    steps, plans = drive(make_worker(rows, matrix), config, matrix)

    class Reference(CostAwareWorker):
        final = config

        def configure(self, c):
            super().configure(c.selection_config())

    expected, expected_plans = drive(Reference(Recognizer(rows), {"ppo_bc_nostop": LogitPolicy(PPO)}, risk_model()), config, matrix)
    assert plans == expected_plans
    for step, reference in zip(steps, expected, strict=True):
        for key in reference:
            assert step[key] == reference[key], key


def test_entropy_control_is_the_stage_3b_entropy_method(matrix):
    rows = [[0.7, 0.1, 0.05, 0.05, 0.05, 0.05], [0.99, 0.002, 0.002, 0.002, 0.002, 0.002]]     # fused entropy 0.67 after two views
    config = FinalConfig("ppo_bc_nostop", stop_rule="entropy")
    steps, plans = drive(make_worker(rows, matrix), config, matrix)
    reference = AdaptiveStopWorker(Recognizer(rows), {"ppo_bc_nostop": LogitPolicy(PPO)}, risk_model())
    reference.configure(StopConfig(mover="ppo_bc_nostop", external_rule="entropy", threshold=0.7000000000000001, min_views=2))
    planner = CameraViewPlanner()
    planner.reset()
    for step in steps:
        legal = [bool(v) for v in planner.legal_action_mask]
        expected = reference.observe(None, current_view=list(planner.current_view), history_mask=list(planner.history_mask),
                                     legal_action_mask=legal, protocol_legal_action_mask=legal)
        for key in ("action", "termination_reason", "proposed_move", "entropy", "probabilities", "external_stop", "planned_time_s"):
            assert step[key] == expected[key], key
        if expected["action"]:
            planner.step(Action(expected["action"]))
    assert steps[-1]["termination_reason"] == "confidence_threshold" and steps[-1]["num_views"] == 2
    assert steps[0]["action"] is not None                                     # never stops on FRONT alone
    assert all(p == [] for p in plans) and all(s["stop_rule"] == "entropy" for s in steps)   # no move is priced by this rule


def test_stop_needs_two_views_whatever_the_belief(matrix):
    for config in (FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix"), FinalConfig("ppo_bc_nostop", stop_rule="entropy"),
                   FinalConfig("fixed_sequence")):
        steps, _ = drive(make_worker([SURE] * 4, matrix), config, matrix)
        assert [s["num_views"] for s in steps] == [1, 2] and steps[0]["termination_reason"] is None
        assert steps[1]["termination_reason"] in ("risk_cost_stop", "confidence_threshold")
    assert isinstance(FixedSequencePolicy.DEFAULT_ORDER[0], Action)


# --------------------------------------------------------------------------- protocol, gate, earlier results

def test_methods_and_caps_of_the_configuration(script):
    cfg = script.load_config()
    methods = {n: script.method_config(cfg, n) for n in cfg["methods"]}
    assert all((m.stop_rate, m.entropy_threshold, m.min_views, m.max_views) == (0.10, 0.7000000000000001, 2, 4) for m in methods.values())
    assert methods["ppo_matrix_rerank"] == FinalConfig("ppo_bc_nostop", move_weight=1.0, rank_cost="matrix")
    assert methods["ppo_online_rerank"].selection_config() == SelectionConfig("ppo_bc_nostop", 1.0)       # stage 3C's c5_ppo_w1.00
    frozen = json.loads((ROOT / "docs/results/r2_phase3_stage3c/experiment_manifest.json").read_text(encoding="utf-8"))
    assert frozen["methods"]["c5_ppo_w1.00"] == methods["ppo_online_rerank"].selection_config().to_dict()
    assert frozen["selected_weights"]["ppo_bc_nostop"]["move_weight"] == cfg["reranking"]["move_weight"] == 1.0
    assert methods["ppo_risk_cost"].selection_config().to_dict() == frozen["methods"]["c4_ppo"]
    assert methods["fixed_risk_cost"].selection_config().to_dict() == frozen["methods"]["c0_fixed"]
    dev, final = cfg["development"], cfg["final"]
    assert dev["split"] == "policy_val" and 6 * len(dev["starts"]) * 3 * len(dev["methods"]) == dev["max_episodes"] == 54
    assert final["split"] == "final_test" and final["starts"] == [0] and final["max_episodes"] == 360 and final["repeats"] == "none"
    cfg["methods"]["ppo_online_rerank"]["move_weight"] = 2.0
    with pytest.raises(SystemExit):
        script.method_config(cfg, "ppo_online_rerank")                        # no other weight can be run


def test_development_and_smoke_scenes_are_policy_val_and_do_not_overlap(script):
    cfg, base = script.load_config(), load_script("r2_robot_baselines")
    C = load_script("r2_phase3_stage3c_cost_aware_selection")
    dev, smoke = script.stage_plan(cfg, "dev", base, C), script.stage_plan(cfg, "smoke", base, C)
    assert [o["class_name"] for o in dev["objects"]] == list(base.CLASS_NAMES) and {o["split"] for o in dev["objects"]} == {"policy_val"}
    assert {o["split"] for o in smoke["objects"]} == {"policy_val"}
    assert not {o["instance_id"] for o in dev["objects"]} & {o["instance_id"] for o in smoke["objects"]}
    assert list(dev["methods"]) == ["ppo_risk_cost", "ppo_online_rerank", "ppo_matrix_rerank"] and dev["starts"] == [0]
    cfg["development"]["split"] = "dev_test"
    with pytest.raises(SystemExit):
        script.stage_plan(cfg, "dev", base, C)


def test_final_test_is_reached_only_through_a_frozen_committed_manifest(script, tmp_path, monkeypatch):
    cfg, base = script.load_config(), load_script("r2_robot_baselines")
    C = load_script("r2_phase3_stage3c_cost_aware_selection")
    with pytest.raises(SystemExit):
        C.split_objects(base, "final_test")                                   # the stage-3C reader still refuses it
    monkeypatch.setattr(script, "MANIFEST_FILE", tmp_path / "final_manifest.json")
    with pytest.raises(SystemExit, match="missing"):
        script.stage_plan(cfg, "eval", base, C)
    ids = [i["instance_id"] for i in script.ordered(base, [i for i in script.read_manifest(base)["instances"] if i["split"] == "final_test"])]
    record = {"frozen": False, "config_sha256": script.text_sha(script.CONFIG), "run_methods": ["ppo_risk_cost"],
              "methods": {"ppo_risk_cost": FinalConfig("ppo_bc_nostop").to_dict()},
              "scenes": {"objects": ids, "starts": [0], "conditions": cfg["conditions"], "scheduled_episodes": 90, "max_episodes": 360}}
    script.MANIFEST_FILE.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="not frozen"):
        script.stage_plan(cfg, "eval", base, C)
    script.MANIFEST_FILE.write_text(json.dumps({**record, "frozen": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="Commit"):
        script.stage_plan(cfg, "eval", base, C)                               # frozen but not committed
    monkeypatch.setattr(script, "is_committed", lambda path: True)
    plan = script.stage_plan(cfg, "eval", base, C)
    assert len(plan["objects"]) == 30 and {o["split"] for o in plan["objects"]} == {"final_test"} and plan["starts"] == [0]
    script.MANIFEST_FILE.write_text(json.dumps({**record, "frozen": True, "scenes": {**record["scenes"], "objects": ids[:-1]}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="differ"):
        script.stage_plan(cfg, "eval", base, C)                               # no object can be dropped or swapped
    script.MANIFEST_FILE.write_text(json.dumps({**record, "frozen": True, "scenes": {**record["scenes"], "scheduled_episodes": 60}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="scheduled"):
        script.stage_plan(cfg, "eval", base, C)


def test_logged_decision_check_uses_the_state_as_logged(script, matrix, tmp_path):
    cfg = script.load_config()
    online = {v: matrix[("FRONT", v)] + (0.05 if v != "CLOSER" else 3.0) for v in ("LEFT", "RIGHT", "TOP", "BACK", "CLOSER")}
    steps = [{"view_id": "FRONT", "num_views": 1, "risk": 0.5, "policy_logits": [1.0, 2.0, 3.0, 4.0, 3.5, None],
              "legal_action_mask": [True] * 5 + [False], "candidate_costs": online, "cost_fallback": False},
             {"view_id": "FRONT", "num_views": 2, "risk": 0.2, "policy_logits": [1.0, 2.0, 3.0, 4.0, 3.5, None],
              "legal_action_mask": [True] * 5 + [False], "candidate_costs": {**online, "CLOSER": matrix[("FRONT", "CLOSER")]}, "cost_fallback": False},
             {"view_id": "FRONT", "num_views": 4, "risk": 0.2, "policy_logits": None, "legal_action_mask": [False] * 6, "candidate_costs": None}]
    folder = tmp_path / "pilot" / "normal" / "episodes" / "obj" / "start_00"
    for name in ("c5_ppo_w0.25", "c2_bc_w0.25"):
        (folder / name).mkdir(parents=True)
        (folder / name / "episode.json").write_text(json.dumps({"method": name, "split": "policy_val", "condition": "normal", "instance_id": "obj", "steps": steps}))
    rows = script.logged_decisions(cfg, matrix, tmp_path / "pilot", "c5_ppo_w")
    assert len(rows) == 2                                                    # the PPO episode only, the decisions with all candidate costs only
    assert rows[0]["online_choice"] == "BACK" and rows[0]["matrix_choice"] == "CLOSER" and not rows[0]["same_choice"]
    assert rows[1]["same_choice"] and rows[1]["online_choice"] == "CLOSER"
    assert rows[0]["stop_eligible"] is False and rows[0]["stop_online"] is None
    assert rows[1]["stop_online"] is rows[1]["stop_matrix"] is False          # 0.2 > 0.10 x 0.73 s
    summary = script.logcheck_summary(rows)
    assert summary["decisions"] == 2 and summary["choice_agreement"] == 0.5 and summary["stop_agreement"] == 1.0
    assert summary["candidate_max_abs_error_s"] == pytest.approx(3.0)


def test_published_stage_3b_and_3c_files_are_unchanged(script):
    C = load_script("r2_phase3_stage3c_cost_aware_selection")
    recorded = json.dumps(json.loads((ROOT / "docs/results/r2_phase3_stage3c/provenance.json").read_text(encoding="utf-8")))
    for name in C.STAGE3C_FILES:
        assert C.text_sha(ROOT / name) in recorded, name                      # the code that produced the stage-3C results
    try:
        subprocess.check_output(["git", "rev-parse", "--verify", f"{STAGE3C_COMMIT}^{{commit}}"], cwd=ROOT, stderr=subprocess.DEVNULL)
    except Exception:
        pytest.skip("the stage-3C commit is not available in this checkout")
    paths = ["docs/results/r2_phase3_stage3b", "docs/results/r2_phase3_stage3c", "docs/r2_phase3_stage3b_adaptive_stop.md",
             "docs/r2_phase3_stage3c_cost_aware_selection.md", "configs/r2_phase3_stage3b_adaptive_stop.yaml",
             "configs/r2_phase3_stage3c_cost_aware_selection.yaml", "integration", "policy", "tests/test_r2_phase3_stage3c.py"]
    changed = subprocess.check_output(["git", "diff", "--name-status", STAGE3C_COMMIT, "--", *paths], cwd=ROOT, text=True).split("\n")
    changed = [line for line in changed if line and not line.startswith("A\t")]
    assert changed == [], changed                                             # this stage only adds files
