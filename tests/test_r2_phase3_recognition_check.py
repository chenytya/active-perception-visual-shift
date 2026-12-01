"""CPU tests for the R2 Phase 3 recognition check: sample selection, matching, paired statistics, verification.

No model is loaded and no image of the real runs is read; inputs are small synthetic folders.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
VIEWS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("r2_phase3_recognition_check", ROOT / "scripts" / "r2_phase3_recognition_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pair(root, env, instance, class_name, infeasible=(), yaw=0.0):
    from PIL import Image

    folder = root / env / instance
    captures, views = [], {}
    for view in VIEWS:
        views[view] = {"feasible": view not in infeasible, "failure_type": "collision_failure" if view in infeasible else ""}
        if view in infeasible:
            continue
        image = np.full((8, 8, 3), 10 + VIEWS.index(view), dtype=np.uint8)
        (folder / "six_views").mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / "six_views" / f"{view.lower()}.png")
        captures.append({"view_id": view, "context": "view_verification", "image": f"six_views/{view.lower()}.png",
                         "image_mean_rgb": image.reshape(-1, 3).mean(axis=0).tolist(), "camera_position_error_m": 1e-4,
                         "camera_orientation_error_deg": 0.01})
        # A second image of the same view, taken after an executed transition: must never be used.
        captures.append({"view_id": view, "context": "after FRONT->" + view, "image": f"transitions/x_to_{view.lower()}/image.png",
                         "image_mean_rgb": [0, 0, 0], "camera_position_error_m": 1e-4, "camera_orientation_error_deg": 0.01})
    (folder / "pair_summary.json").write_text(json.dumps({
        "env_id": env, "instance_id": instance, "class_name": class_name, "provenance_fingerprint": "f" * 64,
        "object": {"yaw_deg": yaw}, "views": views, "captures": captures}), encoding="utf-8")


def _prediction(env, instance, class_name, view, p):
    p = np.asarray(p, dtype=float)
    truth = CLASSES.index(class_name)
    return {"env_id": env, "instance_id": instance, "class_name": class_name, "true_class": class_name, "view_id": view,
            "predicted_class": CLASSES[int(p.argmax())], "correct": bool(int(p.argmax()) == truth), "p_true": float(p[truth]),
            "entropy_nats": float(-np.sum(p * np.log(np.clip(p, 1e-12, 1)))), "probabilities": p.tolist(), "image": f"{env}/{instance}/{view}.png"}


def test_only_view_verification_images_are_collected_and_unmatched_views_are_reported(script, tmp_path) -> None:
    for env in script.ENVIRONMENTS:
        _pair(tmp_path, env, "obj_a", "mug")
        _pair(tmp_path, env, "obj_b", "bowl", infeasible=("CLOSER",) if env == "T2" else ())
    _pair(tmp_path, "T1_A", "obj_a", "mug")           # an environment that is not part of the comparison
    samples, exclusions = script.collect_samples(tmp_path)
    assert len(samples) == 35 and {s["env_id"] for s in samples} == set(script.ENVIRONMENTS)
    assert all(s["image"].split("/")[2] == "six_views" for s in samples)
    assert exclusions == [{"env_id": "T2", "instance_id": "obj_b", "class_name": "bowl", "view_id": "CLOSER", "yaw_deg": 0.0,
                           "reason": "view not reachable in this environment", "failure_type": "collision_failure"}]
    matched, dropped = script.match_samples(samples, exclusions)
    assert len(matched) == 33 and len(dropped) == 1
    assert dropped[0]["instance_id"] == "obj_b" and dropped[0]["view_id"] == "CLOSER" and dropped[0]["missing_in"] == ["T2"]
    assert dropped[0]["images_not_used"] == 2 and "not reachable" in dropped[0]["reason"]
    keys = {e: {(s["instance_id"], s["view_id"]) for s in matched if s["env_id"] == e} for e in script.ENVIRONMENTS}
    assert keys["T0"] == keys["T1_B"] == keys["T2"] and ("obj_b", "CLOSER") not in keys["T0"]


def test_collection_checks_checksums_and_refuses_another_yaw(script, tmp_path) -> None:
    _pair(tmp_path, "T0", "obj_a", "mug")
    summary = tmp_path / "T0" / "obj_a" / "pair_summary.json"
    good, _ = script.collect_samples(tmp_path, environments=("T0",), published_checksums={"T0/obj_a/pair_summary.json": script.sha256(summary)})
    assert all(s["pair_summary_checksum_ok"] is True for s in good)
    bad, _ = script.collect_samples(tmp_path, environments=("T0",), published_checksums={"T0/obj_a/pair_summary.json": "0" * 64})
    assert all(s["pair_summary_checksum_ok"] is False for s in bad)
    unknown, _ = script.collect_samples(tmp_path, environments=("T0",))
    assert all(s["pair_summary_checksum_ok"] is None for s in unknown)
    _pair(tmp_path, "T0", "obj_c", "can", yaw=30.0)
    with pytest.raises(ValueError, match="yaw"):
        script.collect_samples(tmp_path, environments=("T0",))


def test_paired_statistics_on_known_values(script) -> None:
    a = [_prediction("T0", "o1", "mug", "FRONT", [0.6, 0.4, 0, 0, 0, 0]), _prediction("T0", "o1", "mug", "LEFT", [0.3, 0.7, 0, 0, 0, 0]),
         _prediction("T0", "o2", "bowl", "FRONT", [0.1, 0, 0, 0.9, 0, 0]), _prediction("T0", "o2", "bowl", "LEFT", [0.5, 0, 0, 0.5, 0, 0])]
    b = [_prediction("T2", "o1", "mug", "FRONT", [0.8, 0.2, 0, 0, 0, 0]), _prediction("T2", "o1", "mug", "LEFT", [0.6, 0.4, 0, 0, 0, 0]),
         _prediction("T2", "o2", "bowl", "FRONT", [0.6, 0, 0, 0.4, 0, 0]), _prediction("T2", "o2", "bowl", "LEFT", [0.5, 0, 0, 0.5, 0, 0])]
    s = script.paired_statistics(a, b)
    assert s["n"] == 4 and s["correct_reference"] == 2 and s["correct"] == 2 and s["accuracy_difference"] == 0.0
    assert s["correct_to_incorrect"] == 1 and s["incorrect_to_correct"] == 1 and s["correct_in_both"] == 1 and s["incorrect_in_both"] == 1
    assert s["prediction_disagreements"] == 2 and s["prediction_disagreement_rate"] == 0.5
    assert s["mean_total_variation"] == pytest.approx((0.2 + 0.3 + 0.5 + 0.0) / 4)
    assert s["mean_abs_probability_change"] == pytest.approx(2 * (0.2 + 0.3 + 0.5) / (4 * 6))
    assert s["p_true_difference"] == pytest.approx((0.2 + 0.3 - 0.5 + 0.0) / 4)
    assert s["entropy_difference_nats"] == pytest.approx(np.mean([y["entropy_nats"] - x["entropy_nats"] for x, y in zip(a, b)]))
    identical = script.paired_statistics(a, a)
    assert identical["prediction_disagreements"] == 0 and identical["mean_total_variation"] == 0.0 and identical["entropy_difference_nats"] == 0.0
    with pytest.raises(ValueError, match="not matched"):
        script.paired_statistics(a, b[::-1])
    assert script.paired_statistics([], []) == {"n": 0}


def _dataset(script, shift):
    rng = np.random.default_rng(1)
    rows = []
    for k, class_name in enumerate(CLASSES):
        for view in VIEWS:
            base = rng.dirichlet(np.ones(6))
            for env in script.ENVIRONMENTS:
                p = base.copy()
                if env != "T0":
                    p[k] += shift * (1 if env == "T1_B" else 2)
                    p /= p.sum()
                rows.append(_prediction(env, f"obj_{class_name}", class_name, view, p))
    return rows


def test_analysis_is_matched_per_environment_and_split_by_class_view_and_object(script) -> None:
    rows = _dataset(script, 0.2)
    analysis = script.analyze(rows[::-1])                       # input order must not matter
    assert analysis["matched_keys"] == 36 and analysis["images"] == 108 and set(analysis["comparisons"]) == {"T1_B", "T2"}
    for env in ("T1_B", "T2"):
        c = analysis["comparisons"][env]
        assert c["overall"]["n"] == 36 and c["overall"]["p_true_difference"] > 0
        assert sum(s["n"] for s in c["by_class"].values()) == sum(s["n"] for s in c["by_view"].values()) == 36
        assert len(c["by_object"]) == 6 and all(s["n"] == 6 for s in c["by_object"].values())
        assert len(c["changed_predictions"]) == c["overall"]["prediction_disagreements"]
        low, high = c["bootstrap"]["p_true_difference"]
        assert low <= c["overall"]["p_true_difference"] <= high and "over 6 objects" in c["bootstrap"]["method"]
    assert analysis["comparisons"]["T2"]["overall"]["p_true_difference"] > analysis["comparisons"]["T1_B"]["overall"]["p_true_difference"]
    assert analysis["per_environment"]["T0"]["n"] == 36
    unchanged = script.analyze(_dataset(script, 0.0))
    assert unchanged["comparisons"]["T2"]["overall"]["prediction_disagreements"] == 0
    assert unchanged["comparisons"]["T2"]["bootstrap"]["entropy_difference_nats"] == pytest.approx([0.0, 0.0], abs=1e-12)


def test_verify_recomputes_the_reported_numbers_and_detects_edits(script, tmp_path) -> None:
    rows = _dataset(script, 0.2)
    for row in rows:
        row.update(yaw_deg=0.0, image_sha256="0" * 64, **{f"p_{c}": v for c, v in zip(CLASSES, row["probabilities"])})
    script.write_json(tmp_path / "predictions.json", rows)
    script.write_csv(tmp_path / "predictions.csv", rows, script.PREDICTION_COLUMNS)
    script.write_json(tmp_path / "analysis.json", script.analyze(rows))
    args = SimpleNamespace(results=tmp_path, stage1=tmp_path / "no_raw_images_here")
    assert script.verify(args) == 0
    assert json.loads((tmp_path / "verification.json").read_text(encoding="utf-8"))["statistics_recomputed_match"] is True
    analysis = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    analysis["comparisons"]["T2"]["overall"]["accuracy"] += 0.01          # an edited summary number
    script.write_json(tmp_path / "analysis.json", analysis)
    assert script.verify(args) == 1
    script.write_json(tmp_path / "analysis.json", script.analyze(rows))
    rows[0]["predicted_class"] = "laptop" if rows[0]["predicted_class"] != "laptop" else "mug"   # an edited prediction
    script.write_json(tmp_path / "predictions.json", rows)
    assert script.verify(args) == 1
    assert any("inconsistent" in p for p in json.loads((tmp_path / "verification.json").read_text(encoding="utf-8"))["problems"])


def test_script_uses_the_frozen_recognizer_and_never_touches_other_results(script) -> None:
    source = (ROOT / "scripts" / "r2_phase3_recognition_check.py").read_text(encoding="utf-8")
    assert script.ENVIRONMENTS == ("T0", "T1_B", "T2") and script.REFERENCE == "T0"
    assert "ResNet18Recognizer(checkpoint, device=\"cpu\", calibration_path=calibration)" in source
    assert "selection_frozen.json" in source and "SimulationApp" not in source and "final_test" not in source.replace("final_test_accessed", "")
    assert script.DEFAULT_OUTPUT.name == "r2_phase3_recognition_check" and script.DEFAULT_PUBLISH.name == "r2_phase3_recognition_check"
    for forbidden in ("train(", "optimizer", ".backward("):
        assert forbidden not in source
