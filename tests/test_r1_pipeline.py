"""R1 Steps 5-12 end to end on the synthetic formal run (scripts/run_r1.py, r1_quality_bank.py, report_r1.py)."""
import csv
import json

import numpy as np
import pytest
import yaml

from policy.feature_bank import FeatureBank, load_feature_bank
from tests.test_r1_sanity import make_formal_run
from vision.quality_features import QUALITY_FEATURES


def _fast(config, **edits):
    cfg = yaml.safe_load(config.read_text())
    cfg["edl"]["epochs"] = 3
    cfg["fusion_grids"]["evidential"]["anneal_epochs"] = [1, 2]
    cfg["fusion_grids"]["conf_lin"]["beta"] = [0, 2]
    cfg["fusion_grids"]["conf_log"]["beta"] = [0, 2]
    cfg["fusion_grids"]["quality"]["gamma"] = [0, 1]
    cfg["e4"]["thresholds"] = [0.5, 0.7]
    cfg["statistics"]["bootstrap_resamples"] = 200
    cfg.update(edits)
    config.write_text(yaml.safe_dump(cfg))


def _quality_bank(root, path):
    bank = load_feature_bank(root / "bank")
    rng = np.random.default_rng(0)
    np.savez_compressed(path, quality=rng.random((len(bank.groups), 6, len(QUALITY_FEATURES))),
                        group_ids=np.array([g["group_id"] for g in bank.groups]),
                        feature_names=np.array(QUALITY_FEATURES), bank_fingerprint=np.array(bank.fingerprint))


@pytest.fixture
def run(tmp_path):
    from scripts.r1_sanity import main as sanity

    root, config = make_formal_run(tmp_path)
    _fast(config)
    out = tmp_path / "out"
    assert sanity(["--config", str(config), "--output-dir", str(out)]) == 0
    return root, config, out


def _r1(config, out, stage, *extra):
    from scripts.run_r1 import main

    return main(["--config", str(config), "--output-dir", str(out), "--stage", stage, *extra])


def test_full_pipeline_with_quality_features(run, monkeypatch):
    root, config, out = run
    _quality_bank(root, out / "quality_bank.npz")
    requested = []
    original = FeatureBank.for_split
    monkeypatch.setattr(FeatureBank, "for_split", lambda self, split, **kw: requested.append(split) or original(self, split, **kw))
    assert _r1(config, out, "all") == 0
    assert "final_test" not in requested
    freeze = json.loads((out / "selection_frozen.json").read_text())
    assert freeze["test_evaluated"] is False and freeze["quality_available"] and freeze["evidential_available"]
    assert set(freeze["methods"]) >= {"mean", "geo", "conf_lin", "conf_log", "quality_prob", "quality_img", "quality_all",
                                     "evidential"}
    assert set(freeze["e4_thresholds"]) == set(freeze["methods"])
    e2 = json.loads((out / "e2_main.json").read_text())
    assert e2["main"]["C1"]["evaluable"] and set(e2["main"]["C1"]["conditions"]) == {"iid_normal", "low_light",
                                                                                     "partial_occlusion"}
    assert e2["code_matches_freeze"]
    triggers = json.loads((out / "e3_triggers.json").read_text())["triggers"]
    assert triggers["T1"]["evaluable"] and triggers["T2"]["evaluable"]
    with (out / "e2_fixed.csv").open() as stream:
        fixed = list(csv.DictReader(stream))
    mean_rows = [r for r in fixed if r["method"] == "mean"]
    assert len(mean_rows) == 3 * 4 and all(float(r["rescue_rate"]) == 0 for r in mean_rows)
    with (out / "e4_level2.csv").open() as stream:
        level2 = list(csv.DictReader(stream))
    assert {r["threshold_mode"] for r in level2} == {"frozen", "reselected"}
    assert {r["policy"] for r in level2} == {"fixed_sequence", "random"}
    summary = json.loads((out / "reliability_model.json").read_text())
    assert set(summary["models"]) == {"prob", "img", "all"} and set(summary["edl"]) == {"1", "2"}


def test_mean_fusion_in_e4_reproduces_the_recorded_fixed_sequence(run):
    root, config, out = run
    assert _r1(config, out, "all") == 0
    with (out / "e4_level2.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["fusion"] == "mean" and r["threshold_mode"] == "frozen"
                and r["policy"] == "fixed_sequence"]
    from evaluation.r1_sanity import read_episodes, summarize
    recorded = [r for r in read_episodes(root / "benchmark" / "episodes.jsonl")
                if r["method"] == "fixed_sequence" and r["split"] == "test"]
    expected = summarize(recorded, 0.02)
    for row in rows:
        assert float(row["accuracy"]) == pytest.approx(expected[row["condition"]]["accuracy"])
        assert float(row["utility"]) == pytest.approx(expected[row["condition"]]["utility"])


def test_stages_are_guarded(run, tmp_path):
    root, config, out = run
    with pytest.raises(SystemExit, match="reliability stage first"):
        _r1(config, out, "select")
    assert _r1(config, out, "reliability") == 0
    with pytest.raises(SystemExit, match="select stage"):
        _r1(config, out, "e1")
    assert _r1(config, out, "select") == 0
    assert _r1(config, out, "select") == 0                          # identical rerun is allowed
    freeze = json.loads((out / "selection_frozen.json").read_text())
    freeze["c3_score"] = "something_else"
    (out / "selection_frozen.json").write_text(json.dumps(freeze))
    with pytest.raises(SystemExit, match="never overwritten"):
        _r1(config, out, "select")
    empty = tmp_path / "no_sanity"
    with pytest.raises(SystemExit, match="r1_sanity"):
        _r1(config, empty, "reliability")
    report = json.loads((out / "sanity.json").read_text())
    report["passed"] = False
    report["checks"]["frozen_backbone"]["passed"] = False
    (out / "sanity.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="frozen_backbone"):
        _r1(config, out, "e1")


def test_quality_bank_script_reads_the_renders(tmp_path):
    import cv2
    from policy.shift_bank import save_feature_bank
    from scripts.r1_quality_bank import build_quality_bank, load_quality_bank, main
    from tests.test_r1_sanity import _group

    renders = tmp_path / "renders"
    groups = []
    for i in range(2):
        group = _group(i, "val")
        group["source_root"] = str(renders)
        for v, image in enumerate(group["images"]):
            path = renders / image
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.full((32, 32, 3), 40 * (v + 1), dtype=np.uint8))
        groups.append(group)
    arrays = dict(probabilities=np.full((2, 6, 6), 1 / 6, np.float32), embeddings=np.zeros((2, 6, 512), np.float32),
                  positions=np.zeros((2, 6, 3), np.float32), radii=np.ones(2, np.float32))
    bank = save_feature_bank(groups, arrays, dict(recipe=dict(kind="q"), source_paths={}), tmp_path / "formal" / "bank")
    quality = build_quality_bank(bank)
    assert quality.shape == (2, 6, len(QUALITY_FEATURES))
    assert quality[0, 0, 0] < quality[0, 5, 0]                       # brightness follows the render
    cfg = yaml.safe_load((__import__("pathlib").Path(__file__).resolve().parents[1] / "configs" / "r1_fusion.yaml").read_text())
    config = tmp_path / "r1.yaml"
    config.write_text(yaml.safe_dump(cfg))
    target = tmp_path / "quality_bank.npz"
    assert main(["--config", str(config), "--formal-run", str(tmp_path / "formal"), "--output", str(target)]) == 0
    loaded, names = load_quality_bank(target, bank)
    np.testing.assert_allclose(loaded, quality)
    assert tuple(names) == QUALITY_FEATURES


def test_model_paths_are_re_rooted_when_the_run_moved(tmp_path):
    from evaluation.r1_data import resolve_model_path

    run = tmp_path / "methodology_v3_formal_20261020"
    target = run / "bc" / "models" / "full" / "seed_11" / "best.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    recorded = "D:\\robot_rl\\outputs\\methodology_v3_formal_20261020\\bc\\models\\full\\seed_11\\best.pt"
    assert resolve_model_path(recorded, run) == target
    with pytest.raises(SystemExit):
        resolve_model_path("D:\\elsewhere\\best.pt", run)


def test_report_writes_readme_figures_and_evidence(run):
    from scripts.r1_headroom import main as headroom
    from scripts.report_r1 import main as report

    root, config, out = run
    assert _r1(config, out, "all") == 0
    assert headroom(["--config", str(config), "--output-dir", str(out)]) == 0
    assert report(["--output-dir", str(out)]) == 0
    text = (out / "README.md").read_text()
    assert "Step 1 sanity gate" in text and "Pre-registered main comparisons" in text and "Track B" in text
    evidence = json.loads((out / "evidence.json").read_text())
    assert "selection_frozen.json" in evidence["files"] and "e2_accuracy_vs_views.png" in evidence["figures"]
