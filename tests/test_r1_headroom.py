"""R1 Step 2: headroom diagnostic (evaluation/r1_headroom.py, scripts/r1_headroom.py)."""
import csv
import json

import numpy as np
import pytest

from evaluation import r1_headroom as h
from policy.feature_bank import FeatureBank
from tests.test_r1_sanity import make_formal_run


def _scenes(groups, rng, sharp=1.5):
    z = rng.normal(0, sharp, (groups, 6, 6))
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _scene(front, left, label=0):
    rest = np.full(6, 1 / 6)
    p = np.stack([front, left, rest, rest, rest, rest])
    return p[None], np.array([label])


def test_weight_grid():
    np.testing.assert_array_equal(h.weight_grid(1), [[1.0]])
    assert h.weight_grid(2).shape == (11, 2)
    three = h.weight_grid(3)
    assert len(three) == 67 and np.allclose(three.sum(axis=1), 1.0)
    assert any(np.allclose(row, 1 / 3) for row in three)
    with pytest.raises(ValueError):
        h.weight_grid(2, 0.3)


def test_wrong_views_can_pool_into_a_right_answer():
    p, y = _scene(np.array([0.45, 0.55, 0, 0, 0, 0]), np.array([0.45, 0, 0.55, 0, 0, 0]))
    out = h.subset_outcomes(p, y)
    s = h.SUBSETS.index((0, 1))
    assert out["mean"][0, s] and out["grid_linear"][0, s]
    assert not out["any_correct"][0, s] and out["conflict"][0, s] and not out["uneven"][0, s]
    front = h.SUBSETS.index((0,))
    assert not out["mean"][0, front] and not out["conflict"][0, front]


def test_uneven_quality_flag():
    p, y = _scene(np.array([0.95, 0.01, 0.01, 0.01, 0.01, 0.01]), np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1]))
    out = h.subset_outcomes(p, y)
    s = h.SUBSETS.index((0, 1))
    assert out["uneven"][0, s] and not out["conflict"][0, s] and out["any_correct"][0, s]


def test_bounds_hold_on_random_scenes():
    rng = np.random.default_rng(0)
    p, y = _scenes(300, rng), rng.integers(0, 6, 300)
    out = h.subset_outcomes(p, y)
    assert (out["grid_linear"] >= out["mean"]).all() and (out["grid_linear"] >= out["any_correct"]).all()
    assert (out["grid_log"] >= out["geo"]).all() and (out["grid_log"] >= out["any_correct"]).all()
    singles = [s for s, subset in enumerate(h.SUBSETS) if len(subset) == 1]
    for name in ("geo", "any_correct", "grid_linear", "grid_log"):
        np.testing.assert_array_equal(out[name][:, singles], out["mean"][:, singles])
    assert not out["conflict"][:, singles].any() and not out["uneven"][:, singles].any()


def test_summary_rows_and_gap():
    rng = np.random.default_rng(1)
    p, y = _scenes(60, rng), rng.integers(0, 6, 60)
    out = h.subset_outcomes(p, y)
    by_k, per_subset = h.summarize(out, dataset="d")
    assert [r["k"] for r in by_k] == ["1", "2", "3", "4", "2-4"]
    assert len(h.SUBSETS) == 26 and len(per_subset) == 26
    assert sum(r["fixed_sequence_prefix"] for r in per_subset) == 4
    assert [r["views"] for r in per_subset if r["fixed_sequence_prefix"]] == [
        "FRONT", "FRONT+CLOSER", "FRONT+TOP+CLOSER", "FRONT+TOP+BACK+CLOSER"]
    pooled = by_k[-1]
    assert pooled["gap_any_vs_mean"] == pytest.approx(pooled["any_correct"] - pooled["mean_accuracy"])
    assert h.multi_view_gap(out).mean() == pytest.approx(pooled["gap_any_vs_mean"])
    assert by_k[0]["gap_any_vs_mean"] == 0.0


def test_object_bootstrap_and_decision():
    flat = h.object_bootstrap(np.full(8, 0.05), list("aabbccdd"))
    assert flat["estimate"] == flat["low"] == flat["high"] == pytest.approx(0.05) and flat["objects"] == 4
    spread = h.object_bootstrap(np.array([0, 0, 0.1, 0.1]), list("aabb"), resamples=500)
    assert spread["low"] <= 0.05 <= spread["high"]
    assert h.headroom_decision(0.03) == "accuracy_lead"
    assert h.headroom_decision(0.025) == "borderline"
    assert h.headroom_decision(0.019) == "reliability_lead"


def test_script_reads_only_normal_val_and_strict_train(tmp_path, monkeypatch):
    _, config = make_formal_run(tmp_path)
    requested = []
    original = FeatureBank.for_split

    def spy(self, split, **kwargs):
        requested.append(split)
        return original(self, split, **kwargs)

    monkeypatch.setattr(FeatureBank, "for_split", spy)
    from scripts.r1_headroom import main
    out = tmp_path / "out"
    assert main(["--config", str(config), "--output-dir", str(out)]) == 0
    assert sorted(requested) == ["train", "val"]
    report = json.loads((out / "headroom.json").read_text())
    assert report["datasets"]["policy_val"]["scenes"] == 6 and report["datasets"]["strict_train"]["scenes"] == 12
    assert report["decision"]["outcome"] in {"accuracy_lead", "borderline", "reliability_lead"}
    assert report["inputs"]["matches_v3_record"] == dict(production=False, strict=False)
    with (out / "headroom.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10 and {r["dataset"] for r in rows} == {"policy_val", "strict_train"}
    with (out / "headroom_subsets.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 52


def test_script_refuses_a_strict_bank_without_oof_markers(tmp_path):
    root, config = make_formal_run(tmp_path)
    groups = root / "strict_bank"
    from policy.feature_bank import load_feature_bank
    from policy.shift_bank import save_feature_bank
    bank = load_feature_bank(groups)
    plain = [{k: v for k, v in g.items() if k != "oof"} for g in bank.groups]
    arrays = dict(probabilities=bank.probabilities, embeddings=bank.embeddings, positions=bank.positions, radii=bank.radii)
    records = (groups / "fold_records.json").read_text()
    import shutil
    shutil.rmtree(groups)
    save_feature_bank(plain, arrays, dict(recipe=dict(kind="plain"), source_paths={}), groups)
    (groups / "fold_records.json").write_text(records)
    from scripts.r1_headroom import main
    with pytest.raises(SystemExit, match="strict out-of-fold"):
        main(["--config", str(config), "--output-dir", str(tmp_path / "out")])
