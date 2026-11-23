"""R1 Step 7 components: image-quality features, reliability model, EDL head, evidential fusion."""
import numpy as np
import pytest

from policy import r1_fusion as f
from policy import r1_reliability_model as rm
from policy.r1_edl import EDLHead, edl_loss, vacuity
from vision import reliability as rel
from vision.quality_features import QUALITY_FEATURES, image_quality


def _image(level=200, size=64, blob=None):
    image = np.full((size, size, 3), level, dtype=np.uint8)
    if blob is not None:
        image[20:44, 20:44] = blob
    return image


def _probs(rng, n, sharp=2.0):
    z = rng.normal(0, sharp, (n, 6, 6))
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- image quality
def test_image_quality_responds_to_darkness_and_occluders():
    bright = image_quality(_image(200, blob=(30, 90, 160)))
    dark = image_quality(_image(10, blob=(3, 9, 16)))
    blank = image_quality(_image(200))
    names = dict(zip(QUALITY_FEATURES, range(len(QUALITY_FEATURES))))
    assert len(bright) == len(QUALITY_FEATURES)
    assert dark[names["brightness"]] < bright[names["brightness"]]
    assert dark[names["dark_fraction"]] > 0.9 > bright[names["dark_fraction"]]
    assert blank[names["foreground_fraction"]] == 0.0 and blank[names["foreground_contrast"]] == 0.0
    assert bright[names["foreground_fraction"]] == pytest.approx(24 * 24 / 64 ** 2)
    assert bright[names["edge_density"]] > blank[names["edge_density"]]
    with pytest.raises(ValueError):
        image_quality(np.zeros((64, 64), dtype=np.uint8))


# ---------------------------------------------------------------- reliability model
def test_view_features_layout():
    rng = np.random.default_rng(0)
    p = _probs(rng, 5)
    extra = rng.normal(0, 1, (5, 6, 1 + len(QUALITY_FEATURES)))
    spec = rm.FeatureSpec("all", energy=True, quality=QUALITY_FEATURES)
    x = rm.view_features(p[:, [0, 3]], (0, 3), extra[:, [0, 3]], spec)
    assert x.shape == (5, 2, len(spec.names))
    names = list(spec.names)
    np.testing.assert_array_equal(x[:, 0, names.index("view_0")], 1.0)
    np.testing.assert_array_equal(x[:, 1, names.index("view_3")], 1.0)
    np.testing.assert_array_equal(x[:, :, names.index("energy")], extra[:, [0, 3], 0])
    np.testing.assert_array_equal(x[..., -len(QUALITY_FEATURES):], extra[:, [0, 3], 1:])
    single = rm.view_features(p[:, [0]], (0,), None, rm.FeatureSpec("prob"))
    assert (single[..., list(rm.FeatureSpec("prob").names).index("single_view")] == 1).all()
    with pytest.raises(ValueError):
        rm.FeatureSpec("img")


def test_training_rows_cover_every_view_of_every_subset():
    rng = np.random.default_rng(1)
    p, y = _probs(rng, 4), rng.integers(0, 6, 4)
    rows = rm.training_rows(p, y, list("aabb"), [0, 0, 1, 1], None, rm.FeatureSpec("prob"))
    assert len(rows["y"]) == 4 * 81                     # sum of k over the 26 FRONT-first subsets
    assert set(rows["folds"]) == {0, 1} and set(rows["objects"]) == {"a", "b"}


def test_logistic_model_learns_a_signal_and_round_trips():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (600, 3))
    y = (x[:, 0] + 0.2 * rng.normal(0, 1, 600) > 0).astype(float)
    model = rm.LogisticModel(0.01).fit(x, y)
    assert rel.error_auroc(1 - model.predict_proba(x), y.astype(bool)) > 0.95
    clone = rm.LogisticModel.from_dict(model.to_dict())
    np.testing.assert_allclose(clone.predict_proba(x), model.predict_proba(x))
    strong = rm.LogisticModel(100.0).fit(x, y)
    assert np.abs(strong.coef).max() < np.abs(model.coef).max()
    table = rm.cross_validate(x, y, np.arange(600) % 3, [0.01, 100.0])
    assert rm.choose_l2(table) == 0.01 and table[0]["folds"] == 3


def test_fit_reliability_and_scorer():
    rng = np.random.default_rng(3)
    p, y = _probs(rng, 60, 3.0), rng.integers(0, 6, 60)
    spec = rm.FeatureSpec("prob")
    model = rm.fit_reliability(p, y, np.arange(60) // 5, (np.arange(60) // 5) % 3, None, spec, [0.01, 1.0])
    assert sum(row["chosen"] for row in model.cv) == 1 and model.training_rows == 60 * 81
    scores = model(p[0, [0, 2, 4]], (0, 2, 4), None)
    assert scores.shape == (3,) and ((scores > 0) & (scores <= 1)).all()
    clone = rm.ReliabilityModel.from_dict(model.to_dict())
    np.testing.assert_allclose(clone(p[0, [0, 2]], (0, 2), None), model(p[0, [0, 2]], (0, 2), None))
    assert clone.sha256() == model.sha256()
    fused = f.ReliabilityFuser("quality_prob", model, gamma=2.0).fuse(p[0, [0, 2]], (0, 2))
    assert fused.fused_probs.sum() == pytest.approx(1.0)


def test_energy_table_uses_the_head_that_produced_each_row():
    rng = np.random.default_rng(4)
    groups = [dict(group_id="a"), dict(group_id="b", oof=dict(outer_fold=1))]
    bank = type("B", (), dict(groups=groups, probabilities=np.zeros((2, 6, 6)),
                              embeddings=rng.normal(0, 1, (2, 6, 512))))()
    production = (rng.normal(0, 0.1, (6, 512)), np.zeros(6), 1.3)
    fold = (rng.normal(0, 0.1, (6, 512)), np.ones(6), 1.1)
    table = rm.energy_table(bank, production, {1: fold})
    np.testing.assert_allclose(table[0], rel.energy(rm.head_logits(bank.embeddings[0], *production[:2]), 1.3))
    np.testing.assert_allclose(table[1], rel.energy(rm.head_logits(bank.embeddings[1], *fold[:2]), 1.1))
    with pytest.raises(ValueError):
        rm.energy_table(bank, production, {})


# ---------------------------------------------------------------- EDL and evidential fusion
def test_edl_head_learns_separable_classes_and_round_trips(tmp_path):
    rng = np.random.default_rng(5)
    y = np.repeat(np.arange(6), 40)
    x = rng.normal(0, 0.3, (240, 16))
    x[np.arange(240), y] += 3.0
    head = EDLHead(16, seed=0).fit(x, y, epochs=60, anneal_epochs=10, lr=0.05)
    alpha = head.alpha(x)
    assert (alpha.argmax(axis=1) == y).mean() > 0.95
    assert head.history[-1] < head.history[0]
    assert vacuity(alpha).mean() < vacuity(head.alpha(rng.normal(0, 0.3, (50, 16)))).mean()
    head.save(tmp_path / "edl.pt")
    clone = EDLHead.load(tmp_path / "edl.pt")
    np.testing.assert_allclose(clone.alpha(x[:5]), alpha[:5])
    assert clone.sha256() == head.sha256()


def test_edl_loss_is_lower_for_the_right_class():
    import torch

    target = torch.tensor([[1.0, 0, 0, 0, 0, 0]], dtype=torch.float64)
    right = torch.tensor([[20.0, 1, 1, 1, 1, 1]], dtype=torch.float64)
    wrong = torch.tensor([[1.0, 20, 1, 1, 1, 1]], dtype=torch.float64)
    assert float(edl_loss(right, target, 1.0)) < float(edl_loss(wrong, target, 1.0))


def test_dirichlet_combination():
    one = np.array([[5.0, 1, 1, 1, 1, 1]])
    alpha, u = f.combine_dirichlets(one)
    np.testing.assert_allclose(alpha, one[0])
    assert u == pytest.approx(6 / 10)
    two, u2 = f.combine_dirichlets(np.array([[5.0, 1, 1, 1, 1, 1], [4.0, 1, 1, 1, 1, 1]]))
    assert u2 < u and two.argmax() == 0
    rng = np.random.default_rng(6)
    alphas = 1 + rng.gamma(1.0, 2.0, (3, 6))
    a, _ = f.combine_dirichlets(alphas)
    b, _ = f.combine_dirichlets(alphas[[2, 0, 1]])
    np.testing.assert_allclose(a / a.sum(), b / b.sum(), atol=1e-10)
    with pytest.raises(ValueError):
        f.combine_dirichlets(np.array([[0.5, 1, 1, 1, 1, 1]]))


def test_evidential_fuser():
    rows = np.full((2, 6), 1 / 6)
    alphas = np.array([[9.0, 1, 1, 1, 1, 1], [1.0, 1, 1, 1, 1, 1]])
    state = f.EvidentialFuser(lambda r, v, x: alphas).fuse(rows, (0, 3))
    assert state.fused_probs.argmax() == 0 and state.fused_probs.sum() == pytest.approx(1.0)
    assert state.per_view_reliability[0] == pytest.approx(1.0)        # the vacuous view carries no belief
    assert 0 < state.uncertainty["vacuity"] < 1
    with pytest.raises(ValueError):
        f.EvidentialFuser(lambda r, v, x: alphas[:1]).fuse(rows, (0, 3))
