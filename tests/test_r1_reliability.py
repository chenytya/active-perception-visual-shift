"""R1 Step 4: uncertainty scores and evaluation metrics (vision/reliability.py)."""
import math

import numpy as np
import pytest

from vision import reliability as r
from vision.calibration import classification_metrics
from vision.uncertainty import predictive_entropy

# Four samples used by several hand-computed checks: wrong, right, wrong, right.
SCORES = np.array([0.9, 0.8, 0.3, 0.1])
CORRECT = np.array([False, True, False, True])


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- scores
def test_softmax_scores_by_hand():
    p = np.array([0.5, 0.3, 0.2])
    assert r.entropy(p) == pytest.approx(predictive_entropy(p))
    assert r.msp(p) == pytest.approx(0.5)
    assert r.margin(p) == pytest.approx(0.8)
    assert r.gini(p) == pytest.approx(1 - 0.25 - 0.09 - 0.04)
    batch = np.array([[1.0, 0.0], [0.5, 0.5]])
    np.testing.assert_allclose(r.entropy(batch), [0.0, math.log(2)])
    with pytest.raises(ValueError):
        r.entropy([0.6, 0.6])


def test_energy_matches_logsumexp_and_temperature():
    z = np.array([[2.0, -1.0, 0.5], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(r.energy(z), -np.log(np.exp(z).sum(axis=1)))
    np.testing.assert_allclose(r.energy(z, 2.0), -2.0 * np.log(np.exp(z / 2.0).sum(axis=1)))
    np.testing.assert_allclose(r.energy(z + 3.0), r.energy(z) - 3.0)
    assert np.isfinite(r.energy(np.array([1000.0, 0.0])))


def test_mutual_information_and_disagreement():
    same = np.tile([0.7, 0.2, 0.1], (3, 1))
    assert r.mutual_information(same) == pytest.approx(0.0, abs=1e-12)
    assert r.mutual_information(same[:1]) == pytest.approx(0.0, abs=1e-12)
    split = np.array([[0.9, 0.1], [0.1, 0.9]])
    expected = math.log(2) - r.entropy(np.array([0.9, 0.1]))
    assert r.mutual_information(split) == pytest.approx(expected)
    rows = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])
    assert r.disagreement(rows, rows.mean(axis=0)) == pytest.approx(1 / 3)
    assert r.disagreement(rows[:1], rows[0]) == 0.0
    batched = np.stack([rows, rows[::-1]])
    np.testing.assert_allclose(r.mutual_information(batched), r.mutual_information(rows))


def test_leave_one_out_js():
    np.testing.assert_allclose(r.leave_one_out_js(np.tile([0.6, 0.4], (3, 1))), 0.0, atol=1e-12)
    np.testing.assert_array_equal(r.leave_one_out_js(np.array([[0.6, 0.4]])), [0.0])
    js = r.leave_one_out_js(np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9]]))
    assert js[2] > js[0] > 0 and js[0] == pytest.approx(js[1])
    assert js.max() <= math.log(2)


def test_mahalanobis_is_zero_at_a_class_mean_and_grows_away():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (200, 8)), rng.normal(5, 1, (200, 8))])
    y = np.repeat([0, 1], 200)
    scorer = r.MahalanobisScorer().fit(x, y)
    np.testing.assert_allclose(scorer.score(scorer.means), 0.0, atol=1e-9)
    assert scorer.score(np.full(8, 20.0)) > scorer.score(np.full(8, 5.2))
    assert scorer.distances(x[:3]).shape == (3, 2)
    assert scorer.score(x.reshape(4, 100, 8)).shape == (4, 100)


def test_knn_distance():
    rng = np.random.default_rng(1)
    bank = rng.normal(0, 1, (50, 4))
    scorer = r.KNNScorer(k=1).fit(bank)
    np.testing.assert_allclose(scorer.score(bank[:5]), 0.0, atol=1e-12)
    np.testing.assert_allclose(scorer.score(-bank[:1] * 1e6), r.KNNScorer(k=1).fit(bank).score(-bank[:1]))
    assert r.KNNScorer(k=3).fit(bank).score(bank[:5]).min() > 0


# ---------------------------------------------------------------- error detection
def test_error_detection_by_hand():
    assert r.error_auroc(SCORES, CORRECT) == pytest.approx(0.75)
    assert r.error_aupr(SCORES, CORRECT) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert r.fpr_at_tpr(SCORES, CORRECT, 0.95) == pytest.approx(0.5)
    assert r.fpr_at_tpr(SCORES, CORRECT, 0.5) == pytest.approx(0.0)
    coverage, risk = r.risk_coverage(SCORES, CORRECT)
    np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0.0, 0.5, 1 / 3, 0.5])
    assert r.aurc(SCORES, CORRECT) == pytest.approx((0 + 0.5 + 1 / 3 + 0.5) / 4)
    assert r.e_aurc(SCORES, CORRECT) == pytest.approx(r.aurc(SCORES, CORRECT) - (0 + 0 + 1 / 3 + 0.5) / 4)
    assert r.selective_accuracy(SCORES, CORRECT, 0.5) == pytest.approx(0.5)
    assert r.selective_accuracy(SCORES, CORRECT, 0.25) == pytest.approx(1.0)


def test_perfect_ranking():
    correct = np.array([True, True, True, False, False])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert r.error_auroc(scores, correct) == 1.0
    assert r.error_aupr(scores, correct) == pytest.approx(1.0)
    assert r.fpr_at_tpr(scores, correct) == 0.0
    assert r.e_aurc(scores, correct) == pytest.approx(0.0, abs=1e-15)
    assert r.error_auroc(-scores, correct) == 0.0


def test_metrics_are_invariant_to_monotone_transforms():
    rng = np.random.default_rng(2)
    scores, correct = rng.normal(0, 1, 300), rng.random(300) < 0.8
    transformed = np.exp(3 * scores) + 7
    for metric in (r.error_auroc, r.error_aupr, r.fpr_at_tpr, r.aurc, r.e_aurc):
        assert metric(transformed, correct) == pytest.approx(metric(scores, correct))


def test_ties_do_not_depend_on_storage_order():
    scores = np.array([0.5, 0.5, 0.2, 0.2])
    correct = np.array([False, True, True, False])
    assert r.error_auroc(scores[:2], correct[:2]) == 0.5
    flipped = [1, 0, 3, 2]
    for metric in (r.error_auroc, r.error_aupr, r.aurc, r.fpr_at_tpr):
        assert metric(scores, correct) == pytest.approx(metric(scores[flipped], correct[flipped]))
    np.testing.assert_allclose(r.risk_coverage(np.zeros(2), [True, False])[1], [0.5, 0.5])


def test_degenerate_inputs():
    assert math.isnan(r.error_auroc([0.1, 0.2], [True, True]))
    assert math.isnan(r.error_aupr([0.1, 0.2], [True, True]))
    assert math.isnan(r.fpr_at_tpr([0.1, 0.2], [False, False]))
    assert r.aurc([0.1, 0.2], [True, True]) == 0.0
    assert math.isnan(r.high_confidence_error_rate([0.95], [True]))
    with pytest.raises(ValueError):
        r.error_auroc([0.1, np.nan], [True, False])
    with pytest.raises(ValueError):
        r.error_auroc([0.1], [True, False])


def test_high_confidence_error_rate():
    confidence = np.array([0.95, 0.6, 0.92, 0.99])
    correct = np.array([False, False, False, True])
    assert r.high_confidence_error_rate(confidence, correct) == pytest.approx(2 / 3)


def test_error_detection_report_fields():
    report = r.error_detection_report(SCORES, CORRECT)
    assert report["samples"] == 4 and report["errors"] == 2
    assert report["auroc"] == pytest.approx(0.75)
    assert set(report) >= {"aupr_error", "fpr_at_95tpr", "aurc", "e_aurc", "selective_accuracy_80"}


# ---------------------------------------------------------------- probability quality
def test_nll_and_ece_match_the_existing_calibration_metrics():
    rng = np.random.default_rng(3)
    logits = rng.normal(0, 2, (200, 6))
    labels = rng.integers(0, 6, 200)
    reference = classification_metrics(logits, labels, temperature=1.33)
    p = _softmax(logits / 1.33)
    assert r.nll(p, labels) == pytest.approx(reference["nll"])
    assert r.ece(p, labels) == pytest.approx(reference["ece"])


def test_brier_and_adaptive_ece_by_hand():
    assert r.brier(np.eye(3), np.arange(3)) == 0.0
    assert r.brier(np.array([[0.5, 0.5]]), np.array([0])) == pytest.approx(0.5)
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.7, 0.3]])
    labels = np.array([0, 1, 0, 0])
    assert r.adaptive_ece(p, labels, bins=1) == pytest.approx(abs(0.75 - 0.75))
    assert r.adaptive_ece(p, labels, bins=2) == pytest.approx(0.5 * abs(1.0 - 0.65) + 0.5 * abs(0.5 - 0.85))
    report = r.probability_report(p, labels)
    assert report["accuracy"] == 0.75 and report["high_confidence_error_rate"] == 0.0


def test_uncertainty_response():
    out = r.uncertainty_response([0.2, 0.4], [0.5, 0.7], 0.9, 0.7)
    assert out["uncertainty_rise"] == pytest.approx(0.3) and out["ratio"] == pytest.approx(1.5)
    assert math.isnan(r.uncertainty_response([0.2], [0.3], 0.8, 0.9)["ratio"])
