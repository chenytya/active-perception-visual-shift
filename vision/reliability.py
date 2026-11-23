"""R1 uncertainty scores and evaluation metrics (docs/r1_implementation_plan.md, Step 4).

Scores follow one convention: **larger means more uncertain**. Error-detection metrics treat a
wrong prediction as the positive class and are tie-aware, so they never depend on the order in
which equal scores happen to be stored.

Score families
    softmax        entropy, msp, margin, gini           (single view or fused posterior)
    logit space    energy                               (needs logits, e.g. fc(embedding))
    multi-view     mutual_information, disagreement      (k >= 2 observed views)
    feature space  MahalanobisScorer, KNNScorer         (fitted on Normal training embeddings)

Metrics
    error detection   error_auroc, error_aupr, fpr_at_tpr, risk_coverage, aurc, e_aurc,
                      selective_accuracy, high_confidence_error_rate
    probabilities     nll, brier, ece, adaptive_ece
    shift             uncertainty_response
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-12


def _probabilities(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] < 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("expected finite nonnegative probabilities with a class axis")
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError("probabilities must sum to one along the last axis")
    return p


# ---------------------------------------------------------------- softmax scores
def entropy(p) -> np.ndarray:
    """Predictive entropy in nats over the last axis."""
    p = _probabilities(p)
    return -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=-1)


def msp(p) -> np.ndarray:
    """1 - maximum softmax probability."""
    return 1.0 - _probabilities(p).max(axis=-1)


def margin(p) -> np.ndarray:
    """1 - (top-1 minus top-2 probability)."""
    top = np.sort(_probabilities(p), axis=-1)
    return 1.0 - (top[..., -1] - top[..., -2])


def gini(p) -> np.ndarray:
    """1 - sum p^2 (DOCTOR, Granese et al. 2021)."""
    return 1.0 - (_probabilities(p) ** 2).sum(axis=-1)


def softmax_scores(p) -> dict[str, np.ndarray]:
    return dict(entropy=entropy(p), msp=msp(p), margin=margin(p), gini=gini(p))


# ---------------------------------------------------------------- logit space
def energy(logits, temperature: float = 1.0) -> np.ndarray:
    """-T logsumexp(z / T) (Liu et al. 2020); larger means less in-distribution."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    z = np.asarray(logits, dtype=np.float64) / temperature
    if not np.isfinite(z).all():
        raise ValueError("logits must be finite")
    top = z.max(axis=-1, keepdims=True)
    return -temperature * (top[..., 0] + np.log(np.exp(z - top).sum(axis=-1)))


# ---------------------------------------------------------------- multi-view disagreement
def mutual_information(rows) -> np.ndarray:
    """H(mean_i p_i) - mean_i H(p_i) over the view axis (-2): disagreement among observed views.

    The views play the role of ensemble members (BALD form). Zero for one view or identical views.
    """
    rows = _probabilities(rows)
    if rows.ndim < 2:
        raise ValueError("expected [..., k, classes] rows")
    value = entropy(rows.mean(axis=-2)) - entropy(rows).mean(axis=-1)
    return np.maximum(value, 0.0)          # Jensen: nonnegative up to rounding


def disagreement(rows, fused) -> np.ndarray:
    """Fraction of observed views whose argmax differs from the fused argmax (0 for one view)."""
    rows, fused = _probabilities(rows), _probabilities(fused)
    if rows.ndim < 2 or rows.shape[:-2] != fused.shape[:-1]:
        raise ValueError("rows [..., k, C] and fused [..., C] do not align")
    return (rows.argmax(axis=-1) != fused.argmax(axis=-1)[..., None]).mean(axis=-1)


def leave_one_out_js(rows) -> np.ndarray:
    """Jensen-Shannon divergence of each view to the mean of the other observed views; [k], 0 if k = 1."""
    rows = _probabilities(rows)
    if rows.ndim != 2:
        raise ValueError("expected [k, classes] rows")
    k = len(rows)
    if k == 1:
        return np.zeros(1)
    others = (rows.sum(axis=0, keepdims=True) - rows) / (k - 1)
    middle = 0.5 * (rows + others)
    return np.maximum(entropy(middle) - 0.5 * (entropy(rows) + entropy(others)), 0.0)


# ---------------------------------------------------------------- feature space
class MahalanobisScorer:
    """Squared Mahalanobis distance to the nearest class mean with a shared covariance (Lee et al. 2018).

    Fit only on Normal training embeddings. ``ridge`` (relative to the mean variance) keeps the
    512-d covariance invertible.
    """

    def __init__(self, ridge: float = 1e-3) -> None:
        if not math.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and nonnegative")
        self.ridge = ridge
        self.means: np.ndarray | None = None
        self.precision: np.ndarray | None = None

    def fit(self, embeddings, labels) -> "MahalanobisScorer":
        x = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels)
        if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all():
            raise ValueError("expected finite [N, D] embeddings and N labels")
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("need at least two classes")
        self.classes = classes
        self.means = np.stack([x[y == c].mean(axis=0) for c in classes])
        centred = x - self.means[np.searchsorted(classes, y)]
        covariance = centred.T @ centred / len(x)
        scale = float(np.trace(covariance) / covariance.shape[0]) or 1.0
        covariance += self.ridge * scale * np.eye(covariance.shape[0])
        self.precision = np.linalg.inv(covariance)
        return self

    def distances(self, embeddings) -> np.ndarray:
        """[..., n_classes] squared distances to every class mean."""
        if self.means is None:
            raise RuntimeError("fit the scorer first")
        x = np.asarray(embeddings, dtype=np.float64)
        diff = x[..., None, :] - self.means
        return np.einsum("...cd,de,...ce->...c", diff, self.precision, diff)

    def score(self, embeddings) -> np.ndarray:
        return self.distances(embeddings).min(axis=-1)


class KNNScorer:
    """Cosine distance to the k-th nearest normalized training embedding (Sun et al. 2022)."""

    def __init__(self, k: int = 10) -> None:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k
        self.bank: np.ndarray | None = None

    @staticmethod
    def _normalize(x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), EPS)

    def fit(self, embeddings) -> "KNNScorer":
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim != 2 or len(x) < self.k or not np.isfinite(x).all():
            raise ValueError("expected finite [N, D] embeddings with N >= k")
        self.bank = self._normalize(x)
        return self

    def score(self, embeddings) -> np.ndarray:
        if self.bank is None:
            raise RuntimeError("fit the scorer first")
        query = self._normalize(embeddings)
        flat = query.reshape(-1, query.shape[-1])
        similarity = flat @ self.bank.T
        kth = np.partition(-similarity, self.k - 1, axis=1)[:, self.k - 1]
        return (1.0 + kth).reshape(query.shape[:-1])        # 1 - cos of the k-th neighbour


# ---------------------------------------------------------------- error detection
def _detection_inputs(scores, correct):
    s = np.asarray(scores, dtype=np.float64).ravel()
    c = np.asarray(correct).ravel()
    if c.dtype != np.bool_:
        if not np.isin(c, (0, 1)).all():
            raise ValueError("correct must be boolean or 0/1")
        c = c.astype(bool)
    if s.shape != c.shape or not len(s) or not np.isfinite(s).all():
        raise ValueError("expected equally long, nonempty, finite scores and correctness flags")
    return s, c


def _tie_groups(s):
    """Unique scores in descending order and, for each sample, its group index."""
    unique, inverse = np.unique(-s, return_inverse=True)
    return -unique, inverse


def error_auroc(scores, correct) -> float:
    """P(score of a wrong sample > score of a correct one), ties counting 1/2; NaN if one class is absent."""
    s, c = _detection_inputs(scores, correct)
    errors, n_err, n_ok = ~c, int((~c).sum()), int(c.sum())
    if not n_err or not n_ok:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    start = 0
    while start < len(s):                       # average ranks over ties
        stop = start
        while stop + 1 < len(s) and sorted_s[stop + 1] == sorted_s[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return float((ranks[errors].sum() - n_err * (n_err + 1) / 2) / (n_err * n_ok))


def _threshold_counts(s, c):
    """Cumulative (errors, corrects) flagged when thresholding at each unique score, descending."""
    unique, group = _tie_groups(s)
    err = np.bincount(group, weights=(~c).astype(float), minlength=len(unique))
    ok = np.bincount(group, weights=c.astype(float), minlength=len(unique))
    return np.cumsum(err), np.cumsum(ok)


def error_aupr(scores, correct) -> float:
    """Average precision for detecting errors (positive = wrong); NaN without errors."""
    s, c = _detection_inputs(scores, correct)
    n_err = int((~c).sum())
    if not n_err:
        return float("nan")
    tp, fp = _threshold_counts(s, c)
    precision = tp / (tp + fp)
    recall = tp / n_err
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def fpr_at_tpr(scores, correct, tpr: float = 0.95) -> float:
    """Share of correct samples flagged at the first threshold that flags >= tpr of the errors."""
    if not 0 < tpr <= 1:
        raise ValueError("tpr must be in (0, 1]")
    s, c = _detection_inputs(scores, correct)
    n_err, n_ok = int((~c).sum()), int(c.sum())
    if not n_err or not n_ok:
        return float("nan")
    tp, fp = _threshold_counts(s, c)
    first = int(np.argmax(tp / n_err >= tpr - 1e-12))
    return float(fp[first] / n_ok)


def risk_coverage(scores, correct) -> tuple[np.ndarray, np.ndarray]:
    """Coverage i/N and selective risk when keeping the i most certain samples, i = 1..N.

    Within a tie group the expected number of errors under random tie-breaking is used, so the
    curve does not depend on storage order.
    """
    s, c = _detection_inputs(scores, correct)
    n = len(s)
    order = np.argsort(s, kind="mergesort")                  # most certain first
    sorted_s, sorted_err = s[order], (~c[order]).astype(float)
    cumulative = np.empty(n)
    done, start = 0.0, 0
    while start < n:
        stop = start
        while stop + 1 < n and sorted_s[stop + 1] == sorted_s[start]:
            stop += 1
        size = stop - start + 1
        rate = sorted_err[start:stop + 1].mean()
        cumulative[start:stop + 1] = done + rate * np.arange(1, size + 1)
        done += sorted_err[start:stop + 1].sum()
        start = stop + 1
    kept = np.arange(1, n + 1)
    return kept / n, cumulative / kept


def aurc(scores, correct) -> float:
    """Area under the risk-coverage curve (mean selective risk over i = 1..N; Geifman et al. 2019)."""
    return float(risk_coverage(scores, correct)[1].mean())


def e_aurc(scores, correct) -> float:
    """AURC minus the AURC of a perfect ranking of the same predictions (0 = perfect)."""
    _, c = _detection_inputs(scores, correct)
    return aurc(scores, correct) - aurc((~c).astype(float), c)


def selective_accuracy(scores, correct, coverage: float) -> float:
    """Accuracy on the most certain ``coverage`` share of samples (at least one sample)."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    _, risk = risk_coverage(scores, correct)
    kept = max(1, int(math.floor(coverage * len(risk) + 1e-9)))
    return float(1.0 - risk[kept - 1])


def high_confidence_error_rate(confidence, correct, threshold: float = 0.9) -> float:
    """Among wrong predictions, the share with confidence (max probability) >= threshold."""
    conf, c = _detection_inputs(confidence, correct)
    wrong = ~c
    return float((conf[wrong] >= threshold).mean()) if wrong.any() else float("nan")


def error_detection_report(scores, correct) -> dict:
    s, c = _detection_inputs(scores, correct)
    return dict(samples=int(len(s)), errors=int((~c).sum()), auroc=error_auroc(s, c), aupr_error=error_aupr(s, c),
                fpr_at_95tpr=fpr_at_tpr(s, c, 0.95), aurc=aurc(s, c), e_aurc=e_aurc(s, c),
                selective_accuracy_80=selective_accuracy(s, c, 0.8),
                selective_accuracy_90=selective_accuracy(s, c, 0.9))


# ---------------------------------------------------------------- probability quality
def _labelled(p, labels):
    p = _probabilities(p)
    y = np.asarray(labels)
    if p.ndim != 2 or y.shape != (len(p),) or not len(p):
        raise ValueError("expected [N, C] probabilities and N labels")
    if not np.issubdtype(y.dtype, np.integer) or ((y < 0) | (y >= p.shape[1])).any():
        raise ValueError("labels must be integer class indices")
    return p, y.astype(np.int64)


def nll(p, labels) -> float:
    p, y = _labelled(p, labels)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0)).mean())


def brier(p, labels) -> float:
    """Multi-class Brier score: mean over samples of sum_c (p_c - 1[c = y])^2, in [0, 2]."""
    p, y = _labelled(p, labels)
    target = np.zeros_like(p)
    target[np.arange(len(y)), y] = 1.0
    return float(((p - target) ** 2).sum(axis=1).mean())


def _calibration_gap(confidence, correct, groups) -> float:
    total = 0.0
    for members in groups:
        if len(members):
            total += len(members) * abs(correct[members].mean() - confidence[members].mean())
    return float(total / len(confidence))


def ece(p, labels, bins: int = 15) -> float:
    """Equal-width ECE with the binning of vision.calibration.classification_metrics."""
    p, y = _labelled(p, labels)
    confidence, correct = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    ids = np.minimum((confidence * bins).astype(int), bins - 1)
    return _calibration_gap(confidence, correct, [np.flatnonzero(ids == k) for k in range(bins)])


def adaptive_ece(p, labels, bins: int = 15) -> float:
    """Equal-mass ECE: samples sorted by confidence and split into ``bins`` near-equal groups."""
    p, y = _labelled(p, labels)
    confidence, correct = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    order = np.argsort(confidence, kind="mergesort")
    return _calibration_gap(confidence, correct, np.array_split(order, min(bins, len(order))))


def probability_report(p, labels, *, high_confidence: float = 0.9) -> dict:
    p, y = _labelled(p, labels)
    correct = p.argmax(axis=1) == y
    return dict(samples=int(len(y)), accuracy=float(correct.mean()), nll=nll(p, y), brier=brier(p, y),
                ece=ece(p, y), adaptive_ece=adaptive_ece(p, y),
                high_confidence_error_rate=high_confidence_error_rate(p.max(axis=1), correct, high_confidence))


# ---------------------------------------------------------------- shift response
def uncertainty_response(normal_scores, shift_scores, normal_accuracy: float, shift_accuracy: float) -> dict:
    """Rise of mean uncertainty from Normal to a shift, relative to the accuracy drop.

    A ratio near 0 means the model gets more wrong without becoming less certain. The ratio is
    NaN when accuracy does not drop.
    """
    normal = np.asarray(normal_scores, dtype=np.float64)
    shift = np.asarray(shift_scores, dtype=np.float64)
    if not len(normal) or not len(shift):
        raise ValueError("need scores under both conditions")
    rise = float(shift.mean() - normal.mean())
    drop = float(normal_accuracy - shift_accuracy)
    return dict(uncertainty_rise=rise, accuracy_drop=drop, ratio=rise / drop if drop > 0 else float("nan"))
