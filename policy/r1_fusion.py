"""R1 evidence fusion (docs/r1_implementation_plan.md, Step 6).

Every fuser is causal: it receives only the observed views' calibrated rows ``[k, 6]``, their view
indices and optional per-view features, and returns an ``EvidenceState``. R3 reads per-view posteriors
from that state instead of inverting a mean fusion.

    mean, geo            the v3 rules, bit-for-bit identical to policy.offline.fuse_probabilities
    conf_lin, conf_log   weights exp(-beta * H_i), linear or logarithmic pool (beta = 0 is mean / geo)
    reliability          weights r_i ** gamma from a fitted reliability model (quality_* of Step 7)
    evidential           per-view Dirichlets (EDL head) combined by the reduced Dempster rule (TMC)
    oracle_weight        diagnostic only: weights the views whose argmax is the true class

``OfflineEpisode(..., fuser=...)`` uses a fuser in place of the protocol's fusion rule; without one the
v3 path is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Protocol

import numpy as np

from policy.offline import fuse_probabilities
from vision import reliability as rel

POOLS = ("linear", "log")


@dataclass(frozen=True)
class EvidenceState:
    """What R1 hands to the policy and to R3 after each observation."""

    view_ids: tuple[int, ...]            # indices into VIEW_IDS, in observation order
    per_view_probs: np.ndarray           # [k, 6] calibrated posteriors of the observed views
    per_view_reliability: np.ndarray     # [k] normalized weights (sum to one)
    fused_probs: np.ndarray              # [6]
    uncertainty: dict = field(default_factory=dict)   # entropy, msp, margin, mutual_information, disagreement


class Fuser(Protocol):
    name: str

    def fuse(self, probs: np.ndarray, view_ids: tuple[int, ...],
             features: np.ndarray | None = None) -> EvidenceState: ...


def _rows(probs, view_ids) -> tuple[np.ndarray, tuple[int, ...]]:
    rows = np.asarray(probs, dtype=np.float64)
    view_ids = tuple(int(v) for v in view_ids)
    if rows.ndim != 2 or not len(rows) or rows.shape[1] < 2 or len(view_ids) != len(rows):
        raise ValueError("expected [k, classes] rows with one view id per row")
    if len(set(view_ids)) != len(view_ids):
        raise ValueError("a view may be observed only once")
    if not np.isfinite(rows).all() or (rows < 0).any() or not np.allclose(rows.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("rows must be finite probability vectors")
    return rows, view_ids


def _pool(rows: np.ndarray, weights: np.ndarray, pool: str) -> np.ndarray:
    """Weighted linear or logarithmic opinion pool; ``weights`` are normalized and positive."""
    if pool == "linear":
        fused = weights @ rows
        return fused / fused.sum()
    log_pool = weights @ np.log(np.clip(rows, 1e-12, 1.0))
    value = np.exp(log_pool - log_pool.max())
    return value / value.sum()


def _normalize(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be finite, nonnegative and not all zero")
    return w / w.sum()


def evidence_state(rows: np.ndarray, view_ids: tuple[int, ...], weights: np.ndarray,
                   fused: np.ndarray, **extra_uncertainty) -> EvidenceState:
    fused = np.asarray(fused, dtype=np.float64)
    uncertainty = dict(entropy=float(rel.entropy(fused)), msp=float(rel.msp(fused)), margin=float(rel.margin(fused)),
                       mutual_information=float(rel.mutual_information(rows)),
                       disagreement=float(rel.disagreement(rows, fused)), **extra_uncertainty)
    return EvidenceState(view_ids, rows.copy(), np.asarray(weights, dtype=np.float64), fused, uncertainty)


class _EqualWeightFuser:
    rule = "mean"

    def __init__(self) -> None:
        self.name = self.rule

    def fuse(self, probs, view_ids, features=None) -> EvidenceState:
        rows, view_ids = _rows(probs, view_ids)
        return evidence_state(rows, view_ids, np.full(len(rows), 1.0 / len(rows)), fuse_probabilities(rows, self.rule))


class MeanFuser(_EqualWeightFuser):
    """Arithmetic mean: the frozen v3 rule."""

    rule = "mean"


class GeoFuser(_EqualWeightFuser):
    """Normalized geometric mean."""

    rule = "geo"


def _equal_pool(rows, pool):
    return fuse_probabilities(rows, "mean" if pool == "linear" else "geo")


class ConfidenceFuser:
    """w_i = exp(-beta * H_i): ``conf_lin`` (linear pool) or ``conf_log`` (logarithmic pool).

    With equal weights (beta = 0, or equal entropies) it returns exactly the mean / geo fusion.
    """

    def __init__(self, beta: float, pool: str = "linear") -> None:
        if not math.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}")
        self.beta, self.pool = float(beta), pool
        self.name = "conf_lin" if pool == "linear" else "conf_log"

    def weights(self, rows: np.ndarray) -> np.ndarray:
        h = rel.entropy(rows)
        return _normalize(np.exp(-self.beta * (h - h.min())))    # shift for stability; ratios unchanged

    def fuse(self, probs, view_ids, features=None) -> EvidenceState:
        rows, view_ids = _rows(probs, view_ids)
        w = self.weights(rows)
        fused = _equal_pool(rows, self.pool) if np.all(w == w[0]) else _pool(rows, w, self.pool)
        return evidence_state(rows, view_ids, w, fused)


Reliability = Callable[[np.ndarray, tuple[int, ...], "np.ndarray | None"], np.ndarray]


class ReliabilityFuser:
    """w_i ∝ r_i ** gamma, with r_i from a reliability model (Step 7), linear or logarithmic pool.

    ``reliability(rows, view_ids, features)`` returns one positive score per observed view; it must
    read only what it is given. gamma = 0 (or equal scores) gives exactly the mean / geo fusion.
    """

    def __init__(self, name: str, reliability: Reliability, *, gamma: float = 1.0, pool: str = "linear") -> None:
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}")
        self.name, self.reliability, self.gamma, self.pool = name, reliability, float(gamma), pool

    def fuse(self, probs, view_ids, features=None) -> EvidenceState:
        rows, view_ids = _rows(probs, view_ids)
        scores = np.asarray(self.reliability(rows, view_ids, features), dtype=np.float64)
        if scores.shape != (len(rows),) or not np.isfinite(scores).all() or (scores <= 0).any():
            raise ValueError("reliability must return one positive finite score per view")
        w = _normalize(np.exp(self.gamma * (np.log(scores) - np.log(scores).max())))
        fused = _equal_pool(rows, self.pool) if np.all(w == w[0]) else _pool(rows, w, self.pool)
        return evidence_state(rows, view_ids, w, fused)


class OracleWeightFuser:
    """Diagnostic only (uses the label): mean of the views whose argmax is correct, else plain mean.

    Never part of a comparison or a selection.
    """

    diagnostic = True

    def __init__(self, label: int) -> None:
        self.label, self.name = int(label), "oracle_weight"

    def fuse(self, probs, view_ids, features=None) -> EvidenceState:
        rows, view_ids = _rows(probs, view_ids)
        hit = rows.argmax(axis=1) == self.label
        w = _normalize(hit.astype(float)) if hit.any() else np.full(len(rows), 1.0 / len(rows))
        fused = fuse_probabilities(rows[hit], "mean") if hit.any() else fuse_probabilities(rows, "mean")
        return evidence_state(rows, view_ids, w, fused)


def combine_dirichlets(alphas) -> tuple[np.ndarray, float]:
    """Reduced Dempster combination of per-view Dirichlet opinions (TMC, Han et al.): fused alpha and vacuity.

    Opinion of a Dirichlet alpha: belief b = (alpha - 1) / S, vacuity u = K / S. Two opinions combine as
    b = (b1 b2 + b1 u2 + b2 u1) / (1 - C), u = u1 u2 / (1 - C), with conflict C = sum_{i != j} b1_i b2_j.
    """
    alphas = np.asarray(alphas, dtype=np.float64)
    if alphas.ndim != 2 or not len(alphas) or not np.isfinite(alphas).all() or (alphas < 1).any():
        raise ValueError("expected [k, K] Dirichlet parameters >= 1")
    k_classes = alphas.shape[1]
    s = alphas.sum(axis=1, keepdims=True)
    beliefs, vacuities = (alphas - 1) / s, (k_classes / s)[:, 0]
    b, u = beliefs[0], vacuities[0]
    for b2, u2 in zip(beliefs[1:], vacuities[1:]):
        conflict = b.sum() * b2.sum() - (b * b2).sum()
        scale = max(1.0 - conflict, 1e-12)
        b, u = (b * b2 + b * u2 + b2 * u) / scale, u * u2 / scale
    total = k_classes / u
    return b * total + 1.0, float(u)


class EvidentialFuser:
    """Fuse per-view Dirichlets from an evidential head with the reduced Dempster rule.

    ``alpha_source(rows, view_ids, features)`` returns [k, 6] Dirichlet parameters (e.g. ``EDLHead`` on the
    observed views' embeddings). The fused posterior is the Dirichlet mean; the fused vacuity is reported
    as ``uncertainty["vacuity"]``. Unlike the other fusers, k = 1 returns the head's Dirichlet mean, not the
    calibrated row.
    """

    def __init__(self, alpha_source, name: str = "evidential") -> None:
        self.alpha_source, self.name = alpha_source, name

    def fuse(self, probs, view_ids, features=None) -> EvidenceState:
        rows, view_ids = _rows(probs, view_ids)
        alphas = np.asarray(self.alpha_source(rows, view_ids, features), dtype=np.float64)
        if alphas.shape != rows.shape:
            raise ValueError("alpha_source must return one Dirichlet per observed view")
        alpha, u = combine_dirichlets(alphas)
        belief_mass = 1.0 - rows.shape[1] / alphas.sum(axis=1)
        weights = _normalize(belief_mass) if belief_mass.sum() > 0 else np.full(len(rows), 1.0 / len(rows))
        return evidence_state(rows, view_ids, weights, alpha / alpha.sum(), vacuity=u)


def make_fuser(name: str, **params) -> Fuser:
    """Fusers selectable by name from a config: mean, geo, conf_lin(beta), conf_log(beta)."""
    if name == "mean":
        return MeanFuser(**params)
    if name == "geo":
        return GeoFuser(**params)
    if name == "conf_lin":
        return ConfidenceFuser(pool="linear", **params)
    if name == "conf_log":
        return ConfidenceFuser(pool="log", **params)
    raise ValueError(f"unknown fuser {name!r}; reliability and oracle fusers are built directly")
