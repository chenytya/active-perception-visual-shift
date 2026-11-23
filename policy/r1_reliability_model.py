"""Per-view reliability model for quality-aware fusion (docs/r1_fusion.md, "Reliability model").

Predicts P(view i alone is right) from label-free per-view features and serves it to
``policy.r1_fusion.ReliabilityFuser``. Trained only on strict out-of-fold Normal train rows.

Feature groups
    prob   entropy, MSP, margin, [energy], JS divergence to the other observed views, k = 1 flag,
           view one-hot (6)
    img    the cached image-quality features (vision.quality_features)

Per-view extra columns travel with the bank as an ``extra [G, 6, E]`` array: energy first (when
used), then the quality features. ``OfflineEpisode(..., features=extra)`` hands the observed rows of
that array to the scorer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

from evaluation.view_ceilings import SUBSETS
from vision import reliability as rel

PROB_BASE = ("entropy", "msp", "margin")
CONTEXT = ("js_to_others", "single_view")
VIEW_ONEHOT = tuple(f"view_{i}" for i in range(6))
GROUPS = ("prob", "img", "all")


# ---------------------------------------------------------------- logits and energy
def head_logits(embeddings, weight, bias) -> np.ndarray:
    e = np.asarray(embeddings, dtype=np.float64)
    return e @ np.asarray(weight, dtype=np.float64).T + np.asarray(bias, dtype=np.float64)


def energy_table(bank, production_head, fold_heads=None) -> np.ndarray:
    """Energy [G, 6] of every bank view from the head that produced its stored probabilities.

    ``production_head`` and each ``fold_heads[k]`` are ``(weight, bias, temperature)``. Rows marked with a
    strict out-of-fold prediction use their fold's head, the rest the production head.
    """
    fold_heads = fold_heads or {}
    out = np.zeros(np.shape(bank.probabilities)[:2])
    for g, group in enumerate(bank.groups):
        fold = (group.get("oof") or {}).get("outer_fold")
        if fold is not None and fold not in fold_heads:
            raise ValueError(f"no head for outer fold {fold}")
        weight, bias, temperature = fold_heads[fold] if fold is not None else production_head
        out[g] = rel.energy(head_logits(bank.embeddings[g], weight, bias), temperature)
    return out


def extra_table(energy=None, quality=None, groups: int | None = None) -> np.ndarray:
    """Per-view extra columns [G, 6, E]: energy (if given), then quality features (if given)."""
    parts = []
    if energy is not None:
        parts.append(np.asarray(energy, dtype=np.float64)[..., None])
    if quality is not None:
        parts.append(np.asarray(quality, dtype=np.float64))
    if not parts:
        if groups is None:
            raise ValueError("give energy, quality or the number of groups")
        return np.zeros((groups, 6, 0))
    if len({p.shape[:2] for p in parts}) != 1:
        raise ValueError("energy and quality must share [G, 6]")
    return np.concatenate(parts, axis=-1)


# ---------------------------------------------------------------- features
@dataclass(frozen=True)
class FeatureSpec:
    group: str                   # prob, img or all
    energy: bool = False         # extra column 0 is energy
    quality: tuple = ()          # names of the quality columns that follow

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"group must be one of {GROUPS}")
        if self.group in ("img", "all") and not self.quality:
            raise ValueError(f"{self.group} features need quality columns")

    @property
    def names(self) -> tuple:
        prob = PROB_BASE + (("energy",) if self.energy else ()) + CONTEXT + VIEW_ONEHOT
        return {"prob": prob, "img": tuple(self.quality), "all": prob + tuple(self.quality)}[self.group]

    @property
    def extra_width(self) -> int:
        return int(self.energy) + len(self.quality)


def _js_to_others(rows: np.ndarray) -> np.ndarray:
    """[..., k, C] -> [..., k] JS divergence of each view to the mean of the others (0 when k = 1)."""
    k = rows.shape[-2]
    if k == 1:
        return np.zeros(rows.shape[:-1])
    others = (rows.sum(axis=-2, keepdims=True) - rows) / (k - 1)
    middle = 0.5 * (rows + others)
    return np.maximum(rel.entropy(middle) - 0.5 * (rel.entropy(rows) + rel.entropy(others)), 0.0)


def view_features(rows, view_ids, extra, spec: FeatureSpec) -> np.ndarray:
    """Features [..., k, F] of the observed views: rows [..., k, 6], view ids [k], extra [..., k, E]."""
    rows = np.asarray(rows, dtype=np.float64)
    extra = np.zeros(rows.shape[:-1] + (0,)) if extra is None else np.asarray(extra, dtype=np.float64)
    if extra.shape[:-1] != rows.shape[:-1] or extra.shape[-1] < spec.extra_width:
        raise ValueError("extra columns do not match the rows or the feature spec")
    columns = []
    if spec.group in ("prob", "all"):
        columns += [rel.entropy(rows)[..., None], rel.msp(rows)[..., None], rel.margin(rows)[..., None]]
        if spec.energy:
            columns.append(extra[..., :1])
        k = rows.shape[-2]
        columns += [_js_to_others(rows)[..., None], np.full(rows.shape[:-1] + (1,), float(k == 1))]
        onehot = np.zeros(rows.shape[:-1] + (6,))
        onehot[..., np.arange(k), list(view_ids)] = 1.0
        columns.append(onehot)
    if spec.group in ("img", "all"):
        start = int(spec.energy)
        columns.append(extra[..., start:start + len(spec.quality)])
    return np.concatenate(columns, axis=-1)


def training_rows(probabilities, labels, objects, folds, extra, spec: FeatureSpec, subsets=SUBSETS) -> dict:
    """One row per (scene, FRONT-first subset, view in subset): features, label, object, fold."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels)
    extra = np.zeros(p.shape[:2] + (0,)) if extra is None else np.asarray(extra, dtype=np.float64)
    X, Y, O, F = [], [], [], []
    for subset in subsets:
        rows = p[:, list(subset)]
        X.append(view_features(rows, subset, extra[:, list(subset)], spec).reshape(-1, len(spec.names)))
        Y.append((rows.argmax(axis=-1) == y[:, None]).reshape(-1))
        O.append(np.repeat(np.asarray(objects), len(subset)))
        F.append(np.repeat(np.asarray(folds), len(subset)))
    return dict(X=np.concatenate(X), y=np.concatenate(Y).astype(float), objects=np.concatenate(O),
                folds=np.concatenate(F))


# ---------------------------------------------------------------- logistic regression
class LogisticModel:
    """L2-regularized logistic regression on standardized features, fitted by Newton's method.

    The intercept is not penalized; constant features get unit scale and zero effect.
    """

    def __init__(self, l2: float = 0.01) -> None:
        if not math.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        self.l2 = float(l2)
        self.mean = self.scale = self.coef = None
        self.intercept = 0.0

    def fit(self, X, y, *, iterations: int = 50, tolerance: float = 1e-9) -> "LogisticModel":
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.shape != (len(X),) or not len(X) or not np.isfinite(X).all():
            raise ValueError("expected finite [N, F] features and N labels")
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mean) / self.scale])
        w = np.zeros(Z.shape[1])
        penalty = np.full(Z.shape[1], self.l2 * len(X))
        penalty[0] = 0.0
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -35, 35)))
            gradient = Z.T @ (p - y) + penalty * w
            hessian = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(penalty) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(hessian, gradient)
            w -= step
            if np.abs(step).max() < tolerance:
                break
        self.intercept, self.coef = float(w[0]), w[1:]
        return self

    def decision(self, X) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("fit the model first")
        return self.intercept + ((np.asarray(X, dtype=np.float64) - self.mean) / self.scale) @ self.coef

    def predict_proba(self, X) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.decision(X), -35, 35)))

    def to_dict(self) -> dict:
        return dict(l2=self.l2, intercept=self.intercept, coef=self.coef.tolist(), mean=self.mean.tolist(),
                    scale=self.scale.tolist())

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticModel":
        model = cls(data["l2"])
        model.intercept = float(data["intercept"])
        model.coef, model.mean, model.scale = (np.asarray(data[k], dtype=np.float64) for k in ("coef", "mean", "scale"))
        return model


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def cross_validate(X, y, folds, l2_grid) -> list[dict]:
    """Grouped CV over the given folds (objects never straddle folds): mean held-out log loss and AUROC."""
    folds = np.asarray(folds)
    table = []
    for l2 in l2_grid:
        losses, aurocs = [], []
        for fold in np.unique(folds):
            test = folds == fold
            model = LogisticModel(l2).fit(X[~test], y[~test])
            p = model.predict_proba(X[test])
            losses.append(log_loss(p, y[test]))
            aurocs.append(rel.error_auroc(1 - p, y[test].astype(bool)))
        table.append(dict(l2=float(l2), cv_log_loss=float(np.mean(losses)), cv_auroc=float(np.nanmean(aurocs)),
                          folds=int(len(losses))))
    return table


def choose_l2(table: list[dict]) -> float:
    """Lowest CV log loss; ties within 1e-6 go to the stronger penalty."""
    best = min(row["cv_log_loss"] for row in table)
    return max(row["l2"] for row in table if row["cv_log_loss"] <= best + 1e-6)


# ---------------------------------------------------------------- frozen scorer
@dataclass
class ReliabilityModel:
    """A frozen reliability model: the feature spec, the fitted logistic model and its CV record."""

    spec: FeatureSpec
    model: LogisticModel
    cv: list
    training_rows: int

    def __call__(self, rows, view_ids, features) -> np.ndarray:
        """Scorer for ReliabilityFuser: P(view right) for the observed views, clipped to [1e-6, 1]."""
        X = view_features(rows, view_ids, features, self.spec)
        return np.clip(self.model.predict_proba(X), 1e-6, 1.0)

    def to_dict(self) -> dict:
        spec = asdict(self.spec)
        spec["quality"] = list(spec["quality"])
        return dict(spec=spec, feature_names=list(self.spec.names), model=self.model.to_dict(), cv=self.cv,
                    training_rows=self.training_rows,
                    coefficients=dict(zip(self.spec.names, self.model.coef.tolist())))

    @classmethod
    def from_dict(cls, data: dict) -> "ReliabilityModel":
        spec = data["spec"]
        return cls(FeatureSpec(spec["group"], spec["energy"], tuple(spec["quality"])),
                   LogisticModel.from_dict(data["model"]), data["cv"], data["training_rows"])

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def fit_reliability(probabilities, labels, objects, folds, extra, spec: FeatureSpec, l2_grid) -> ReliabilityModel:
    """Grouped-CV choice of L2, then one fit on every training row."""
    data = training_rows(probabilities, labels, objects, folds, extra, spec)
    if len(np.unique(data["folds"])) < 2:
        raise ValueError("cross-validation needs at least two folds")
    table = cross_validate(data["X"], data["y"], data["folds"], l2_grid)
    l2 = choose_l2(table)
    for row in table:
        row["chosen"] = row["l2"] == l2
    return ReliabilityModel(spec, LogisticModel(l2).fit(data["X"], data["y"]), table, int(len(data["y"])))
