"""R1 method construction, sequence fusion and uncertainty scores shared by the pipeline stages.

A *method spec* is a JSON-safe dict such as ``{"method": "conf_lin", "beta": 2.0}`` or
``{"method": "quality_all", "gamma": 1.0, "pool": "linear"}``; ``build`` turns it into a fuser plus the
per-view feature source it reads (``None``, the reliability ``extra`` columns or the embeddings).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np

from policy import r1_fusion as f
from simulation.camera_views import VIEW_IDS
from vision import reliability as rel

FIXED_ORDER = tuple(VIEW_IDS.index(v) for v in ("FRONT", "CLOSER", "TOP", "BACK"))
QUALITY_METHODS = dict(quality_prob="prob", quality_img="img", quality_all="all")
SOFTMAX_SCORES = ("entropy", "msp", "margin", "gini")
NON_SOFTMAX_SCORES = ("energy", "mutual_information", "disagreement", "mahalanobis", "knn", "vacuity")
ALL_VIEW_SUBSETS = tuple((0,) + c for k in (4, 5) for c in itertools.combinations(range(1, 6), k))


@dataclass
class Models:
    """Fitted components the fusers and scores need (any may be missing)."""

    reliability: dict          # group -> ReliabilityModel
    edl: dict                  # anneal_epochs -> EDLHead
    mahalanobis: object = None
    knn: object = None


@dataclass
class Built:
    name: str
    fuser: object
    features: str | None       # None, "extra" or "embeddings"
    spec: dict


def build(spec: dict, models: Models, *, label=None) -> Built:
    method = spec["method"]
    if method in ("mean", "geo"):
        return Built(method, f.make_fuser(method), None, spec)
    if method in ("conf_lin", "conf_log"):
        return Built(method, f.make_fuser(method, beta=float(spec["beta"])), None, spec)
    if method in QUALITY_METHODS:
        model = models.reliability.get(QUALITY_METHODS[method])
        if model is None:
            raise ValueError(f"{method} needs a fitted {QUALITY_METHODS[method]} reliability model")
        fuser = f.ReliabilityFuser(method, model, gamma=float(spec["gamma"]), pool=spec["pool"])
        return Built(method, fuser, "extra", spec)
    if method == "evidential":
        head = models.edl.get(int(spec["anneal_epochs"]))
        if head is None:
            raise ValueError("evidential needs a fitted EDL head")
        return Built(method, f.EvidentialFuser(head), "embeddings", spec)
    if method == "oracle_weight":
        if label is None:
            raise ValueError("oracle_weight needs the label")
        return Built(method, f.OracleWeightFuser(label), None, spec)
    raise ValueError(f"unknown method {method}")


def extra_for(models: Models, method: str, data):
    """The extra columns a quality method's reliability model expects for this dataset."""
    model = models.reliability[QUALITY_METHODS[method]]
    return data.extra(energy=model.spec.energy, quality=bool(model.spec.quality))


def fuse_scene(built: Built, data, scene: int, views, extra=None):
    views = tuple(int(v) for v in views)
    rows = data.probabilities[scene, list(views)]
    if built.features == "extra":
        features = extra[scene, list(views)]
    elif built.features == "embeddings":
        features = data.embeddings[scene, list(views)]
    else:
        features = None
    return built.fuser.fuse(rows, views, features)


def fuse_all(spec: dict, models: Models, data, sequences) -> list:
    """EvidenceState per scene; ``sequences`` is one view tuple for all scenes or a list (one per scene)."""
    per_scene = isinstance(sequences, list)
    extra = extra_for(models, spec["method"], data) if spec["method"] in QUALITY_METHODS else None
    built = None if spec["method"] == "oracle_weight" else build(spec, models)
    labels = data.labels
    out = []
    for scene in range(len(data.groups)):
        b = build(spec, models, label=int(labels[scene])) if built is None else built
        out.append(fuse_scene(b, data, scene, sequences[scene] if per_scene else sequences, extra))
    return out


def per_scene_metrics(states, labels) -> dict[str, np.ndarray]:
    """correct, nll, brier per scene from fused posteriors."""
    fused = np.stack([state.fused_probs for state in states])
    y = np.asarray(labels)
    picked = np.clip(fused[np.arange(len(y)), y], 1e-12, 1.0)
    target = np.eye(fused.shape[1])[y]
    return dict(correct=(fused.argmax(axis=1) == y).astype(float), nll=-np.log(picked),
                brier=((fused - target) ** 2).sum(axis=1), confidence=fused.max(axis=1), probs=fused)


def label_free_flags(data, scene_views) -> dict[str, np.ndarray]:
    """H2 subsets per scene: conflict (argmaxes differ) and uneven quality (MSP range >= 0.4), k >= 2."""
    conflict, uneven = [], []
    for scene, views in enumerate(scene_views):
        rows = data.probabilities[scene, list(views)]
        arg, msp = rows.argmax(axis=1), rows.max(axis=1)
        conflict.append(len(views) > 1 and bool((arg != arg[0]).any()))
        uneven.append(len(views) > 1 and float(msp.max() - msp.min()) >= 0.4)
    return dict(conflict=np.asarray(conflict), uneven=np.asarray(uneven))


# ---------------------------------------------------------------- uncertainty scores
def single_view_scores(data, models: Models, *, raw: bool = False) -> dict[str, np.ndarray]:
    """Score [G, 6] per single view (larger = more uncertain)."""
    p = data.raw_probabilities if raw else data.probabilities
    scores = {name: getattr(rel, name)(p) for name in SOFTMAX_SCORES}
    if not raw:
        scores["energy"] = data.energy
        if models.mahalanobis is not None:
            scores["mahalanobis"] = models.mahalanobis.score(data.embeddings)
        if models.knn is not None:
            scores["knn"] = models.knn.score(data.embeddings)
    return scores


def fused_scores(data, views, models: Models, single: dict, *, raw: bool = False, edl_head=None) -> tuple:
    """Scores [G] of the mean-fused posterior of ``views`` and that posterior's correctness."""
    views = list(views)
    p = (data.raw_probabilities if raw else data.probabilities)[:, views]
    fused = p.mean(axis=1)
    correct = fused.argmax(axis=1) == data.labels
    scores = {name: getattr(rel, name)(fused) for name in SOFTMAX_SCORES}
    if not raw:
        if len(views) > 1:
            scores["mutual_information"] = rel.mutual_information(p)
            scores["disagreement"] = rel.disagreement(p, fused)
        for name in ("energy", "mahalanobis", "knn"):
            if name in single:
                scores[name] = single[name][:, views].mean(axis=1)
        if edl_head is not None:
            scores["vacuity"] = np.asarray([f.combine_dirichlets(edl_head.alpha(data.embeddings[g, views]))[1]
                                            for g in range(len(data.groups))])
    return scores, correct, fused


def object_bootstrap_diff(values, objects, *, resamples: int, seed: int) -> dict:
    """Mean of per-scene values and a percentile 95% interval over objects resampled with replacement."""
    values, objects = np.asarray(values, dtype=np.float64), np.asarray(objects)
    names, index = np.unique(objects, return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(names), (resamples, len(names)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(estimate=float(values.mean()), low=float(np.percentile(estimates, 2.5)),
                high=float(np.percentile(estimates, 97.5)), objects=int(len(names)), resamples=resamples, seed=seed)


def object_bootstrap_statistic(objects, statistic, *, resamples: int, seed: int) -> dict:
    """Interval of ``statistic(row_indices)`` over objects resampled with replacement (rows grouped by object)."""
    objects = np.asarray(objects)
    names = np.unique(objects)
    rows_of = [np.flatnonzero(objects == name) for name in names]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        drawn = rng.integers(0, len(names), len(names))
        estimates.append(statistic(np.concatenate([rows_of[i] for i in drawn])))
    estimates = np.asarray(estimates, dtype=np.float64)
    estimates = estimates[np.isfinite(estimates)]
    return dict(estimate=float(statistic(np.arange(len(objects)))),
                low=float(np.percentile(estimates, 2.5)) if len(estimates) else float("nan"),
                high=float(np.percentile(estimates, 97.5)) if len(estimates) else float("nan"),
                objects=int(len(names)), resamples=resamples, seed=seed)
