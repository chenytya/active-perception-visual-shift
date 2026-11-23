"""R1 Step 2 headroom diagnostic: how much could any change of fusion gain? (docs/r1_implementation_plan.md)

Privileged and diagnostic only: it reads labels, never selects anything, and runs on Normal data
outside the evaluation set (policy_val with production features, strict OOF train). For every view
subset that starts with FRONT and has at most four views (the 26 ``view_ceilings.SUBSETS``):

    mean / geo        accuracy of the two v3 fusion rules
    any_correct       at least one observed view is right on its own. Weighting only the correct views
                      (the privileged ``oracle_weight`` fuser) is right exactly on these scenes, so it is
                      the oracle-weight accuracy as well
    grid_linear/log   some nonnegative weighting on a simplex grid (step 0.1, plus equal weights) makes
                      the linear / log pool right: a lower bound on the best weighted-fusion accuracy.
                      It can exceed any_correct (wrong views can pool into a right answer)
    conflict          the observed views' argmaxes are not all equal (k >= 2)
    uneven            max minus min of per-view MSP >= 0.4 (k >= 2)

The gap any_correct - mean on policy_val, averaged over k = 2..4, drives the pre-registered decision.
"""
from __future__ import annotations

import itertools

import numpy as np

from evaluation.view_ceilings import SUBSETS
from simulation.camera_views import VIEW_IDS

UNEVEN_MSP_GAP = 0.4
PROCEED_GAP = 0.03          # >= 3 points: accuracy stays the lead metric
PIVOT_GAP = 0.02            # < 2 points: lead with probability reliability
# Prefixes of the fixed sequence FRONT -> CLOSER -> TOP -> BACK, as sorted index tuples like SUBSETS.
FIXED_PREFIXES = tuple(tuple(sorted(VIEW_IDS.index(v) for v in ("FRONT", "CLOSER", "TOP", "BACK")[:k]))
                       for k in range(1, 5))
OUTCOMES = ("mean", "geo", "any_correct", "grid_linear", "grid_log", "conflict", "uneven")


def weight_grid(k: int, step: float = 0.1) -> np.ndarray:
    """All k-part weight vectors on a simplex grid with the given step, plus equal weights."""
    n = int(round(1 / step))
    if k < 1 or not np.isclose(n * step, 1.0):
        raise ValueError("k must be positive and 1/step an integer")
    points = [np.diff([0, *cuts, n]) / n for cuts in itertools.combinations_with_replacement(range(n + 1), k - 1)]
    return np.unique(np.vstack(points + [np.full(k, 1.0 / k)]), axis=0)


def subset_outcomes(probabilities, labels, *, subsets=SUBSETS, grid_step: float = 0.1) -> dict[str, np.ndarray]:
    """Boolean [G, S] arrays, one per outcome in ``OUTCOMES``, for scenes [G,6,6] and labels [G]."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 3 or p.shape[1:] != (6, 6) or y.shape != (len(p),) or not len(p):
        raise ValueError("expected [G,6,6] probabilities and G labels")
    if not np.isfinite(p).all():
        raise ValueError("probabilities must be finite")
    out = {name: np.zeros((len(p), len(subsets)), dtype=bool) for name in OUTCOMES}
    log_p = np.log(np.clip(p, 1e-12, 1.0))
    for s, subset in enumerate(subsets):
        rows, logs = p[:, list(subset)], log_p[:, list(subset)]
        argmax = rows.argmax(axis=-1)
        right = argmax == y[:, None]
        out["mean"][:, s] = rows.mean(axis=1).argmax(axis=-1) == y
        out["geo"][:, s] = logs.mean(axis=1).argmax(axis=-1) == y
        out["any_correct"][:, s] = right.any(axis=1)
        grid = weight_grid(len(subset), grid_step)
        out["grid_linear"][:, s] = (np.einsum("mk,gkc->gmc", grid, rows).argmax(axis=-1) == y[:, None]).any(axis=1)
        out["grid_log"][:, s] = (np.einsum("mk,gkc->gmc", grid, logs).argmax(axis=-1) == y[:, None]).any(axis=1)
        if len(subset) > 1:
            out["conflict"][:, s] = (argmax != argmax[:, :1]).any(axis=1)
            msp = rows.max(axis=-1)
            out["uneven"][:, s] = msp.max(axis=1) - msp.min(axis=1) >= UNEVEN_MSP_GAP
    return out


def _share(values, mask=None) -> float:
    values = values if mask is None else values[mask]
    return float(values.mean()) if values.size else float("nan")


def _row(outcomes, columns, label: dict) -> dict:
    o = {name: array[:, columns] for name, array in outcomes.items()}
    conflict = o["conflict"]
    row = dict(label, scenes=int(o["mean"].shape[0]), subsets=len(columns),
               mean_accuracy=_share(o["mean"]), geo_accuracy=_share(o["geo"]),
               any_correct=_share(o["any_correct"]), grid_linear=_share(o["grid_linear"]),
               grid_log=_share(o["grid_log"]))
    row.update(gap_any_vs_mean=row["any_correct"] - row["mean_accuracy"],
               gap_grid_vs_mean=row["grid_linear"] - row["mean_accuracy"],
               conflict_share=_share(conflict), uneven_share=_share(o["uneven"]),
               mean_accuracy_conflict=_share(o["mean"], conflict), any_correct_conflict=_share(o["any_correct"], conflict),
               mean_accuracy_agree=_share(o["mean"], ~conflict))
    return row


def summarize(outcomes, *, dataset: str, subsets=SUBSETS) -> tuple[list[dict], list[dict]]:
    """Rows aggregated by k (1..4, and 2-4 pooled) and one row per subset."""
    by_k = []
    for k in (1, 2, 3, 4):
        columns = [s for s, subset in enumerate(subsets) if len(subset) == k]
        by_k.append(_row(outcomes, columns, dict(dataset=dataset, k=str(k))))
    by_k.append(_row(outcomes, [s for s, subset in enumerate(subsets) if len(subset) > 1], dict(dataset=dataset, k="2-4")))
    per_subset = [_row(outcomes, [s], dict(dataset=dataset, k=str(len(subset)),
                                           views="+".join(VIEW_IDS[v] for v in subset),
                                           fixed_sequence_prefix=subset in FIXED_PREFIXES))
                  for s, subset in enumerate(subsets)]
    return by_k, per_subset


def object_bootstrap(values, objects, *, resamples: int = 2000, seed: int = 0) -> dict:
    """Percentile 95% interval of a per-scene mean, resampling objects with replacement."""
    values = np.asarray(values, dtype=np.float64)
    objects = np.asarray(objects)
    if values.shape != objects.shape or not len(values):
        raise ValueError("values and objects must align")
    names, index = np.unique(objects, return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(names), (resamples, len(names)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(estimate=float(values.mean()), low=float(np.percentile(estimates, 2.5)),
                high=float(np.percentile(estimates, 97.5)), objects=int(len(names)), resamples=resamples, seed=seed)


def headroom_decision(gap: float) -> str:
    """Pre-registered rule of plan Step 2 on the policy_val gap any_correct - mean (k = 2..4)."""
    if gap >= PROCEED_GAP:
        return "accuracy_lead"
    if gap < PIVOT_GAP:
        return "reliability_lead"
    return "borderline"


def multi_view_gap(outcomes, *, subsets=SUBSETS) -> np.ndarray:
    """Per-scene any_correct - mean, averaged over the k = 2..4 subsets: [G]."""
    columns = [s for s, subset in enumerate(subsets) if len(subset) > 1]
    return (outcomes["any_correct"][:, columns].astype(float) - outcomes["mean"][:, columns]).mean(axis=1)
