"""R1 Step 1 sanity gate on the frozen methodology-v3 artifacts (docs/r1_implementation_plan.md).

Four checks, all read-only and never touching the final test:

1. Logit recovery: ``softmax(fc(embedding) / T)`` from a checkpoint's classifier and a bank's stored
   embeddings reproduces the bank's calibrated probabilities. If it holds, logits (energy score,
   EDL heads) can be computed offline from the banks without images. The production head is checked on
   the production bank's non-train rows only: its train rows hold v3's out-of-fold probabilities, which
   no production head reproduces and R1 never reads (R1's train rows come from the strict bank, whose
   rows are checked against their fold heads).
2. Frozen backbone: the production and fold recognizers share every non-``fc`` tensor, and the
   strict bank's training embeddings equal the production bank's. If it holds, any new head can be
   trained on cached embeddings.
3. Fixed-sequence reproduction: replaying ``FixedSequencePolicy`` under the frozen protocol
   reproduces the recorded benchmark episodes one by one and the published per-condition table.
4. Re-fusion: for every recorded benchmark episode of every method, mean-fusing the bank rows of the
   visited views reproduces the recorded final posterior. This licenses the E4 level-1
   "decision-level swap" (re-fusing recorded view sequences under a new rule).
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from policy.offline import FixedSequencePolicy, OfflineEpisode, ShiftProtocol, fuse_probabilities, run_episode
from simulation.camera_views import VIEW_IDS
from vision.dataset import FINAL_TEST_SPLIT

FC_WEIGHT, FC_BIAS = "backbone.fc.weight", "backbone.fc.bias"


# ---------------------------------------------------------------- 1. logit recovery
def recover_logits(embeddings, weight, bias) -> np.ndarray:
    """Classifier logits [..., 6] from pooled 512-d embeddings [..., 512] (float64)."""
    e = np.asarray(embeddings, dtype=np.float64)
    return e @ np.asarray(weight, dtype=np.float64).T + np.asarray(bias, dtype=np.float64)


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def production_recovery_rows(groups) -> np.ndarray:
    """Production-bank rows whose probabilities come from the production head (every non-train group)."""
    rows = np.array([i for i, g in enumerate(groups) if g["split"] != "train"], dtype=np.int64)
    if not len(rows):
        raise ValueError("production bank has no non-train groups to check")
    return rows


def check_logit_recovery(probabilities, embeddings, weight, bias, temperature, *, atol: float) -> dict:
    """Compare stored calibrated rows [n,6,6] with softmax(fc(e)/T) from embeddings [n,6,512]."""
    stored = np.asarray(probabilities, dtype=np.float64)
    if not len(stored):
        raise ValueError("logit recovery needs at least one group")
    recovered = softmax(recover_logits(embeddings, weight, bias), temperature)
    diff = np.abs(recovered - stored)
    return dict(groups=int(stored.shape[0]), rows=int(stored.shape[0] * stored.shape[1]),
                temperature=float(temperature), max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
                argmax_agreement=float((recovered.argmax(-1) == stored.argmax(-1)).mean()),
                atol=atol, passed=bool(diff.max() <= atol))


# ---------------------------------------------------------------- 2. frozen backbone
def load_checkpoint_state(path) -> dict:
    """The ``model_state`` of a recognizer checkpoint as float64 NumPy arrays (restricted loader)."""
    import torch

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or FC_WEIGHT not in state or FC_BIAS not in state:
        raise ValueError(f"{path}: not a six-class recognizer checkpoint")
    return {name: tensor.detach().cpu().double().numpy() for name, tensor in state.items()}


def compare_backbones(reference: dict, other: dict) -> dict:
    """Max |difference| over every non-classifier tensor (weights and BN buffers)."""
    names = sorted(name for name in reference if not name.startswith("backbone.fc."))
    if set(names) != {name for name in other if not name.startswith("backbone.fc.")}:
        raise ValueError("checkpoints have different backbone tensors")
    differing, worst = [], 0.0
    for name in names:
        a, b = reference[name], other[name]
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch for {name}")
        gap = float(np.abs(a - b).max()) if a.size else 0.0
        worst = max(worst, gap)
        if gap > 0:
            differing.append(dict(tensor=name, max_abs_diff=gap))
    differing.sort(key=lambda row: -row["max_abs_diff"])
    return dict(tensors=len(names), identical=not differing, max_abs_diff=worst,
                differing_tensors=len(differing), largest_differences=differing[:10])


def compare_embeddings(reference_bank, other_bank, *, split: str = "train", atol: float) -> dict:
    """Max |difference| between the two banks' embeddings of the same groups (matched by group_id)."""
    index = {g["group_id"]: i for i, g in enumerate(reference_bank.groups) if g["split"] == split}
    pairs = [(index[g["group_id"]], j) for j, g in enumerate(other_bank.groups)
             if g["split"] == split and g["group_id"] in index]
    if not pairs or len(pairs) != len(index):
        raise ValueError(f"banks do not hold the same {split} groups")
    a = np.asarray(reference_bank.embeddings, dtype=np.float64)[[i for i, _ in pairs]]
    b = np.asarray(other_bank.embeddings, dtype=np.float64)[[j for _, j in pairs]]
    diff = np.abs(a - b)
    return dict(split=split, groups=len(pairs), max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
                atol=atol, passed=bool(diff.max() <= atol))


# ---------------------------------------------------------------- 3. fixed-sequence reproduction
def protocol_from_selection(selection: dict) -> ShiftProtocol:
    """The frozen benchmark protocol recorded in ``protocol/selection.json``."""
    return ShiftProtocol(**selection["protocol"])


def replay_fixed_sequence(bank, protocol) -> list[dict]:
    """Replay the scene-independent fixed order on every group of an already split-filtered bank."""
    policy = FixedSequencePolicy()
    return [run_episode(OfflineEpisode(bank, index, protocol), policy) for index in range(len(bank.groups))]


def summarize(records, cost_weight: float) -> dict:
    """Per-condition accuracy, views, normalized cost and utility."""
    by_condition = defaultdict(list)
    for record in records:
        by_condition[record["condition"]].append(record)
    out = {}
    for condition, rows in sorted(by_condition.items()):
        accuracy = float(np.mean([r["prediction"] == r["class_index"] for r in rows]))
        cost = float(np.mean([r["total_cost_normalized"] for r in rows]))
        out[condition] = dict(scenes=len(rows), accuracy=accuracy, views=float(np.mean([r["num_views"] for r in rows])),
                              cost=cost, utility=accuracy - cost_weight * cost)
    return out


def compare_to_published(summary: dict, expected: dict) -> dict:
    """Published tables round accuracy to 0.01 pt, views and cost to 0.01, utility to 1e-4."""
    tolerance = dict(accuracy=5e-5, views=5e-3, cost=5e-3, utility=5e-5)
    rows, passed = [], True
    for condition, target in expected.items():
        got = summary.get(condition)
        for field, value in target.items():
            ok = got is not None and abs(got[field] - value) <= tolerance[field] + 1e-12
            passed &= ok
            rows.append(dict(condition=condition, field=field, expected=value,
                             observed=None if got is None else got[field], passed=bool(ok)))
    return dict(passed=bool(passed), rows=rows)


def compare_to_benchmark(replayed, recorded, *, atol: float, cost_atol: float = 1e-6) -> dict:
    """Episode-by-episode comparison of replayed and recorded fixed-sequence episodes (key: group_id).

    ``cost_atol`` absorbs floating-point differences across platforms: replaying the Windows-recorded
    episodes on macOS arm64 (NumPy 2.5) gave cost gaps of about 1.2e-7 on a normalized cost of order 1,
    while the same replay on the recording machine matched exactly.
    """
    by_group = {r["group_id"]: r for r in recorded}
    if len(by_group) != len(recorded):
        raise ValueError("recorded episodes repeat a group")
    mismatches, worst, worst_cost = [], 0.0, 0.0
    for record in replayed:
        other = by_group.get(record["group_id"])
        if other is None:
            mismatches.append(dict(group_id=record["group_id"], reason="missing from benchmark"))
            continue
        views = [step["view_id"] for step in record["trace"]]
        other_views = [step["view_id"] for step in other["trace"]]
        gap = max(float(np.abs(np.subtract(a["probabilities"], b["probabilities"])).max())
                  for a, b in zip(record["trace"], other["trace"])) if views == other_views else float("inf")
        worst = max(worst, gap)
        reasons = [field for field in ("prediction", "num_views", "termination_reason") if record[field] != other[field]]
        if views != other_views:
            reasons.append("views")
        cost_gap = abs(record["total_cost_normalized"] - other["total_cost_normalized"])
        worst_cost = max(worst_cost, cost_gap)
        if cost_gap > cost_atol:
            reasons.append("cost")
        if gap > atol:
            reasons.append("probabilities")
        if reasons:
            mismatches.append(dict(group_id=record["group_id"], reason=",".join(reasons)))
    missing = set(by_group) - {r["group_id"] for r in replayed}
    return dict(replayed=len(replayed), recorded=len(recorded), unmatched_recorded=len(missing),
                mismatches=len(mismatches), first_mismatches=mismatches[:10], max_prob_diff=worst,
                max_cost_diff=worst_cost, atol=atol, cost_atol=cost_atol, passed=not mismatches and not missing)


# ---------------------------------------------------------------- 4. re-fusion of recorded episodes
def check_refusion(bank, records, *, rule: str = "mean", atol: float) -> dict:
    """Re-fuse the bank rows of each recorded episode's visited views and compare with its final posterior."""
    index = {g["group_id"]: i for i, g in enumerate(bank.groups)}
    per_method = defaultdict(lambda: dict(episodes=0, prediction_mismatches=0, max_abs_diff=0.0))
    for record in records:
        row = index.get(record["group_id"])
        if row is None:
            raise ValueError(f"episode group {record['group_id']} is not in the bank")
        visited = [VIEW_IDS.index(step["view_id"]) for step in record["trace"]]
        fused = fuse_probabilities(bank.probabilities[row, visited], rule)
        stored = np.asarray(record["trace"][-1]["probabilities"], dtype=np.float64)
        stats = per_method[f"{record['method']}:{record['policy_seed']}"]
        stats["episodes"] += 1
        stats["max_abs_diff"] = max(stats["max_abs_diff"], float(np.abs(fused - stored).max()))
        stats["prediction_mismatches"] += int(int(fused.argmax()) != int(record["prediction"]))
    worst = max((s["max_abs_diff"] for s in per_method.values()), default=0.0)
    mismatched = sum(s["prediction_mismatches"] for s in per_method.values())
    return dict(rule=rule, methods=dict(sorted(per_method.items())), episodes=len(records), max_abs_diff=worst,
                prediction_mismatches=mismatched, atol=atol, passed=bool(worst <= atol and not mismatched))


# ---------------------------------------------------------------- guards and IO
def assert_no_final_test(bank, name: str) -> None:
    if any(g["split"] == FINAL_TEST_SPLIT for g in bank.groups):
        raise RuntimeError(f"{name} holds final-test groups; R1 never loads the final test")


def read_episodes(path, *, methods=None) -> list[dict]:
    """Recorded benchmark episodes (optionally only some methods); the trace is kept, metadata dropped."""
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if methods is not None and record["method"] not in methods:
                continue
            record.pop("group_metadata", None)
            if record.get("split") == FINAL_TEST_SPLIT:
                raise RuntimeError("benchmark episodes contain final-test groups")
            records.append(record)
    return records
