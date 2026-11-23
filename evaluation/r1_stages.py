"""R1 pipeline stages (scripts/run_r1.py): reliability, select, e1, e2, e3, e4.

Order and guards (docs/r1_fusion.md):
    reliability   fit the reliability models, EDL heads (optional)        strict_train only
    select        choose every hyperparameter, the C3 score and the E4     policy_val only;
                  thresholds; write selection_frozen.json                   refuses to change a freeze
    e1, e2, e3, e4  evaluate on dev_test                                    need the freeze
Every stage needs a passed Step 1 sanity gate and writes only under the output directory.
"""
from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from evaluation import r1_methods as m
from evaluation.r1_data import R1Inputs, frozen_policies
from evaluation.r1_headroom import SUBSETS
from policy.offline import FixedSequencePolicy, OfflineEpisode, RandomPolicy, ShiftProtocol, run_episode
from policy.pipeline import file_sha, json_sha, write_json
from policy.r1_edl import EDLHead
from policy.r1_reliability_model import FeatureSpec, ReliabilityModel, fit_reliability
from simulation.camera_views import VIEW_IDS
from vision import reliability as rel
from vision.quality_features import QUALITY_FEATURES

ROOT = Path(__file__).resolve().parents[1]
CODE = ("policy/offline.py", "policy/r1_fusion.py", "policy/r1_reliability_model.py", "policy/r1_edl.py",
        "vision/reliability.py", "vision/quality_features.py", "evaluation/r1_data.py", "evaluation/r1_methods.py",
        "evaluation/r1_stages.py")
CONDITIONS = ("iid_normal", "low_light", "partial_occlusion")
SHIFTS = ("low_light", "partial_occlusion")
POOLED_K = (2, 3, 4)


def code_hashes() -> dict:
    return {name: file_sha(ROOT / name) for name in CODE}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    """JSON-safe copy: NaN / inf become None, NumPy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def save_json(path: Path, value) -> None:
    write_json(path, clean(value))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _models_dir(inputs: R1Inputs) -> Path:
    return inputs.output_dir / "models"


# ---------------------------------------------------------------- reliability
def stage_reliability(inputs: R1Inputs) -> dict:
    cfg = inputs.cfg
    train = inputs.dataset("strict_train")
    groups = ["prob"] + (["img", "all"] if inputs.has_quality else [])
    use_energy = bool(cfg["reliability"].get("energy", True))
    directory = _models_dir(inputs)
    directory.mkdir(parents=True, exist_ok=True)
    summary = dict(training_scenes=len(train.groups), training_objects=int(len(np.unique(train.objects))),
                   folds=sorted(int(f) for f in np.unique(train.folds)), models={}, edl={},
                   inputs=inputs.input_hashes(), code_sha256=code_hashes())
    for group in groups:
        spec = FeatureSpec(group, energy=use_energy and group != "img",
                           quality=QUALITY_FEATURES if group in ("img", "all") else ())
        extra = train.extra(energy=spec.energy, quality=bool(spec.quality))
        model = fit_reliability(train.probabilities, train.labels, train.objects, train.folds, extra, spec,
                                cfg["reliability"]["l2_grid"])
        path = directory / f"reliability_{group}.json"
        save_json(path, model.to_dict())
        summary["models"][group] = dict(path=path.name, sha256=file_sha(path), l2=model.model.l2,
                                        cv=model.cv, training_rows=model.training_rows,
                                        coefficients=model.to_dict()["coefficients"])
    if cfg.get("edl", {}).get("enabled"):
        edl = cfg["edl"]
        x = train.embeddings.reshape(-1, train.embeddings.shape[-1])
        y = np.repeat(train.labels, 6)
        for anneal in cfg["fusion_grids"]["evidential"]["anneal_epochs"]:
            head = EDLHead(x.shape[1], int(edl["seed"])).fit(x, y, epochs=int(edl["epochs"]),
                                                             anneal_epochs=int(anneal), lr=float(edl["lr"]))
            path = directory / f"edl_anneal_{int(anneal)}.pt"
            head.save(path)
            summary["edl"][str(int(anneal))] = dict(path=path.name, sha256=file_sha(path),
                                                    final_loss=head.history[-1], weights_sha256=head.sha256())
    save_json(inputs.output_dir / "reliability_model.json", summary)
    return summary


def load_models(inputs: R1Inputs) -> m.Models:
    directory = _models_dir(inputs)
    summary_path = inputs.output_dir / "reliability_model.json"
    if not summary_path.exists():
        raise SystemExit("run the reliability stage first")
    summary = _read_json(summary_path)
    reliability, edl = {}, {}
    for group, item in summary["models"].items():
        path = directory / item["path"]
        if file_sha(path) != item["sha256"]:
            raise SystemExit(f"reliability model {group} changed after fitting")
        reliability[group] = ReliabilityModel.from_dict(_read_json(path))
    for anneal, item in summary.get("edl", {}).items():
        path = directory / item["path"]
        if file_sha(path) != item["sha256"]:
            raise SystemExit(f"EDL head {anneal} changed after fitting")
        edl[int(anneal)] = EDLHead.load(path)
    train = inputs.dataset("strict_train")
    x = train.embeddings.reshape(-1, train.embeddings.shape[-1])
    y = np.repeat(train.labels, 6)
    scores = inputs.cfg["scores"]
    return m.Models(reliability, edl, rel.MahalanobisScorer(float(scores["mahalanobis_ridge"])).fit(x, y),
                    rel.KNNScorer(int(scores["knn_k"])).fit(x))


# ---------------------------------------------------------------- select
def candidate_specs(cfg: dict, models: m.Models) -> list[dict]:
    """Every grid point, simplest first within each method (the tie-break order)."""
    grids = cfg["fusion_grids"]
    specs = [dict(method="mean"), dict(method="geo")]
    for method in ("conf_lin", "conf_log"):
        specs += [dict(method=method, beta=float(b)) for b in sorted(grids[method]["beta"])]
    for method, group in m.QUALITY_METHODS.items():
        if group in models.reliability:
            specs += [dict(method=method, gamma=float(g), pool=pool) for g in sorted(grids["quality"]["gamma"])
                      for pool in ("linear", "log") if pool in grids["quality"]["pool"]]
    specs += [dict(method="evidential", anneal_epochs=int(a)) for a in sorted(grids["evidential"]["anneal_epochs"])
              if int(a) in models.edl]
    return specs


def prefix_metrics(spec: dict, models: m.Models, data, ks=POOLED_K) -> dict:
    """Per-scene correct / nll for the fixed-sequence prefixes of length ``ks`` (scene-major per k)."""
    out = {}
    for k in ks:
        out[k] = m.per_scene_metrics(m.fuse_all(spec, models, data, m.FIXED_ORDER[:k]), data.labels)
    return out


def _choose(rows: list[dict], tolerance: float) -> dict:
    best = min(row["nll"] for row in rows)
    tied = [row for row in rows if row["nll"] <= best + tolerance]
    top = max(row["accuracy"] for row in tied)
    return next(row for row in tied if row["accuracy"] >= top - 1e-12)     # first = simplest


def run_policy(data, protocol, built, policy_key, policy, extra=None) -> list[dict]:
    method, seed = policy_key
    features = extra if built is not None and built.features == "extra" else None
    fuser = None if built is None or built.name == "mean" else built.fuser
    records = []
    for index, group in enumerate(data.groups):
        env = OfflineEpisode(data.bank, index, protocol, fuser=fuser, features=features)
        chosen = RandomPolicy(_random_seed(seed, group)) if method == "random" else policy
        records.append(run_episode(env, chosen))
    return records


def _random_seed(seed, group):
    from evaluation.robustness import random_scene_seed

    return random_scene_seed(seed, group)


def episode_summary(records, cost_weight: float) -> dict:
    correct = np.asarray([r["prediction"] == r["class_index"] for r in records], dtype=float)
    cost = np.asarray([r["total_cost_normalized"] for r in records])
    reasons = {}
    for r in records:
        reasons[r["termination_reason"]] = reasons.get(r["termination_reason"], 0) + 1
    return dict(episodes=len(records), accuracy=float(correct.mean()),
                views=float(np.mean([r["num_views"] for r in records])), cost=float(cost.mean()),
                utility=float((correct - cost_weight * cost).mean()),
                **{f"share_{k}": v / len(records) for k, v in sorted(reasons.items())})


def _protocol(inputs: R1Inputs, threshold=None) -> ShiftProtocol:
    protocol = ShiftProtocol(**inputs.benchmark_freeze()["protocol"])
    return protocol if threshold is None else replace(protocol, stop_threshold=float(threshold))


def _e4_policies(inputs: R1Inputs, *, include_random: bool) -> dict:
    policies = {("fixed_sequence", 0): FixedSequencePolicy()}
    policies.update(frozen_policies(inputs))
    if include_random:
        policies.update({("random", int(seed)): None for seed in inputs.cfg["seeds"]})
    return policies


def stage_select(inputs: R1Inputs) -> dict:
    cfg = inputs.cfg
    models = load_models(inputs)
    val = inputs.dataset("policy_val")
    tolerance = float(cfg["selection"]["tie_tolerance"])
    grid_rows, chosen = [], {}
    for spec in candidate_specs(cfg, models):
        metrics = prefix_metrics(spec, models, val)
        row = dict(spec, nll=float(np.mean([metrics[k]["nll"].mean() for k in POOLED_K])),
                   accuracy=float(np.mean([metrics[k]["correct"].mean() for k in POOLED_K])),
                   **{f"nll_k{k}": float(metrics[k]["nll"].mean()) for k in POOLED_K},
                   **{f"accuracy_k{k}": float(metrics[k]["correct"].mean()) for k in POOLED_K})
        grid_rows.append(row)
    for method in dict.fromkeys(row["method"] for row in grid_rows):
        best = _choose([row for row in grid_rows if row["method"] == method], tolerance)
        chosen[method] = {k: v for k, v in best.items() if k in ("method", "beta", "gamma", "pool", "anneal_epochs")}
        chosen[method].update(val_nll=best["nll"], val_accuracy=best["accuracy"])

    # C3: the best non-softmax score on policy_val (fused, mean fusion, k = 2..4 pooled).
    single = m.single_view_scores(val, models)
    evidential = chosen.get("evidential")
    head = models.edl.get(int(evidential["anneal_epochs"])) if evidential else None
    pooled, correct = {}, []
    for k in POOLED_K:
        scores, ok, _ = m.fused_scores(val, m.FIXED_ORDER[:k], models, single, edl_head=head)
        correct.append(ok)
        for name, value in scores.items():
            pooled.setdefault(name, []).append(value)
    correct = np.concatenate(correct)
    c3_table = [dict(score=name, val_auroc=rel.error_auroc(np.concatenate(pooled[name]), correct))
                for name in m.NON_SOFTMAX_SCORES if name in pooled and len(pooled[name]) == len(POOLED_K)]
    c3 = max(c3_table, key=lambda row: (np.nan_to_num(row["val_auroc"], nan=-1.0),
                                        -m.NON_SOFTMAX_SCORES.index(row["score"])))

    # E4 level 2: one stop threshold per fusion method, by pooled utility of the frozen policies.
    policies = _e4_policies(inputs, include_random=False)
    thresholds, e4_rows = {}, []
    cost_weight = float(cfg["movement_cost_weight"])
    for method, spec in chosen.items():
        built = m.build(spec, models)
        extra = m.extra_for(models, method, val) if method in m.QUALITY_METHODS else None
        rows = []
        for threshold in cfg["e4"]["thresholds"]:
            records = [r for key, policy in policies.items()
                       for r in run_policy(val, _protocol(inputs, threshold), built, key, policy, extra)]
            summary = episode_summary(records, cost_weight)
            rows.append(dict(method=method, threshold=float(threshold), **summary))
        e4_rows += rows
        best = max(rows, key=lambda r: (round(r["utility"], 12), round(r["accuracy"], 12), -r["views"]))
        thresholds[method] = best["threshold"]

    freeze = dict(selection_split="val", test_evaluated=False, rule="lowest mean NLL over fixed-sequence k=2..4; "
                  "ties within tolerance -> higher accuracy -> simpler setting", tie_tolerance=tolerance,
                  methods=chosen, c3_score=c3["score"], c3_table=c3_table, e4_thresholds=thresholds,
                  e4_policies=[f"{k}:{s}" for k, s in policies], quality_available=inputs.has_quality,
                  evidential_available=bool(models.edl), inputs=inputs.input_hashes(),
                  reliability_summary_sha256=file_sha(inputs.output_dir / "reliability_model.json"),
                  config_grids=dict(fusion_grids=cfg["fusion_grids"], e4=cfg["e4"], reliability=cfg["reliability"]),
                  code_sha256=code_hashes())
    if inputs.freeze_path.exists():
        if _read_json(inputs.freeze_path) != clean(freeze):
            raise SystemExit("selection_frozen.json exists and differs; a freeze is never overwritten")
    else:
        save_json(inputs.freeze_path, freeze)
    write_csv(inputs.output_dir / "selection_grid.csv", grid_rows)
    write_csv(inputs.output_dir / "selection_e4_thresholds.csv", e4_rows)
    return freeze


def load_freeze(inputs: R1Inputs) -> dict:
    if not inputs.freeze_path.exists():
        raise SystemExit("run the select stage first (selection_frozen.json)")
    freeze = _read_json(inputs.freeze_path)
    freeze["code_matches_freeze"] = freeze.get("code_sha256") == code_hashes()
    return freeze


# ---------------------------------------------------------------- e1
def stage_e1(inputs: R1Inputs) -> dict:
    cfg = inputs.cfg
    freeze, models = load_freeze(inputs), load_models(inputs)
    stats = cfg["statistics"]
    evidential = freeze["methods"].get("evidential")
    head = models.edl.get(int(evidential["anneal_epochs"])) if evidential else None
    rows, curves, bins, pooled_store = [], [], [], {}
    for name in ("policy_val", "dev_test"):
        data = inputs.dataset(name)
        conditions = data.conditions
        single = {False: m.single_view_scores(data, models), True: m.single_view_scores(data, models, raw=True)}
        correct_view = data.probabilities.argmax(axis=-1) == data.labels[:, None]
        for condition in sorted(set(conditions)):
            mask = conditions == condition
            for raw in (False, True):
                probs = (data.raw_probabilities if raw else data.probabilities)[mask].reshape(-1, 6)
                quality = rel.probability_report(probs, np.repeat(data.labels[mask], 6))
                for score, value in single[raw].items():
                    rows.append(dict(dataset=name, condition=condition, level="single", k="1",
                                     calibration="raw" if raw else "calibrated", score=score,
                                     **rel.error_detection_report(value[mask].reshape(-1), correct_view[mask].reshape(-1)),
                                     **{f"prob_{key}": v for key, v in quality.items()}))
            for k in (1, 2, 3, 4):
                for raw in (False, True):
                    scores, ok, fused = m.fused_scores(data, m.FIXED_ORDER[:k], models, single[False], raw=raw,
                                                       edl_head=None if raw else head)
                    quality = rel.probability_report(fused[mask], data.labels[mask])
                    for score, value in scores.items():
                        rows.append(dict(dataset=name, condition=condition, level="fused", k=str(k),
                                         calibration="raw" if raw else "calibrated", score=score,
                                         **rel.error_detection_report(value[mask], ok[mask]),
                                         **{f"prob_{key}": v for key, v in quality.items()}))
                        if not raw and k in POOLED_K:
                            store = pooled_store.setdefault((name, condition), dict(scores={}, correct=[], objects=[]))
                            store["scores"].setdefault(score, []).append(value[mask])
                    if not raw and k in POOLED_K:
                        store = pooled_store.setdefault((name, condition), dict(scores={}, correct=[], objects=[]))
                        store["correct"].append(ok[mask])
                        store["objects"].append(data.objects[mask])
                        store.setdefault("fused", []).append(fused[mask])
                        store.setdefault("labels", []).append(data.labels[mask])
    pooled = {}
    for key, store in pooled_store.items():
        pooled[key] = dict(scores={s: np.concatenate(v) for s, v in store["scores"].items() if len(v) == len(POOLED_K)},
                           correct=np.concatenate(store["correct"]), objects=np.concatenate(store["objects"]),
                           fused=np.concatenate(store["fused"]), labels=np.concatenate(store["labels"]))
    for (name, condition), item in pooled.items():
        for score, value in item["scores"].items():
            coverage, risk = rel.risk_coverage(value, item["correct"])
            for point in np.linspace(0, len(risk) - 1, min(101, len(risk))).astype(int):
                curves.append(dict(dataset=name, condition=condition, score=score, coverage=float(coverage[point]),
                                   risk=float(risk[point])))
        confidence = item["fused"].max(axis=1)
        right = (item["fused"].argmax(axis=1) == item["labels"]).astype(float)
        ids = np.minimum((confidence * 15).astype(int), 14)
        for b in range(15):
            sel = ids == b
            bins.append(dict(dataset=name, condition=condition, bin=b, lower=b / 15, upper=(b + 1) / 15, count=int(sel.sum()),
                             accuracy=float(right[sel].mean()) if sel.any() else None,
                             confidence=float(confidence[sel].mean()) if sel.any() else None))

    # C3 on dev_test, and the shift response of every fused score.
    chosen = freeze["c3_score"]
    main, response = {}, []
    for condition in CONDITIONS:
        item = pooled.get(("dev_test", condition))
        if item is None or chosen not in item["scores"]:
            main[condition] = dict(evaluable=False)
            continue
        a, e, ok = item["scores"][chosen], item["scores"]["entropy"], item["correct"]
        main[condition] = dict(
            evaluable=True,
            auroc=m.object_bootstrap_statistic(item["objects"], lambda r: rel.error_auroc(a[r], ok[r]) - rel.error_auroc(e[r], ok[r]),
                                               resamples=int(stats["bootstrap_resamples"]), seed=int(stats["bootstrap_seed"])),
            aurc=m.object_bootstrap_statistic(item["objects"], lambda r: rel.aurc(a[r], ok[r]) - rel.aurc(e[r], ok[r]),
                                              resamples=int(stats["bootstrap_resamples"]), seed=int(stats["bootstrap_seed"])))
    normal = pooled.get(("dev_test", "iid_normal"))
    for shift in SHIFTS:
        other = pooled.get(("dev_test", shift))
        if normal is None or other is None:
            continue
        for score in normal["scores"]:
            if score not in other["scores"]:
                continue
            base, moved = normal["scores"][score], other["scores"][score]
            out = rel.uncertainty_response(base, moved, normal["correct"].mean(), other["correct"].mean())
            response.append(dict(score=score, shift=shift, auroc_normal=rel.error_auroc(base, normal["correct"]),
                                 auroc_shift=rel.error_auroc(moved, other["correct"]), **out,
                                 standardized_rise=out["uncertainty_rise"] / max(float(base.std()), 1e-12)))
            response[-1]["auroc_drop"] = response[-1]["auroc_normal"] - response[-1]["auroc_shift"]
    report = dict(c3_score=chosen, c3=main, shift_response=response, code_matches_freeze=freeze["code_matches_freeze"],
                  freeze_sha256=file_sha(inputs.freeze_path))
    write_csv(inputs.output_dir / "e1_uncertainty.csv", rows)
    write_csv(inputs.output_dir / "e1_risk_coverage.csv", curves)
    write_csv(inputs.output_dir / "e1_reliability_bins.csv", bins)
    write_csv(inputs.output_dir / "e1_shift_response.csv", response)
    save_json(inputs.output_dir / "e1_main.json", report)
    return report


# ---------------------------------------------------------------- e2
def _methods(freeze: dict) -> dict:
    return dict(freeze["methods"]) | dict(oracle_weight=dict(method="oracle_weight"))


def _swap_rows(data, records, methods, models, cost_weight, *, label: str) -> list[dict]:
    """Re-fuse the recorded view sequences of every (method, seed) under each R1 method."""
    index = {g["group_id"]: i for i, g in enumerate(data.groups)}
    out = []
    by_source = {}
    for record in records:
        by_source.setdefault((record["method"], record["policy_seed"]), []).append(record)
    for (source, seed), items in sorted(by_source.items()):
        scenes = [index[r["group_id"]] for r in items]
        sub = _subset(data, scenes)
        sequences = [tuple(VIEW_IDS.index(step["view_id"]) for step in r["trace"]) for r in items]
        cost = np.asarray([r["total_cost_normalized"] for r in items])
        for name, spec in methods.items():
            metrics = m.per_scene_metrics(m.fuse_all(spec, models, sub, sequences), sub.labels)
            for condition in sorted(set(sub.conditions)):
                mask = sub.conditions == condition
                out.append(dict(source_method=source, source_seed=seed, fusion=name, condition=condition,
                                episodes=int(mask.sum()), accuracy=float(metrics["correct"][mask].mean()),
                                nll=float(metrics["nll"][mask].mean()),
                                views=float(np.mean([len(s) for s, keep in zip(sequences, mask) if keep])),
                                cost=float(cost[mask].mean()),
                                utility=float((metrics["correct"][mask] - cost_weight * cost[mask]).mean()), table=label))
    return out


def _subset(data, scenes):
    from evaluation.r1_data import Dataset

    scenes = list(scenes)
    return Dataset(data.name, [data.groups[i] for i in scenes], data.probabilities[scenes], data.raw_probabilities[scenes],
                   data.embeddings[scenes], data.energy[scenes], None if data.quality is None else data.quality[scenes],
                   data.bank)


def _recorded(inputs: R1Inputs) -> list[dict]:
    from evaluation.r1_sanity import read_episodes

    keep = lambda method: method.startswith(("bc_", "ppo")) or method == "random"
    return [r for r in read_episodes(inputs.art["benchmark_episodes"]) if r["split"] == "test" and keep(r["method"])]


def stage_e2(inputs: R1Inputs) -> dict:
    cfg = inputs.cfg
    freeze, models = load_freeze(inputs), load_models(inputs)
    stats = cfg["statistics"]
    data = inputs.dataset("dev_test")
    methods = _methods(freeze)
    conditions = data.conditions
    scene_rows, fixed_rows, h2_rows, subset_rows, all_view_rows, class_rows = [], [], [], [], [], []
    per = {}
    for k in (1, 2, 3, 4):
        views = m.FIXED_ORDER[:k]
        flags = m.label_free_flags(data, [views] * len(data.groups))
        for name, spec in methods.items():
            per[name, k] = m.per_scene_metrics(m.fuse_all(spec, models, data, views), data.labels)
        for name in methods:
            metrics, base = per[name, k], per["mean", k]
            for g, group in enumerate(data.groups):
                scene_rows.append(dict(group_id=group["group_id"], object=group["instance_id"], class_index=group["class_index"],
                                       condition=group["condition"], k=k, method=name, correct=int(metrics["correct"][g]),
                                       nll=float(metrics["nll"][g]), brier=float(metrics["brier"][g]),
                                       confidence=float(metrics["confidence"][g]), conflict=bool(flags["conflict"][g]),
                                       uneven=bool(flags["uneven"][g])))
            for condition in CONDITIONS:
                mask = conditions == condition
                if not mask.any():
                    continue
                fixed_rows.append(_aggregate(metrics, base, mask, dict(method=name, condition=condition, k=k), data.labels))
    # H2 subsets, k = 2..4 pooled.
    flags_by_k = {k: m.label_free_flags(data, [m.FIXED_ORDER[:k]] * len(data.groups)) for k in POOLED_K}
    for name in methods:
        for condition in CONDITIONS:
            mask = conditions == condition
            for subset in ("all", "conflict", "uneven"):
                ok, nll, rescue, harm, n = [], [], [], [], 0
                for k in POOLED_K:
                    sel = mask & (np.ones_like(mask) if subset == "all" else flags_by_k[k][subset])
                    a, b = per[name, k]["correct"][sel], per["mean", k]["correct"][sel]
                    ok.append(a)
                    nll.append(per[name, k]["nll"][sel])
                    rescue.append(a > b)
                    harm.append(a < b)
                    n += int(sel.sum())
                ok, nll = np.concatenate(ok), np.concatenate(nll)
                h2_rows.append(dict(method=name, condition=condition, subset=subset, rows=n,
                                    accuracy=float(ok.mean()) if n else None, nll=float(nll.mean()) if n else None,
                                    rescue_rate=float(np.concatenate(rescue).mean()) if n else None,
                                    harm_rate=float(np.concatenate(harm).mean()) if n else None))
    # All 26 FRONT-first subsets by k, and all-view fusion (k = 5, 6).
    for name, spec in methods.items():
        for subsets, table in ((SUBSETS, subset_rows), (m.ALL_VIEW_SUBSETS, all_view_rows)):
            by_k = {}
            for subset in subsets:
                metrics = m.per_scene_metrics(m.fuse_all(spec, models, data, subset), data.labels)
                by_k.setdefault(len(subset), []).append(metrics)
            for k, items in sorted(by_k.items()):
                for condition in CONDITIONS:
                    mask = conditions == condition
                    table.append(dict(method=name, condition=condition, k=k, subsets=len(items),
                                      accuracy=float(np.mean([i["correct"][mask].mean() for i in items])),
                                      nll=float(np.mean([i["nll"][mask].mean() for i in items]))))
    # Per class, fixed sequence k = 2..4 pooled.
    for name in methods:
        for condition in CONDITIONS:
            for cls in sorted(set(data.labels.tolist())):
                mask = (conditions == condition) & (data.labels == cls)
                class_rows.append(dict(method=name, condition=condition, class_index=cls, scenes=int(mask.sum()),
                                       accuracy=float(np.mean([per[name, k]["correct"][mask].mean() for k in POOLED_K]))))
    recorded = _swap_rows(data, _recorded(inputs), methods, models, float(cfg["movement_cost_weight"]), label="e2")

    # Main comparisons C1 (quality_all) and C2 (conf_lin) against mean.
    main = {}
    for key, method in (("C1", "quality_all"), ("C2", "conf_lin")):
        if method not in methods:
            main[key] = dict(method=method, evaluable=False, reason="method not available (quality bank or model missing)")
            continue
        spec = freeze["methods"][method]
        degenerate = spec.get("beta", spec.get("gamma", 1.0)) == 0
        main[key] = dict(method=method, evaluable=True, spec=spec, equals_mean_by_construction=bool(degenerate), conditions={})
        for condition in CONDITIONS:
            mask = conditions == condition
            diff = {metric: np.mean([per[method, k][metric] - per["mean", k][metric] for k in POOLED_K], axis=0)[mask]
                    for metric in ("correct", "nll")}
            main[key]["conditions"][condition] = {
                ("accuracy" if metric == "correct" else metric): m.object_bootstrap_diff(
                    diff[metric], data.objects[mask], resamples=int(stats["bootstrap_resamples"]), seed=int(stats["bootstrap_seed"]))
                for metric in diff}
    report = dict(main=main, methods=freeze["methods"], code_matches_freeze=freeze["code_matches_freeze"],
                  freeze_sha256=file_sha(inputs.freeze_path))
    for name, rows in (("e2_scenes", scene_rows), ("e2_fixed", fixed_rows), ("e2_h2", h2_rows), ("e2_subsets", subset_rows),
                       ("e2_all_views", all_view_rows), ("e2_per_class", class_rows), ("e2_recorded", recorded)):
        write_csv(inputs.output_dir / f"{name}.csv", rows)
    save_json(inputs.output_dir / "e2_main.json", report)
    return report


def _aggregate(metrics, base, mask, label, labels) -> dict:
    """Accuracy, NLL, Brier, ECE, adaptive ECE and rescue / harm against mean on the masked scenes."""
    ok, probs = metrics["correct"][mask], metrics["probs"][mask]
    return dict(label, scenes=int(mask.sum()), accuracy=float(ok.mean()), nll=float(metrics["nll"][mask].mean()),
                brier=float(metrics["brier"][mask].mean()), ece=rel.ece(probs, labels[mask]),
                adaptive_ece=rel.adaptive_ece(probs, labels[mask]),
                rescue_rate=float((ok > base["correct"][mask]).mean()), harm_rate=float((ok < base["correct"][mask]).mean()))


# ---------------------------------------------------------------- e3
def stage_e3(inputs: R1Inputs) -> dict:
    freeze, models = load_freeze(inputs), load_models(inputs)
    e1_path, e2_path = inputs.output_dir / "e1_main.json", inputs.output_dir / "e2_main.json"
    if not e1_path.exists() or not e2_path.exists():
        raise SystemExit("run e1 and e2 before e3")
    e1, e2 = _read_json(e1_path), _read_json(e2_path)
    data = inputs.dataset("dev_test")
    methods = freeze["methods"]
    ood_rows, weight_rows = [], []
    scenes = list(csv.DictReader((inputs.output_dir / "e2_scenes.csv").open(encoding="utf-8")))
    for name in list(methods) + ["oracle_weight"]:
        rows = [r for r in scenes if r["method"] == name and int(r["k"]) in POOLED_K]
        acc = {c: np.mean([float(r["correct"]) for r in rows if r["condition"] == c]) for c in CONDITIONS
               if any(r["condition"] == c for r in rows)}
        nll = {c: np.mean([float(r["nll"]) for r in rows if r["condition"] == c]) for c in acc}
        for shift in SHIFTS:
            if shift in acc and "iid_normal" in acc:
                ood_rows.append(dict(method=name, shift=shift, accuracy_normal=acc["iid_normal"], accuracy_shift=acc[shift],
                                     ood_drop=acc["iid_normal"] - acc[shift], nll_normal=nll["iid_normal"], nll_shift=nll[shift],
                                     nll_rise=nll[shift] - nll["iid_normal"]))
    weights = {}
    for name, spec in methods.items():
        if name in ("mean", "geo"):
            continue
        states = m.fuse_all(spec, models, data, m.FIXED_ORDER)
        w = np.stack([s.per_view_reliability for s in states])
        for condition in CONDITIONS:
            mask = data.conditions == condition
            for position, view in enumerate(m.FIXED_ORDER):
                value = float(w[mask, position].mean())
                weights[name, condition, VIEW_IDS[view]] = value
                weight_rows.append(dict(method=name, condition=condition, view=VIEW_IDS[view], mean_weight=value))
    # Track B triggers (docs/r1_fusion.md).
    triggers = {}
    c1 = e2["main"].get("C1", {})
    if c1.get("evaluable"):
        no_gain = [c1["conditions"][s]["accuracy"]["low"] <= 0 and c1["conditions"][s]["nll"]["high"] >= 0 for s in SHIFTS]
        triggers["T1"] = dict(evaluable=True, fires=bool(all(no_gain)))
    else:
        triggers["T1"] = dict(evaluable=False, reason="C1 not evaluable")
    if ("quality_all", "partial_occlusion", "BACK") in weights:
        occluded = np.mean([weights["quality_all", "partial_occlusion", v] for v in ("FRONT", "CLOSER")])
        back = weights["quality_all", "partial_occlusion", "BACK"]
        triggers["T2"] = dict(evaluable=True, fires=bool(occluded >= back), occluded_mean=float(occluded), back=float(back))
    else:
        triggers["T2"] = dict(evaluable=False, reason="quality_all not available")
    response = e1.get("shift_response", [])
    if response:
        per_score = {}
        for row in response:
            drop, rise = row.get("auroc_drop"), row.get("standardized_rise")
            # An undefined AUROC (no errors under a condition) cannot show the drop, so it never fires T3.
            per_score.setdefault(row["score"], []).append(drop is not None and rise is not None and drop > 0.1 and rise < 0.2)
        triggers["T3"] = dict(evaluable=True, fires=bool(all(all(v) and len(v) == len(SHIFTS) for v in per_score.values())))
    else:
        triggers["T3"] = dict(evaluable=False, reason="no shift response in e1")
    report = dict(triggers=triggers, track_b=any(t.get("fires") for t in triggers.values()),
                  code_matches_freeze=freeze["code_matches_freeze"], freeze_sha256=file_sha(inputs.freeze_path))
    write_csv(inputs.output_dir / "e3_ood.csv", ood_rows)
    write_csv(inputs.output_dir / "e3_weights_by_view.csv", weight_rows)
    save_json(inputs.output_dir / "e3_triggers.json", report)
    return report


# ---------------------------------------------------------------- e4
def stage_e4(inputs: R1Inputs) -> dict:
    cfg = inputs.cfg
    freeze, models = load_freeze(inputs), load_models(inputs)
    data = inputs.dataset("dev_test")
    cost_weight = float(cfg["movement_cost_weight"])
    methods = freeze["methods"]
    level1 = _swap_rows(data, _recorded(inputs), methods, models, cost_weight, label="e4_level1")
    policies = _e4_policies(inputs, include_random=True)
    frozen_threshold = _protocol(inputs).stop_threshold
    level2 = []
    for name, spec in methods.items():
        built = m.build(spec, models)
        extra = m.extra_for(models, name, data) if name in m.QUALITY_METHODS else None
        for mode, threshold in (("frozen", frozen_threshold), ("reselected", freeze["e4_thresholds"][name])):
            protocol = _protocol(inputs, threshold)
            for key, policy in policies.items():
                records = run_policy(data, protocol, built, key, policy, extra)
                entropies = [step["uncertainty"] for r in records for step in r["trace"]]
                confidences = [step["confidence"] for r in records for step in r["trace"]]
                for condition in CONDITIONS:
                    subset = [r for r in records if r["condition"] == condition]
                    if subset:
                        level2.append(dict(fusion=name, threshold_mode=mode, threshold=float(threshold), policy=key[0],
                                           seed=key[1], condition=condition, **episode_summary(subset, cost_weight),
                                           mean_state_entropy=float(np.mean(entropies)),
                                           mean_state_confidence=float(np.mean(confidences))))
    write_csv(inputs.output_dir / "e4_level1.csv", level1)
    write_csv(inputs.output_dir / "e4_level2.csv", level2)
    report = dict(level1_rows=len(level1), level2_rows=len(level2), policies=[f"{k}:{s}" for k, s in policies],
                  level3="not run (optional retraining; docs/r1_fusion.md)", code_matches_freeze=freeze["code_matches_freeze"],
                  freeze_sha256=file_sha(inputs.freeze_path), recipe_sha256=json_sha(dict(methods=methods)))
    save_json(inputs.output_dir / "e4_main.json", report)
    return report


STAGES = dict(reliability=stage_reliability, select=stage_select, e1=stage_e1, e2=stage_e2, e3=stage_e3, e4=stage_e4)
