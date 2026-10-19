"""Diversity-v3 report: per-object ceilings and distributions, paired PPO-vs-BC utility,
single-object influence, and compact tables for the development benchmark and the final test.

Reads completed stage outputs only. The final-test bank is read only if the guarded final
stage has completed (final_test/complete.json exists).
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from evaluation.view_ceilings import fuse
from policy.feature_bank import load_feature_bank
from vision.dataset import FINAL_TEST_SPLIT

CONDITIONS = ("iid_normal", "low_light", "partial_occlusion")
PPO_VARIANTS = ("ppo_bc", "ppo_bc_nostop", "ppo_scratch", "ppo_scratch_nostop")    # methodology v2
METHODS = ("front_only", "random", "coverage", "fixed_sequence", "oracle", "bc_full", "ppo") + PPO_VARIANTS
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
# Method pairs (A, B) reported as A minus B with an object-level paired bootstrap.
COMPARISONS = (("bc_full", "fixed_sequence"), ("ppo", "bc_full"), ("random", "bc_full"), ("random", "fixed_sequence"),
               ("bc_full", "coverage"), ("bc_full", "front_only"), ("fixed_sequence", "front_only"),
               # Methodology v2 2x2: BC initialization, learned STOP, and each run against BC and Fixed.
               ("ppo_bc", "ppo_scratch"), ("ppo_bc_nostop", "ppo_scratch_nostop"), ("ppo_bc", "ppo_bc_nostop"),
               ("ppo_scratch", "ppo_scratch_nostop"), *((v, "bc_full") for v in PPO_VARIANTS),
               *((v, "fixed_sequence") for v in PPO_VARIANTS))
# Pairs whose methods are absent from a run (e.g. the variants in diversity v3) are skipped.


def object_ceilings(bank, split: str, *, allow_final_test: bool = False) -> list[dict]:
    """Per object and condition: single-view accuracy, share of scenes with at least one correct
    view (the six-view ceiling), whether any view of any scene is correct, and all-six fusion."""
    selected = bank.for_split(split, allow_final_test=allow_final_test) if split == FINAL_TEST_SPLIT else bank.for_split(split)
    rows = defaultdict(lambda: dict(scenes=0, views_correct=0, scenes_any=0, scenes_all6=0))
    for index, group in enumerate(selected.groups):
        probabilities = np.asarray(selected.probabilities[index], dtype=np.float64)
        correct = probabilities.argmax(axis=1) == group["class_index"]
        key = (group["instance_id"], group["class_name"], group["condition"])
        row = rows[key]
        row["scenes"] += 1
        row["views_correct"] += int(correct.sum())
        row["scenes_any"] += int(correct.any())
        row["scenes_all6"] += int(int(fuse(probabilities, range(6), "mean").argmax()) == group["class_index"])
    out = []
    for (instance, cls, condition), row in sorted(rows.items(), key=lambda kv: (kv[0][2], CLASS_NAMES.index(kv[0][1]), kv[0][0])):
        out.append(dict(instance_id=instance, class_name=cls, condition=condition, scenes=row["scenes"],
                        single_view_accuracy=row["views_correct"] / (6 * row["scenes"]),
                        six_view_ceiling=row["scenes_any"] / row["scenes"],
                        all_six_fused_accuracy=row["scenes_all6"] / row["scenes"],
                        wrong_from_all_views=row["scenes_any"] == 0, correct_from_some_view=row["scenes_any"] > 0))
    return out


def ceiling_summary(objects: list[dict]) -> list[dict]:
    summary = []
    for condition in CONDITIONS:
        rows = [r for r in objects if r["condition"] == condition]
        if not rows:
            continue
        scenes = sum(r["scenes"] for r in rows)
        summary.append(dict(condition=condition, objects=len(rows),
                            objects_wrong_from_all_views=sum(r["wrong_from_all_views"] for r in rows),
                            objects_correct_from_some_view=sum(r["correct_from_some_view"] for r in rows),
                            six_view_ceiling=sum(r["six_view_ceiling"] * r["scenes"] for r in rows) / scenes,
                            single_view_accuracy=sum(r["single_view_accuracy"] * r["scenes"] for r in rows) / scenes,
                            wrong_objects=[f"{r['class_name']}:{r['instance_id'][-8:]}" for r in rows if r["wrong_from_all_views"]]))
    return summary


def instance_distribution(per_instance: list[dict], split: str) -> list[dict]:
    """Per method and condition: distribution of per-object accuracy (seed-averaged)."""
    acc = defaultdict(lambda: defaultdict(list))
    for row in per_instance:
        if row["split"] == split and row["method"] in METHODS:
            acc[row["method"], row["condition"]][row["instance_id"]].append(row["accuracy"])
    out = []
    for (method, condition), objects in sorted(acc.items(), key=lambda kv: (METHODS.index(kv[0][0]), kv[0][1])):
        values = np.asarray([np.mean(v) for v in objects.values()])
        out.append(dict(method=method, condition=condition, objects=len(values), mean=float(values.mean()),
                        min=float(values.min()), q25=float(np.quantile(values, .25)), median=float(np.median(values)),
                        q75=float(np.quantile(values, .75)), max=float(values.max()),
                        objects_below_50=int((values < .5).sum()), objects_at_zero=int((values == 0).sum())))
    return out


def single_object_influence(per_instance: list[dict], split: str) -> list[dict]:
    """Largest change in condition accuracy from leaving out one object (equal scenes per object)."""
    acc = defaultdict(lambda: defaultdict(list))
    for row in per_instance:
        if row["split"] == split and row["method"] in METHODS:
            acc[row["method"], row["condition"]][row["instance_id"]].append(row["accuracy"])
    out = []
    for (method, condition), objects in sorted(acc.items(), key=lambda kv: (METHODS.index(kv[0][0]), kv[0][1])):
        values = np.asarray([np.mean(v) for v in objects.values()])
        total = values.mean()
        drops = [abs(total - np.delete(values, i).mean()) for i in range(len(values))]
        out.append(dict(method=method, condition=condition, objects=len(values), accuracy=float(total),
                        max_single_object_shift=float(max(drops)), weight_per_object=1 / len(values)))
    return out


def ppo_vs_bc(per_seed: list[dict], split: str, cost_weight: float = .02, method: str = "ppo") -> list[dict]:
    """Seed-paired utility difference of a PPO method minus Full BC (same seeds, same scenes)."""
    out = []
    for condition in CONDITIONS:
        by = {(r["method"], r["policy_seed"]): r for r in per_seed if r["split"] == split and r["condition"] == condition}
        seeds = sorted(s for (m, s) in by if m == method and ("bc_full", s) in by)
        if not seeds:
            continue
        diffs = [by[method, s]["utility"] - by["bc_full", s]["utility"] for s in seeds]
        accuracy = [by[method, s]["accuracy"] - by["bc_full", s]["accuracy"] for s in seeds]
        out.append(dict(**({} if method == "ppo" else dict(method=method)),
                        condition=condition, seeds=seeds, utility_difference_mean=float(np.mean(diffs)),
                        utility_difference_sd=float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                        seeds_ppo_better=int(sum(d > 0 for d in diffs)), accuracy_difference_mean=float(np.mean(accuracy))))
    return out


def object_values(per_instance: list[dict], split: str, method: str, condition: str, field: str = "accuracy",
                  cost_weight: float = .02) -> dict[str, float]:
    """Seed-averaged per-object accuracy or utility (accuracy - cost_weight * normalized cost)."""
    values = defaultdict(list)
    for row in per_instance:
        if row["split"] == split and row["method"] == method and row["condition"] == condition:
            value = row["accuracy"] - cost_weight * row["mean_cost_normalized"] if field == "utility" else row[field]
            values[row["instance_id"]].append(value)
    return {k: float(np.mean(v)) for k, v in values.items()}


def paired_object_bootstrap(rows_a: list[dict], rows_b: list[dict], split: str, pairs, *, label_a: str = "",
                            label_b: str = "", resamples: int = 10000, seed: int = 0) -> list[dict]:
    """A minus B per (method_a, method_b) pair, condition and field, paired by object.

    Per-object values are seed-averaged, then objects (the unit that was sampled) are resampled
    with replacement. The interval is a percentile 95% interval over objects; it does not cover
    scene-start or seed variation separately, and nothing is corrected for multiple comparisons.
    """
    rng = np.random.default_rng(seed)
    out = []
    for method_a, method_b in pairs:
        for condition in CONDITIONS:
            for field in ("accuracy", "utility"):
                a = object_values(rows_a, split, method_a, condition, field)
                b = object_values(rows_b, split, method_b, condition, field)
                shared = sorted(set(a) & set(b))
                if not shared:
                    continue
                diff = np.asarray([a[k] - b[k] for k in shared])
                draws = diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)
                low, high = np.quantile(draws, [.025, .975])
                out.append(dict(a=f"{label_a}{method_a}", b=f"{label_b}{method_b}", condition=condition, field=field,
                                objects=len(shared), difference=float(diff.mean()), ci95_low=float(low),
                                ci95_high=float(high), excludes_zero=bool(low > 0 or high < 0),
                                objects_a_better=int((diff > 0).sum()), objects_b_better=int((diff < 0).sum())))
    return out


def _all_ppo_vs_bc(per_seed: list[dict], split: str) -> list[dict]:
    """PPO minus Full BC for every PPO method present: the single ``ppo``, or the v2 variants."""
    return [row for method in ("ppo",) + PPO_VARIANTS for row in ppo_vs_bc(per_seed, split, method=method)]


TABLE_FIELDS = ("accuracy", "macro_f1", "mean_views", "success_at_1", "success_at_2", "success_at_4",
                "mean_cost_normalized", "unresolved_rate", "ece", "nll", "expert_agreement", "mean_oracle_regret", "utility")


def condition_table(aggregated: list[dict], split: str) -> list[dict]:
    rows = []
    for method in METHODS:
        for condition in CONDITIONS:
            match = [r for r in aggregated if r["method"] == method and r["split"] == split and r["condition"] == condition]
            if not match:
                continue
            r = match[0]
            row = dict(method=method, split=split, condition=condition, seeds=r["seeds"])
            for field in TABLE_FIELDS:
                row[field + "_mean"] = r.get(field + "_mean")
                row[field + "_sd"] = r.get(field + "_std")
            rows.append(row)
    return rows


def per_class_table(per_class: list[dict], split: str) -> list[dict]:
    acc = defaultdict(list)
    for r in per_class:
        if r["split"] == split and r["method"] in METHODS:
            acc[r["method"], r["condition"], r["class_name"]].append(r["accuracy"])
    rows = []
    for method in METHODS:
        for condition in CONDITIONS:
            if (method, condition, CLASS_NAMES[0]) in acc:
                rows.append(dict(method=method, condition=condition,
                                 **{c: float(np.mean(acc[method, condition, c])) for c in CLASS_NAMES}))
    return rows


def _write(path: Path, rows: list[dict]):
    if not rows:
        return
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def write_report(root, output_dir, *, include_final_test: bool = False,
                 reference: str | None = "final_test_reference_v4") -> dict:
    """``reference``: subdirectory of ``root`` holding an older run evaluated on the same final test
    (scripts/eval_reference_on_final_test.py); compared method by method when present."""
    root, out = Path(root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    sources = [("development", Path(root) / "benchmark" / "summary.json", "test", load_feature_bank(root / "bank"), False)]
    if include_final_test:
        if not (root / "final_test" / "complete.json").exists():
            raise FileNotFoundError("The guarded final stage has not completed")
        sources.append(("final_test", root / "final_test" / "summary.json", FINAL_TEST_SPLIT,
                        load_feature_bank(root / "final_test_bank"), True))
    for name, summary_path, split, bank, final in sources:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        objects = object_ceilings(bank, split, allow_final_test=final)
        part = dict(conditions=condition_table(summary["condition_aggregated"], split),
                    per_class=per_class_table(summary["per_class"], split),
                    instance_distribution=instance_distribution(summary["per_instance"], split),
                    single_object_influence=single_object_influence(summary["per_instance"], split),
                    ppo_vs_bc=_all_ppo_vs_bc(summary["per_seed_metrics"], split),
                    ceilings=ceiling_summary(objects), paired_shift_drops=summary["paired_shift_drops"],
                    method_bootstrap=paired_object_bootstrap(summary["per_instance"], summary["per_instance"], split,
                                                             COMPARISONS))
        for key, rows in part.items():
            _write(out / f"{name}_{key}.csv", rows)
        _write(out / f"{name}_objects.csv", objects)
        report[name] = part
    if include_final_test and reference and (root / reference / "summary.json").exists():
        ref = json.loads((root / reference / "summary.json").read_text(encoding="utf-8"))
        own = json.loads((root / "final_test" / "summary.json").read_text(encoding="utf-8"))
        ref_objects = object_ceilings(load_feature_bank(root / reference / "bank"), FINAL_TEST_SPLIT, allow_final_test=True)
        shared = sorted({r["method"] for r in ref["per_instance"]} & {r["method"] for r in own["per_instance"]},
                        key=METHODS.index)
        part = dict(conditions=condition_table(ref["condition_aggregated"], FINAL_TEST_SPLIT),
                    ceilings=ceiling_summary(ref_objects),
                    method_bootstrap=paired_object_bootstrap(ref["per_instance"], ref["per_instance"], FINAL_TEST_SPLIT,
                                                             COMPARISONS),
                    diversity_minus_reference=paired_object_bootstrap(own["per_instance"], ref["per_instance"],
                                                                      FINAL_TEST_SPLIT, [(m, m) for m in shared],
                                                                      label_a="diversity:", label_b="reference:"))
        for key, rows in part.items():
            _write(out / f"final_test_reference_{key}.csv", rows)
        report["final_test_reference"] = dict(reference_root=ref["reference_root"],
                                              reference_freeze_sha256=ref["reference_freeze_sha256"], **part)
    if (root / "benchmark" / "summary.json").exists():
        val = json.loads((root / "benchmark" / "summary.json").read_text(encoding="utf-8"))
        report["validation"] = dict(conditions=condition_table(val["condition_aggregated"], "val"),
                                    ppo_vs_bc=_all_ppo_vs_bc(val["per_seed_metrics"], "val"))
        _write(out / "validation_conditions.csv", report["validation"]["conditions"])
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="diversity run directory (run_shift_pipeline output root)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-final-test", action="store_true",
                        help="also read the final-test outputs; only after the guarded final stage has completed")
    args = parser.parse_args()
    write_report(args.root, args.output_dir, include_final_test=args.include_final_test)


if __name__ == "__main__":
    main()
