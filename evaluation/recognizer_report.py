"""Recognizer-level summary of a methodology-v3 run: production recognizer and strict OOF folds.

Reads only what the pipeline already wrote (metrics.csv, training_summary.json, calibration.json,
the fold records and strict_bank/strict_oof_report.json) and the frozen manifest. Reports epoch
curves, the best epoch and its stage, calibration, class-wise metrics, per-fold held-out statistics
and strict vs shared-embedding OOF statistics, plus structural checks (roles, Normal-only training,
fold disjointness, no test images). Nothing here selects anything.

    python -m evaluation.recognizer_report --root <run root> --output-dir <dir>
"""
import argparse
import csv
import json
import math
from pathlib import Path

CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")
METRICS = ("accuracy", "macro_f1", "nll", "ece")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _epochs(directory):
    with open(Path(directory) / "metrics.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [{"epoch": int(r["epoch"]), "stage": r["stage"],
             **{k: float(r[k]) for k in ("train_loss", "train_accuracy", "val_loss", "val_accuracy")}} for r in rows]


def _per_class(block):
    return [{"class_name": CLASS_NAMES[c["class_index"]], **{k: c[k] for k in ("support", "precision", "recall", "f1")}}
            for c in block["per_class"]]


def recognizer_summary(directory):
    """Curves, best epoch and stage, temperature, and recognizer_val / calibration metrics of one recognizer."""
    directory = Path(directory)
    summary, calibration = _json(directory / "training_summary.json"), _json(directory / "calibration.json")
    epochs = _epochs(directory)
    best = next(e for e in epochs if e["epoch"] == summary["best_epoch"])
    return {
        "completed_epochs": summary["completed_epochs"], "early_stopped": summary["early_stopped"],
        "best_epoch": best["epoch"], "best_stage": best["stage"], "best_val_loss": best["val_loss"],
        "best_val_accuracy": best["val_accuracy"],
        "first_finetune_epoch": next((e["epoch"] for e in epochs if e["stage"] == "finetune"), None),
        "temperature": calibration["temperature"], "temperature_fitted_on": calibration["fitted_on"],
        "recognizer_val": {"uncalibrated": {k: summary["uncalibrated"][k] for k in METRICS},
                           "calibrated": {k: summary["calibrated"][k] for k in METRICS}},
        "calibration": {"uncalibrated": {k: calibration["calibration_split_uncalibrated"][k] for k in METRICS},
                        "calibrated": {k: calibration["calibration_split_calibrated"][k] for k in METRICS}},
        "per_class": {"recognizer_val": _per_class(summary["uncalibrated"]),
                      "calibration": _per_class(calibration["calibration_split_uncalibrated"])},
        "training_images": summary["train_images"], "train_conditions": summary["train_conditions"],
        "test_images_evaluated": summary["test_images_evaluated"], "epochs": epochs,
        "_ids": {"train": set(summary["training_instance_ids"]), "stop": set(summary["early_stopping_instance_ids"]),
                 "calibration": set(calibration["calibration_instance_ids"])},
    }


def build(root):
    root = Path(root)
    config = _json(root / "config.json")
    manifest = _json(config["manifest"])
    role = lambda name: {i["instance_id"] for i in manifest["instances"] if i["split"] == name}
    train, recognizer_val, calibration = role("train"), role("recognizer_val"), role("calibration")
    production = recognizer_summary(root / "recognizer")
    checks = {
        "production_trains_on_the_72_train_objects": production["_ids"]["train"] == train and len(train) == 72,
        "production_early_stops_on_recognizer_val": production["_ids"]["stop"] == recognizer_val and len(recognizer_val) == 12,
        "production_calibrates_on_calibration": production["_ids"]["calibration"] == calibration and len(calibration) == 12,
        "temperature_fitted_on_calibration": production["temperature_fitted_on"] == "calibration",
        "normal_only_training": production["train_conditions"] == ["iid_normal"],
        "no_test_images_evaluated": production["test_images_evaluated"] == 0,
        "finite_positive_temperature": math.isfinite(production["temperature"]) and production["temperature"] > 0,
    }
    report = _json(root / "strict_bank/strict_oof_report.json")
    by_fold = {f["outer_fold"]: f for f in report["folds"]}
    folds, heldout_union = [], []
    for record_path in sorted((root / "oof_recognizers").glob("fold_*_record.json")):
        record = _json(record_path)
        fold = recognizer_summary(record["recognizer_dir"])
        heldout = set(record["heldout_instance_ids"])
        heldout_union.append(heldout)
        checks[f"fold_{record['outer_fold']}_record_checks"] = all(record["checks"].values())
        checks[f"fold_{record['outer_fold']}_trains_on_train_minus_heldout"] = fold["_ids"]["train"] == train - heldout
        checks[f"fold_{record['outer_fold']}_selection_roles"] = (fold["_ids"]["stop"] == recognizer_val
                                                                 and fold["_ids"]["calibration"] == calibration)
        fold.pop("_ids")
        folds.append({"outer_fold": record["outer_fold"], "heldout_objects": len(heldout),
                      "training_objects": len(record["recognizer_training_instance_ids"]),
                      "heldout_strict": by_fold[record["outer_fold"]]["strict"],
                      "heldout_shared_embedding": by_fold[record["outer_fold"]]["shared_embedding_oof"], **fold})
    checks["folds_partition_train"] = (len(folds) == 3 and set().union(*heldout_union) == train
                                       and sum(map(len, heldout_union)) == len(train))
    checks["strict_report_not_used_for_selection"] = report["used_for_selection"] is False
    groups = _json(root / "strict_bank/groups.json")
    checks["strict_bank_train_groups_all_out_of_fold"] = all(
        g["oof"]["kind"] == "strict_outer_fold_v1" for g in groups if g["split"] == "train")
    checks["strict_bank_has_no_shifted_train_or_val"] = not any(
        g["condition"] != "iid_normal" for g in groups if g["split"] in ("train", "val"))
    production.pop("_ids")
    pooled = {}
    for key in ("strict", "shared_embedding_oof"):
        total = sum(f[key]["groups"] for f in report["folds"])
        pooled[key] = {"groups": total, **{m: sum(f[key][m] * f[key]["groups"] for f in report["folds"]) / total
                                           for m in report["folds"][0][key] if m != "groups"}}
    return {"root": str(root), "production": production, "folds": folds, "pooled_heldout": pooled,
            "checks": checks, "gate_passed": all(checks.values()),
            "note": ("Structural gate only: roles, Normal-only training, fold disjointness, calibration role, no test "
                     "images. A head-only best epoch, low accuracy or hard subtypes are findings, not failures.")}


def write(summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "recognizer_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    models = [("production", summary["production"])] + [(f"fold_{f['outer_fold']}", f) for f in summary["folds"]]
    with open(output_dir / "recognizer_epochs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "epoch", "stage", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "best"])
        for name, model in models:
            for e in model["epochs"]:
                writer.writerow([name, e["epoch"], e["stage"], f"{e['train_loss']:.6f}", f"{e['train_accuracy']:.6f}",
                                 f"{e['val_loss']:.6f}", f"{e['val_accuracy']:.6f}", int(e["epoch"] == model["best_epoch"])])
    with open(output_dir / "recognizer_per_class.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "split", "class_name", "support", "precision", "recall", "f1"])
        for name, model in models:
            for split, rows in model["per_class"].items():
                for r in rows:
                    writer.writerow([name, split, r["class_name"], r["support"], f"{r['precision']:.6f}",
                                     f"{r['recall']:.6f}", f"{r['f1']:.6f}"])
    with open(output_dir / "recognizer_models.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "best_epoch", "best_stage", "completed_epochs", "temperature",
                         "recognizer_val_accuracy", "recognizer_val_nll", "recognizer_val_ece_uncal", "recognizer_val_ece_cal",
                         "calibration_accuracy", "calibration_nll_uncal", "calibration_nll_cal", "calibration_ece_uncal",
                         "calibration_ece_cal", "heldout_strict_accuracy", "heldout_strict_nll",
                         "heldout_shared_accuracy", "heldout_shared_nll"])
        for name, m in models:
            rv, cal = m["recognizer_val"], m["calibration"]
            strict, shared = m.get("heldout_strict", {}), m.get("heldout_shared_embedding", {})
            values = [m["best_epoch"], m["best_stage"], m["completed_epochs"], m["temperature"],
                      rv["uncalibrated"]["accuracy"], rv["uncalibrated"]["nll"], rv["uncalibrated"]["ece"], rv["calibrated"]["ece"],
                      cal["uncalibrated"]["accuracy"], cal["uncalibrated"]["nll"], cal["calibrated"]["nll"],
                      cal["uncalibrated"]["ece"], cal["calibrated"]["ece"], strict.get("single_view_accuracy"),
                      strict.get("nll"), shared.get("single_view_accuracy"), shared.get("nll")]
            writer.writerow([name] + [f"{v:.6f}" if isinstance(v, float) else ("" if v is None else v) for v in values])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    summary = build(args.root)
    write(summary, args.output_dir)
    print(json.dumps({"gate_passed": summary["gate_passed"],
                      "failed_checks": [k for k, v in summary["checks"].items() if not v]}, indent=1))


if __name__ == "__main__":
    main()
