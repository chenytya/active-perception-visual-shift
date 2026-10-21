"""evaluation.recognizer_report on a synthetic methodology-v3 run root (no CUDA, no rendered data)."""
import csv
import json

from evaluation.recognizer_report import CLASS_NAMES, build, write


def _block(accuracy):
    per_class = [dict(class_index=i, support=10, predicted_count=10, true_positive=8, precision=.8, recall=.8, f1=.8)
                 for i in range(len(CLASS_NAMES))]
    return dict(accuracy=accuracy, macro_f1=accuracy, nll=.5, ece=.05, per_class=per_class)


def _recognizer(directory, train, stop, calibration, best_epoch=2):
    directory.mkdir(parents=True)
    with open(directory / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "stage", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds",
                         "backbone_lr", "head_lr"])
        for epoch in range(1, 9):
            writer.writerow([epoch, "head" if epoch <= 5 else "finetune", 1 / epoch, .9, .5 + abs(epoch - best_epoch) / 10,
                             .7, 1, 1e-5, 1e-3])
    (directory / "training_summary.json").write_text(json.dumps(dict(
        completed_epochs=8, best_epoch=best_epoch, early_stopped=True, train_images=10, test_images_evaluated=0,
        train_conditions=["iid_normal"], uncalibrated=_block(.7), calibrated=_block(.7),
        training_instance_ids=sorted(train), early_stopping_instance_ids=sorted(stop))), encoding="utf-8")
    (directory / "calibration.json").write_text(json.dumps(dict(
        temperature=.8, fitted_on="calibration", calibration_instance_ids=sorted(calibration),
        calibration_split_uncalibrated=_block(.9), calibration_split_calibrated=_block(.9))), encoding="utf-8")


def _root(tmp_path, leak=False):
    ids = lambda role, n: [f"{role}_{i:02d}" for i in range(n)]
    train, stop, calibration = ids("train", 72), ids("rv", 12), ids("cal", 12)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"instances": [dict(instance_id=i, split=s) for s, group in
                                                  (("train", train), ("recognizer_val", stop), ("calibration", calibration))
                                                  for i in group]}), encoding="utf-8")
    root = tmp_path / "run"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"manifest": str(manifest)}), encoding="utf-8")
    _recognizer(root / "recognizer", train, stop, calibration)
    (root / "oof_recognizers").mkdir()
    stats = dict(groups=480, single_view_accuracy=.8, front_accuracy=.8, mean_entropy=.5, front_entropy_below_0_7=.6, nll=.6)
    folds = []
    for fold in range(3):
        heldout = train[fold * 24:(fold + 1) * 24]
        fold_train = set(train) - set(heldout) | ({heldout[0]} if leak and fold == 0 else set())
        _recognizer(root / f"oof_recognizers/fold_{fold}", fold_train, stop, calibration, best_epoch=6)
        (root / f"oof_recognizers/fold_{fold}_record.json").write_text(json.dumps(dict(
            outer_fold=fold, heldout_instance_ids=heldout, recognizer_training_instance_ids=sorted(fold_train),
            recognizer_dir=str(root / f"oof_recognizers/fold_{fold}"), checks={"heldout_not_in_training": True})),
            encoding="utf-8")
        folds.append(dict(outer_fold=fold, strict=stats, shared_embedding_oof=stats))
    (root / "strict_bank").mkdir()
    (root / "strict_bank/strict_oof_report.json").write_text(json.dumps(dict(used_for_selection=False, folds=folds)),
                                                             encoding="utf-8")
    groups = [dict(split="train", condition="iid_normal", oof={"kind": "strict_outer_fold_v1"}),
              dict(split="val", condition="iid_normal"), dict(split="test", condition="low_light")]
    (root / "strict_bank/groups.json").write_text(json.dumps(groups), encoding="utf-8")
    return root


def test_report_passes_a_clean_run_and_records_best_stage_per_model(tmp_path):
    summary = build(_root(tmp_path))
    assert summary["gate_passed"], [k for k, v in summary["checks"].items() if not v]
    assert summary["production"]["best_epoch"] == 2 and summary["production"]["best_stage"] == "head"
    assert [f["best_stage"] for f in summary["folds"]] == ["finetune"] * 3
    assert summary["pooled_heldout"]["strict"]["groups"] == 1440
    write(summary, tmp_path / "out")
    rows = list(csv.DictReader((tmp_path / "out/recognizer_epochs.csv").read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 32 and sum(int(r["best"]) for r in rows) == 4
    assert len(list(csv.DictReader((tmp_path / "out/recognizer_per_class.csv").read_text(encoding="utf-8").splitlines()))) == 4 * 2 * 6


def test_report_fails_the_gate_when_a_fold_trains_on_its_heldout_object(tmp_path):
    summary = build(_root(tmp_path, leak=True))
    assert not summary["gate_passed"] and not summary["checks"]["fold_0_trains_on_train_minus_heldout"]
