"""R1 Step 2 headroom diagnostic (evaluation/r1_headroom.py) on the frozen methodology-v3 banks.

Reads only Normal policy_val (production bank) and Normal strict OOF train (strict bank); never the
dev_test or final-test rows. Writes headroom.csv, headroom_subsets.csv and headroom.json to
--output-dir.

    python scripts/r1_headroom.py --config configs/r1_fusion.yaml \
        --formal-run D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020 \
        --output-dir docs/results/r1
"""
import argparse
import csv
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _normal(bank, split: str, *, strict: bool):
    """Normal groups of one split; strict train rows must carry a strict out-of-fold marker."""
    from policy.strict_oof import KIND

    part = bank.for_split(split)
    if strict and any((g.get("oof") or {}).get("kind") != KIND for g in part.groups):
        raise SystemExit(f"strict bank: some {split} groups lack a strict out-of-fold prediction")
    keep = [i for i, g in enumerate(part.groups) if g["condition"] == "iid_normal"]
    if not keep:
        raise SystemExit(f"no Normal {split} groups")
    return part, keep, len(part.groups) - len(keep)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r1_fusion.yaml")
    parser.add_argument("--formal-run", type=Path, default=None, help="overrides formal_run in the config")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "results" / "r1")
    args = parser.parse_args(argv)

    import numpy as np
    import yaml

    from evaluation import r1_headroom as h
    from evaluation.r1_sanity import assert_no_final_test
    from policy.feature_bank import load_feature_bank
    from policy.pipeline import file_sha, write_json

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg.get("track") != "A" or not cfg.get("normal_only"):
        raise SystemExit("R1 Step 2 runs under track A (normal_only: true)")
    root = Path(args.formal_run or cfg["formal_run"])
    paths = {key: root / cfg["artifacts"][key] for key in ("production_bank", "strict_bank")}
    missing = [f"{key}: {path}" for key, path in paths.items() if not path.exists()]
    if missing:
        raise SystemExit("Formal-run banks not found (pass --formal-run <dir>):\n  " + "\n  ".join(missing))
    settings = cfg.get("headroom", {})
    step, resamples, seed = float(settings.get("grid_step", 0.1)), int(settings.get("bootstrap_resamples", 2000)), \
        int(settings.get("bootstrap_seed", 0))

    production, strict = load_feature_bank(paths["production_bank"]), load_feature_bank(paths["strict_bank"])
    assert_no_final_test(production, "production bank")
    assert_no_final_test(strict, "strict bank")
    expected = cfg.get("v3_record", {})
    report = dict(formal_run=str(root), config_sha256=file_sha(args.config),
                  runtime=dict(python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform()),
                  inputs=dict(production_bank_fingerprint=production.fingerprint,
                              strict_bank_fingerprint=strict.fingerprint,
                              matches_v3_record=dict(
                                  production=production.fingerprint == expected.get("production_bank_fingerprint"),
                                  strict=strict.fingerprint == expected.get("strict_bank_fingerprint"))),
                  settings=dict(grid_step=step, uneven_msp_gap=h.UNEVEN_MSP_GAP, bootstrap_resamples=resamples,
                                bootstrap_seed=seed, subsets=len(h.SUBSETS)),
                  datasets={})

    by_k, per_subset = [], []
    for name, bank, split, is_strict in (("policy_val", production, "val", False),
                                         ("strict_train", strict, "train", True)):
        part, keep, dropped = _normal(bank, split, strict=is_strict)
        labels = np.asarray([part.groups[i]["class_index"] for i in keep])
        outcomes = h.subset_outcomes(part.probabilities[keep], labels, grid_step=step)
        rows_k, rows_s = h.summarize(outcomes, dataset=name)
        by_k += rows_k
        per_subset += rows_s
        gap = h.object_bootstrap(h.multi_view_gap(outcomes), [part.groups[i]["instance_id"] for i in keep],
                                 resamples=resamples, seed=seed)
        report["datasets"][name] = dict(split=split, scenes=len(keep), shifted_groups_dropped=dropped,
                                        objects=gap["objects"], gap_any_vs_mean_k2_4=gap,
                                        pooled=next(r for r in rows_k if r["k"] == "2-4"))

    gap = report["datasets"]["policy_val"]["gap_any_vs_mean_k2_4"]["estimate"]
    report["decision"] = dict(
        rule=f"policy_val any_correct - mean over k=2..4: >= {h.PROCEED_GAP} accuracy_lead, "
             f"< {h.PIVOT_GAP} reliability_lead, otherwise borderline",
        policy_val_gap=gap, outcome=h.headroom_decision(gap),
        note="Normal only (track A). The shift headroom is read from the published v3 results "
             "(docs/methodology_v3_result.md); the final call is recorded in docs/r1_fusion.md.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "headroom.csv", by_k)
    _write_csv(args.output_dir / "headroom_subsets.csv", per_subset)
    write_json(args.output_dir / "headroom.json", report)
    for row in by_k:
        print(f"{row['dataset']:13s} k={row['k']:3s} mean {row['mean_accuracy']:.4f}  any {row['any_correct']:.4f}  "
              f"grid {row['grid_linear']:.4f}  conflict {row['conflict_share']:.3f}")
    print(f"decision: {report['decision']['outcome']} (policy_val gap {gap:.4f}) -> {args.output_dir / 'headroom.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
