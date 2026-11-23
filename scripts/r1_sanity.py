"""R1 Step 1 sanity gate (evaluation/r1_sanity.py) on the frozen methodology-v3 formal run.

Read-only: it trains nothing, selects nothing and never loads the final test. Writes
``sanity.json`` to --output-dir and exits non-zero if any check fails.

    python scripts/r1_sanity.py --config configs/r1_fusion.yaml \
        --formal-run D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020 \
        --output-dir docs/results/r1
"""
import argparse
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r1_fusion.yaml")
    parser.add_argument("--formal-run", type=Path, default=None, help="overrides formal_run in the config")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "results" / "r1")
    args = parser.parse_args(argv)

    import numpy as np
    import yaml

    from evaluation import r1_sanity as s
    from policy.feature_bank import load_feature_bank
    from policy.pipeline import file_sha, write_json

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg.get("track") != "A" or not cfg.get("normal_only"):
        raise SystemExit("R1 Step 1 runs under track A (normal_only: true)")
    root = Path(args.formal_run or cfg["formal_run"])
    art = {key: root / value for key, value in cfg["artifacts"].items()}
    missing = [f"{key}: {path}" for key, path in art.items() if not path.exists()]
    if missing:
        raise SystemExit("Formal-run artifacts not found (pass --formal-run <dir>):\n  " + "\n  ".join(missing))
    tol = cfg["sanity"]
    cost_weight = float(cfg["movement_cost_weight"])
    report = dict(formal_run=str(root), config_sha256=file_sha(args.config),
                  runtime=dict(python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform()),
                  inputs={}, checks={})

    production = load_feature_bank(art["production_bank"])
    strict = load_feature_bank(art["strict_bank"])
    s.assert_no_final_test(production, "production bank")
    s.assert_no_final_test(strict, "strict bank")
    expected = cfg.get("v3_record", {})
    report["inputs"].update(production_bank_fingerprint=production.fingerprint, strict_bank_fingerprint=strict.fingerprint,
                            matches_v3_record=dict(
                                production=production.fingerprint == expected.get("production_bank_fingerprint"),
                                strict=strict.fingerprint == expected.get("strict_bank_fingerprint")),
                            recognizer_checkpoint_sha256=file_sha(art["recognizer_checkpoint"]),
                            recognizer_calibration_sha256=file_sha(art["recognizer_calibration"]),
                            protocol_selection_sha256=file_sha(art["protocol_selection"]),
                            benchmark_episodes_sha256=file_sha(art["benchmark_episodes"]),
                            benchmark_freeze_sha256=file_sha(art["benchmark_freeze"]))

    # 1. Logit recovery: production head on the production bank's non-train groups (its train rows are v3
    #    out-of-fold probabilities); each fold head on its held-out groups of the strict bank.
    calibration = json.loads(art["recognizer_calibration"].read_text(encoding="utf-8"))
    production_state = s.load_checkpoint_state(art["recognizer_checkpoint"])
    production_rows = s.production_recovery_rows(production.groups)
    recovery = dict(production=dict(s.check_logit_recovery(
        production.probabilities[production_rows], production.embeddings[production_rows],
        production_state[s.FC_WEIGHT], production_state[s.FC_BIAS], calibration["temperature"],
        atol=tol["logit_atol"]), splits=sorted({production.groups[i]["split"] for i in production_rows}),
        excluded_train_groups=len(production.groups) - len(production_rows)))
    records = json.loads(art["fold_records"].read_text(encoding="utf-8"))
    backbone = {}
    for record in records:
        fold = record["outer_fold"]
        directory = art["fold_recognizers"] / f"fold_{fold}"
        if (file_sha(directory / "best.pt") != record["recognizer_checkpoint_sha256"]
                or file_sha(directory / "calibration.json") != record["calibration_sha256"]):
            raise SystemExit(f"fold {fold} recognizer differs from its fold record")
        state = s.load_checkpoint_state(directory / "best.pt")
        rows = [i for i, g in enumerate(strict.groups)
                if g["split"] == "train" and (g.get("oof") or {}).get("outer_fold") == fold]
        recovery[f"fold_{fold}"] = s.check_logit_recovery(
            strict.probabilities[rows], strict.embeddings[rows], state[s.FC_WEIGHT], state[s.FC_BIAS],
            record["temperature"], atol=tol["logit_atol"])
        # 2a. Same backbone tensors as the production recognizer?
        backbone[f"fold_{fold}_vs_production"] = s.compare_backbones(production_state, state)
    report["checks"]["logit_recovery"] = dict(passed=all(r["passed"] for r in recovery.values()), **recovery)

    # 2b. Same embeddings for the same training images?
    embeddings = s.compare_embeddings(production, strict, split="train", atol=tol["embedding_atol"])
    report["checks"]["frozen_backbone"] = dict(
        passed=embeddings["passed"] and all(b["identical"] for b in backbone.values()),
        embeddings=embeddings, checkpoints=backbone,
        note="If this fails, new heads must not be trained on cached embeddings alone (plan Step 1).")

    # 3. Fixed-sequence reproduction under the frozen protocol, on policy_val and dev_test.
    protocol = s.protocol_from_selection(json.loads(art["protocol_selection"].read_text(encoding="utf-8")))
    recorded = s.read_episodes(art["benchmark_episodes"])
    fixed = {}
    for split in ("val", "test"):
        replayed = s.replay_fixed_sequence(production.for_split(split), protocol)
        summary = s.summarize(replayed, cost_weight)
        reference = [r for r in recorded if r["method"] == "fixed_sequence" and r["split"] == split]
        fixed[split] = dict(summary=summary,
                            published=s.compare_to_published(summary, tol["expected_fixed_sequence"][split]),
                            benchmark=s.compare_to_benchmark(replayed, reference, atol=tol["replay_prob_atol"],
                                                             cost_atol=tol["cost_atol"]))
    report["checks"]["fixed_sequence"] = dict(
        protocol=dict(stop_threshold=protocol.stop_threshold, fusion=protocol.fusion, min_views=protocol.min_views,
                      max_views=protocol.max_views),
        passed=all(v["published"]["passed"] and v["benchmark"]["passed"] for v in fixed.values()), **fixed)

    # 4. Re-fusion of every recorded episode (all methods, policy_val and dev_test).
    report["checks"]["refusion"] = s.check_refusion(production, recorded, rule=protocol.fusion,
                                                    atol=tol["replay_prob_atol"])

    report["passed"] = all(check["passed"] for check in report["checks"].values())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "sanity.json", report)
    for name, check in report["checks"].items():
        print(f"{'PASS' if check['passed'] else 'FAIL'}  {name}")
    print(f"{'PASS' if report['passed'] else 'FAIL'}  overall -> {args.output_dir / 'sanity.json'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
