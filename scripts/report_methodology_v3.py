"""Compact evidence for a completed methodology-v3 run (docs/results/methodology_v3).

Read-only over the run root; nothing here selects anything. Writes:
- recognizer_* (evaluation.recognizer_report), fold_records.json, strict_oof_report.json;
- bc_summary.json (teacher, decision states, per-seed validation agreement and regret);
- ppo_selections.csv/.json (per variant and seed: selected update and its policy_val metrics, plus the
  benchmark's termination shares on policy_val) and ppo_validation_curves.csv;
- termination.csv (termination reasons per method, seed, split and condition);
- the development and validation tables of evaluation.diversity_report, plus the final-test tables
  with --include-final-test (only after the guarded final stage has completed);
- the clairvoyant-ceiling summaries from <run>/analysis/clairvoyant_ceiling, or from
  clairvoyant_ceiling_with_final_test with --include-final-test;
- evidence.json (bank fingerprints, stage receipts, freeze, summary, episode and ceiling hashes).

    python scripts/report_methodology_v3.py --run-root <run> --output-dir docs/results/methodology_v3 [--include-final-test]
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TERMINATIONS = ("policy_stop", "confidence_threshold", "budget_exhausted", "no_legal_action")
CEILING_FILES = ("report.json", "ceiling_summary.csv", "policy_gap_summary.csv")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def termination_rows(episodes):
    """Share of each termination reason and mean views per method, seed, split and condition."""
    counts, views = defaultdict(Counter), defaultdict(list)
    for e in episodes:
        key = (e["method"], e["policy_seed"], e["split"], e["condition"])
        counts[key][e["termination_reason"]] += 1
        views[key].append(e["num_views"])
    rows = []
    for key in sorted(counts, key=lambda k: tuple(map(str, k))):
        total = sum(counts[key].values())
        unknown = set(counts[key]) - set(TERMINATIONS)
        if unknown:
            raise ValueError(f"Unknown termination reasons {unknown} for {key}")
        rows.append(dict(method=key[0], policy_seed=key[1], split=key[2], condition=key[3], episodes=total,
                         **{f"{t}_share": counts[key][t] / total for t in TERMINATIONS},
                         mean_views=sum(views[key]) / total))
    return rows


def bc_summary(root):
    summary = _json(root / "bc/summary.json")
    keep = ("variant", "seed", "best_epoch", "completed_epochs", "early_stopped", "val_loss", "val_agreement",
            "val_oracle_regret", "val_action_counts", "best_checkpoint_sha256")
    return dict(teacher=summary["teacher"], train_states=summary["train_states"], val_states=summary["val_states"],
                train_action_counts=summary["train_action_counts"],
                action_names=summary["runs"][0].get("action_names"),
                runs=[{k: run.get(k) for k in keep} for run in summary["runs"]])


def ppo_tables(root, cfg, terminations):
    on_val = {(r["method"], r["policy_seed"]): r for r in terminations
              if r["split"] == "val" and r["condition"] == "iid_normal"}
    selections, curves = [], []
    for variant, options in cfg["ppo_variants"].items():
        for seed in cfg["seeds"]:
            directory = root / "ppo" / variant / f"seed_{seed}"
            summary = _json(directory / "summary.json")
            metrics = summary["validation_metrics"]
            stop = on_val[(variant, seed)]
            selections.append(dict(variant=variant, init=options["init"], allow_stop=options["allow_stop"], seed=seed,
                                   updates_completed=summary["updates_completed"], best_update=summary["best_update"],
                                   **{f"policy_val_{k}": v for k, v in metrics.items()},
                                   **{f"benchmark_policy_val_{t}_share": stop[f"{t}_share"] for t in TERMINATIONS},
                                   best_checkpoint_sha256=summary["best_checkpoint_sha256"]))
            with open(directory / "metrics.csv", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row["val_accuracy"] not in ("", "None"):
                        curves.append(dict(variant=variant, seed=seed, update=int(row["update"]),
                                           **{k: float(row[k]) for k in row if k.startswith("val_")}))
    return selections, curves


def evidence(root, out_files, ceiling):
    bank = lambda name: dict(fingerprint=_json(root / name / "feature_bank_manifest.json")["fingerprint"],
                             groups=len(_json(root / name / "groups.json")))
    stages = {}
    for receipt in sorted(root.glob("*/complete.json")) + sorted(root.glob("ppo/*/complete.json")):
        stages[str(receipt.parent.relative_to(root)).replace("\\", "/")] = _sha(receipt)
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(
        run_root=str(root), report_commit=commit, config_sha256=_sha(root / "config.json"),
        production_bank=bank("bank"), strict_bank=bank("strict_bank"),
        stage_receipts_sha256=stages,
        benchmark=dict(selection_frozen_sha256=_sha(root / "benchmark/selection_frozen.json"),
                       summary_sha256=_sha(root / "benchmark/summary.json"),
                       episodes_sha256=_sha(root / "benchmark/episodes.jsonl")),
        clairvoyant_ceiling={name: _sha(ceiling / name) for name in ("report.json", "scene_ceilings.csv",
                                                                     "episode_gaps.csv") if (ceiling / name).exists()},
        final_test_evaluated=(root / "final_test" / "complete.json").exists(),
        final_test={name: _sha(root / "final_test" / name) for name in ("summary.json", "episodes.jsonl")
                    if (root / "final_test" / name).exists()},
        files={name: _sha(path) for name, path in sorted(out_files.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-final-test", action="store_true",
                        help="also report the guarded final stage (it must have completed)")
    args = parser.parse_args()
    from evaluation import recognizer_report
    from evaluation.diversity_report import write_report

    root, out = args.run_root, args.output_dir
    if not (root / "benchmark" / "complete.json").exists():
        raise SystemExit("The benchmark has not completed")
    if args.include_final_test and not (root / "final_test" / "complete.json").exists():
        raise SystemExit("The guarded final stage has not completed")
    out.mkdir(parents=True, exist_ok=True)
    cfg = _json(root / "config.json")
    recognizer_report.write(recognizer_report.build(root), out)
    for name in ("fold_records.json", "strict_oof_report.json"):
        shutil.copyfile(root / "strict_bank" / name, out / name)
    shutil.copyfile(root / "benchmark/selection_frozen.json", out / "selection_frozen.json")
    (out / "bc_summary.json").write_text(json.dumps(bc_summary(root), indent=1) + "\n", encoding="utf-8")
    sources = ["benchmark"] + (["final_test"] if args.include_final_test else [])
    episodes = [json.loads(line) for source in sources
                for line in (root / source / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    terminations = termination_rows(episodes)
    _write_csv(out / "termination.csv", terminations)
    selections, curves = ppo_tables(root, cfg, terminations)
    _write_csv(out / "ppo_selections.csv", selections)
    (out / "ppo_selections.json").write_text(json.dumps(selections, indent=1) + "\n", encoding="utf-8")
    _write_csv(out / "ppo_validation_curves.csv", curves)
    write_report(root, out, include_final_test=args.include_final_test)
    ceiling = root / "analysis" / ("clairvoyant_ceiling_with_final_test" if args.include_final_test else "clairvoyant_ceiling")
    for name in CEILING_FILES:
        if (ceiling / name).exists():
            shutil.copyfile(ceiling / name, out / f"ceiling_{name}")
    files = {p.name: p for p in out.iterdir() if p.is_file() and p.name not in ("evidence.json", "README.md")}
    (out / "evidence.json").write_text(json.dumps(evidence(root, files, ceiling), indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(files) + 1} files to {out}")


if __name__ == "__main__":
    main()
