"""Methodology-v2 diagnostic: split the Full BC regression into training features and teacher.

Trains Full BC with the run's BC config and seeds on {shared-embedding OOF, strict OOF} training
features x {cost-free, cost-aware} one-step teachers, then replays every model on validation and
the development benchmark under the run's frozen rule. Nothing here is selected or frozen, no
pipeline stage is touched, and the final test is never read.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_RUN = Path("D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v2_20261019")
FEATURES = {"shared": "bank", "strict": "strict_bank"}


def run_ablation(banks, benchmark_bank, protocol, costs, seeds, training, output_dir):
    """banks: features name -> FeatureBank (train and val splits). Returns the summary dict."""
    from evaluation.robustness import _metrics, _save_rows
    from policy.offline import OfflineEpisode, generate_demonstrations, run_episode
    from policy.pipeline import write_json
    from policy.train_bc import LearnedBCPolicy, train_bc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cells, records = [], []
    for features, bank in banks.items():
        for cost in costs:
            name = f"bc_{features}_cost{cost:g}"
            teacher = replace(protocol, cost_weight=float(cost))
            data = {split: generate_demonstrations(bank.for_split(split), teacher) for split in ("train", "val")}
            actions = np.bincount(data["train"]["actions"], minlength=6).tolist()
            runs = []
            for seed in seeds:
                run = train_bc(data["train"], data["val"], output_dir / name / f"seed_{seed}", variant="full", seed=seed,
                               config=dict(training), identity=dict(stage="bc_teacher_ablation", features=features,
                                                                    teacher_cost_weight=float(cost),
                                                                    bank_fingerprint=bank.fingerprint))
                runs.append(dict(seed=seed, best_epoch=run["best_epoch"], val_agreement=run["val_agreement"],
                                 best_checkpoint_sha256=run["best_checkpoint_sha256"]))
                policy = LearnedBCPolicy(output_dir / name / f"seed_{seed}" / "best.pt")
                for split in ("val", "test"):
                    selected = benchmark_bank.for_split(split)
                    for index in range(len(selected.groups)):
                        record = run_episode(OfflineEpisode(selected, index, protocol), policy)
                        record.update(method=name, policy_seed=seed)
                        records.append(record)
            cells.append(dict(method=name, features=features, teacher_cost_weight=float(cost), teacher=asdict(teacher),
                              train_states=int(len(data["train"]["actions"])), train_action_counts=actions,
                              stop_share=actions[-1] / max(1, sum(actions)), runs=runs))
            print(f"ABLATION {name}: {cells[-1]['train_states']} states, STOP share {cells[-1]['stop_share']:.3f}", flush=True)
    reports = _metrics(records, protocol.stop_threshold)
    for name, rows in reports.items():
        _save_rows(output_dir, name, rows)
    summary = dict(state="COMPLETE", diagnostic="BC features x teacher ablation; not used for any selection",
                   protocol=asdict(protocol), seeds=list(seeds), training=dict(training), cells=cells,
                   final_test_read=False, **reports)
    write_json(output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--costs", type=float, nargs="+", default=[0.0, 0.05])
    args = parser.parse_args()
    from policy.feature_bank import load_feature_bank
    from policy.offline import ShiftProtocol

    root = args.run_root
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    frozen = json.loads((root / "benchmark" / "selection_frozen.json").read_text(encoding="utf-8"))
    protocol = ShiftProtocol(**frozen["protocol"])
    banks = {name: load_feature_bank(root / directory) for name, directory in FEATURES.items()}
    output = args.output_dir or root / "diagnostics" / "bc_teacher_ablation"
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} is not empty; use a new output directory")
    summary = run_ablation(banks, banks["shared"], protocol, args.costs, cfg["seeds"], cfg["bc"]["training"], output)
    print(json.dumps([{k: c[k] for k in ("method", "train_states", "stop_share")} for c in summary["cells"]], indent=1))


if __name__ == "__main__":
    main()
