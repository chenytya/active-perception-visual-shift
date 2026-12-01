"""Evaluation-only clairvoyant task-utility ceiling for a completed benchmark (see evaluation/clairvoyant_ceiling.py).

Reads the run's production bank (validation and development benchmark scenes) and the benchmark's
episodes, after the benchmark has completed and frozen every selection. With --allow-final-test it
also reads the guarded final-test bank and episodes (only after the final stage has completed).
Writes ceilings, per-episode gaps and summaries to <run>/analysis/clairvoyant_ceiling/. Nothing
here is used for training or selection.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-final-test", action="store_true")
    args = parser.parse_args()
    from evaluation.clairvoyant_ceiling import ceiling_summary, policy_gaps, scene_ceiling
    from policy.feature_bank import load_feature_bank
    from policy.offline import ShiftProtocol
    from vision.dataset import FINAL_TEST_SPLIT

    root = args.run_root
    if not (root / "benchmark" / "complete.json").exists():
        raise SystemExit("The benchmark must complete (and freeze every selection) before this analysis")
    frozen = json.loads((root / "benchmark" / "selection_frozen.json").read_text(encoding="utf-8"))
    protocol = ShiftProtocol(**frozen["protocol"])
    cost = float(json.loads((root / "benchmark" / "summary.json").read_text(encoding="utf-8"))["utility_cost_weight"])
    sources = [(load_feature_bank(root / "bank"), ("val", "test"), root / "benchmark" / "episodes.jsonl")]
    if args.allow_final_test:
        if not (root / "final_test" / "complete.json").exists():
            raise SystemExit("Run the guarded final stage first")
        final = load_feature_bank(root / "final_test_bank").for_split(FINAL_TEST_SPLIT, allow_final_test=True)
        sources.append((final, None, root / "final_test" / "episodes.jsonl"))
    ceilings, episodes = [], []
    for bank, splits, episode_path in sources:
        for split in splits or (None,):
            selected = bank if split is None else bank.for_split(split)
            ceilings += [scene_ceiling(selected, index, protocol, cost) for index in range(len(selected.groups))]
        episodes += [json.loads(line) for line in episode_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for episode in episodes:
        episode.setdefault("split", episode.get("group_metadata", {}).get("split"))
    rows, summary = policy_gaps(ceilings, episodes, cost)
    out = args.output_dir or root / "analysis" / "clairvoyant_ceiling"
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "scene_ceilings.csv", ceilings)
    _write_csv(out / "episode_gaps.csv", rows)
    _write_csv(out / "policy_gap_summary.csv", summary)
    _write_csv(out / "ceiling_summary.csv", ceiling_summary(ceilings))
    report = dict(label="clairvoyant task-utility ceiling (evaluation only; uses ground truth; not a deployable policy)",
                  protocol=frozen["protocol"], cost_weight=cost, scenes=len(ceilings), episodes=len(rows),
                  final_test_included=bool(args.allow_final_test), ceiling_summary=ceiling_summary(ceilings),
                  policy_gap_summary=[{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in summary])
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["ceiling_summary"], indent=1))


if __name__ == "__main__":
    main()
