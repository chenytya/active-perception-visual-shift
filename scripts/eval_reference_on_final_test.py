"""Evaluate an older, long-frozen run (e.g. v4) on the diversity-v3 final test, as a reference.

Answers "does more object diversity help on unseen objects?" with the same 30 untouched
objects: the reference run's own recognizer, temperature, rule and policy checkpoints are
used unchanged; nothing is trained or selected. Requires --allow-final-test, and the final-test
cache prepared by the guarded final stage of the diversity run.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEMO = Path("D:/robot_rl/YCB_Camera_Demo/outputs")
METHODS = ("front_only", "coverage", "fixed_sequence", "oracle", "random", "bc_full", "ppo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEMO / "shift_v4_real_20261013")
    parser.add_argument("--diversity-root", type=Path, default=DEMO / "diversity_v3_run_20261019")
    parser.add_argument("--output-dir", type=Path, default=DEMO / "diversity_v3_run_20261019/final_test_reference_v4")
    parser.add_argument("--allow-final-test", action="store_true")
    args = parser.parse_args()
    if not args.allow_final_test:
        raise SystemExit("Refusing to touch the final test: pass --allow-final-test")
    from evaluation.robustness import _metrics, _save_rows, random_scene_seed
    from evaluation.stop_diagnostics import AlwaysStopPolicy
    from policy.offline import (CoveragePolicy, FixedSequencePolicy, OfflineEpisode, OraclePolicy, RandomPolicy,
                                ShiftProtocol, run_episode)
    from policy.pipeline import file_sha, json_sha, write_json
    from policy.shift_bank import build_final_test_bank
    from policy.shift_pipeline import verify_freeze
    from policy.train_bc import LearnedBCPolicy
    from policy.train_ppo import LearnedPPOPolicy
    from vision.dataset import FINAL_TEST_SPLIT

    verify_freeze(args.diversity_root)          # the diversity run's own final test must already be frozen and done
    if not (args.diversity_root / "final_test" / "complete.json").exists():
        raise SystemExit("Run the diversity final stage first; the reference never precedes it")
    reference = args.reference_root
    frozen_path = reference / "benchmark" / "selection_frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    for key, item in frozen["models"].items():
        if file_sha(item["path"]) != item["sha256"]:
            raise SystemExit(f"Reference checkpoint changed: {key}")
    protocol = ShiftProtocol(**frozen["protocol"])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    bank = build_final_test_bank(args.diversity_root / "final_test_cache", reference / "recognizer" / "best.pt",
                                 reference / "recognizer" / "calibration.json", out / "bank", allow_final_test=True,
                                 device="cuda", frozen_receipt_sha256=file_sha(frozen_path))
    final = bank.for_split(FINAL_TEST_SPLIT, allow_final_test=True)
    method_seeds = [tuple(m) for m in json.loads((reference / "benchmark" / "summary.json").read_text(encoding="utf-8"))["methods"]
                    if m[0] in METHODS]
    policies = {}
    for key, item in frozen["models"].items():
        method, seed = key.rsplit(":", 1)
        if method in ("bc_full", "ppo"):
            policies[method, int(seed)] = LearnedPPOPolicy(item["path"]) if method == "ppo" else LearnedBCPolicy(item["path"])
    policies.update({("front_only", 0): AlwaysStopPolicy(), ("coverage", 0): CoveragePolicy(), ("fixed_sequence", 0): FixedSequencePolicy()})
    records = []
    for method, seed in method_seeds:
        for index, group in enumerate(final.groups):
            env = OfflineEpisode(final, index, protocol)
            chosen = (RandomPolicy(random_scene_seed(seed, group)) if method == "random"
                      else OraclePolicy(env) if method == "oracle" else policies[method, seed])
            record = run_episode(env, chosen, oracle_diagnostics=True)
            record.update(method=method, policy_seed=seed, group_metadata=group)
            records.append(record)
    reports = _metrics(records, protocol.stop_threshold, paired_splits=(FINAL_TEST_SPLIT,))
    for name, rows in reports.items():
        _save_rows(out, name, rows)
    summary = dict(state="COMPLETE", benchmark="reference run on the untouched final test (no selection depends on it)",
                   reference_root=str(reference), reference_freeze_sha256=file_sha(frozen_path), protocol=asdict(protocol),
                   episodes=len(records), final_test_groups=len(final.groups), methods=[list(m) for m in method_seeds],
                   recipe_sha256=json_sha(dict(reference=str(reference), freeze=file_sha(frozen_path))), **reports)
    write_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("state", "episodes", "final_test_groups")}, indent=1))


if __name__ == "__main__":
    main()
