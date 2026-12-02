"""Explicit staged R4 handoff runner. Default stage prepares data; never trains by default."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METHODS = {
    "bc_entropy": ("entropy", "none"),
    "bc_gt": ("gt_logprob", "none"),
    "bc_gt_capacity_control": ("gt_logprob", "constant"),
    "bc_gt_pair": ("gt_logprob", "pair"),
    "bc_gt_no_probs": ("gt_logprob", "none"),
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def normal_split(bank, split):
    import numpy as np
    from policy.feature_bank import FeatureBank, ARRAY_SHAPES
    indices = np.asarray([i for i, g in enumerate(bank.groups)
                          if g["split"] == split and g["condition"] == "iid_normal"], dtype=int)
    return FeatureBank([bank.groups[i] for i in indices],
                       **{name: getattr(bank, name)[indices] for name in ARRAY_SHAPES}, manifest=bank.manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bank", type=Path, required=True, help="Existing v3 strict_bank; no image extraction")
    parser.add_argument("--eval-bank", type=Path, required=True, help="Existing v3 production bank")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "train", "evaluate", "all"), default="prepare")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    import numpy as np
    from policy.feature_bank import load_feature_bank
    from policy.offline import ShiftProtocol, OfflineEpisode, FixedSequencePolicy, RandomPolicy, run_episode
    from policy.r4 import (matched_demonstrations, PairLookupPolicy, MovementOnlyPolicy,
                           best_fixed_order, pair_key)
    from policy.train_bc import train_bc, LearnedBCPolicy
    from policy.actions import Action
    from evaluation.bc_report import summarize_episodes
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("seeds must be distinct integers in [0,2**32)")
    train_bank, eval_bank = load_feature_bank(args.train_bank), load_feature_bank(args.eval_bank)
    bank_recipe = train_bank.manifest.get("recipe", {})
    if (bank_recipe.get("kind") != "strict_oof_bank_v1" or
            bank_recipe.get("production_bank_fingerprint") != eval_bank.fingerprint):
        raise ValueError("Use a strict OOF bank and its matching production bank from the same v3 run")
    if any(g.get("oof", {}).get("kind") != "strict_outer_fold_v1"
           for g in train_bank.groups if g["split"] == "train"):
        raise ValueError("Training groups lack strict OOF provenance")
    if any(g["split"] == "final_test" for bank in (train_bank, eval_bank) for g in bank.groups):
        raise ValueError("R4 development accepts banks without final_test groups only")
    train, val = normal_split(train_bank, "train"), normal_split(eval_bank, "val")
    if not train.groups or not val.groups:
        raise ValueError("Missing Normal train/validation groups")
    if args.stage in ("evaluate", "all") and not eval_bank.for_split("test").groups:
        raise ValueError("Missing development test groups")
    # Check across the two independently loaded banks, not just within either one.
    training_ids = {g["instance_id"] for g in train.groups}
    if training_ids & {g["instance_id"] for g in eval_bank.groups if g["split"] != "train"}:
        raise ValueError("Train and evaluation instances overlap")
    for field in ("source_uid", "source_sha256", "geometry_sha256"):
        known = {g[field] for g in train.groups if g.get(field)}
        if known & {g[field] for g in eval_bank.groups if g["split"] != "train" and g.get(field)}:
            raise ValueError(f"Cross-bank identity leakage via {field}")
    # Fixed four observations isolates R4 from R3; every policy also masks learned STOP.
    protocol = ShiftProtocol(stop_threshold=0.0, cost_weight=0.02, max_views=4, fusion="mean", min_views=4)
    code = ("policy/r4.py", "scripts/run_r4.py", "policy/offline.py", "policy/train_bc.py",
            "policy/behavioral_cloning.py", "policy/feature_bank.py", "policy/inference.py",
            "policy/actions.py", "simulation/camera_views.py", "vision/uncertainty.py",
            "evaluation/bc_report.py", "vision/calibration.py")
    recipe = dict(protocol=asdict(protocol), train_bank=train_bank.fingerprint, eval_bank=eval_bank.fingerprint,
                  seeds=args.seeds, epochs=args.epochs, methods=METHODS, final_test_evaluated=False,
                  code_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in code})
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "recipe.json"
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8")) != json.loads(json.dumps(recipe)):
            raise ValueError("R4 recipe differs; use a new output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("Output is nonempty without an R4 recipe")
        write_json(receipt, recipe)
        try:
            revision = subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}",
                                                "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = "unavailable"
        write_json(output / "provenance.json", dict(base_commit=revision, train_path=str(args.train_bank.resolve()),
                                                    eval_path=str(args.eval_bank.resolve()),
                                                    train_bank_recipe=train_bank.manifest.get("recipe")))
    if args.stage in ("prepare", "all"):
        for split, bank in (("train", train), ("val", val)):
            data, diagnostic = matched_demonstrations(bank, protocol)
            for teacher, arrays in data.items():
                np.savez_compressed(output / f"{split}_{teacher}.npz", **arrays)
            write_json(output / f"{split}_teacher_diagnostics.json", diagnostic)
        mean = train.embeddings.reshape(-1, 512).mean(0, dtype=np.float64).astype(np.float32)
        std = np.maximum(train.embeddings.reshape(-1, 512).std(0, dtype=np.float64), 1e-4).astype(np.float32)
        np.savez(output / "normalization.npz", mean=mean, std=std)
        with np.load(output / "train_gt_logprob.npz", allow_pickle=False) as archive:
            lookup = PairLookupPolicy.fit(archive)
        order, value = best_fixed_order(val, protocol)
        write_json(output / "baselines.json", dict(lookup=lookup.table, fallback=lookup.fallback.tolist(),
                   fixed_order=[a.value for a in order], validation_utility=value, selection_split="val_normal"))
        paths = [p for p in output.iterdir() if p.suffix == ".npz"] + [output / "baselines.json"]
        write_json(output / "prepared.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
        print("PREPARED: matched states, two teachers, train-only lookup, validation-selected fixed sequence", flush=True)
    if args.stage in ("train", "evaluate", "all"):
        hashes = json.loads((output / "prepared.json").read_text(encoding="utf-8"))
        for name, digest in hashes.items():
            if hashlib.sha256((output / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed prepared artifact: {name}")
    if args.stage in ("train", "all"):
        with np.load(output / "normalization.npz", allow_pickle=False) as normalization:
            shared = normalization["mean"], normalization["std"]
        for method, (teacher, mode) in METHODS.items():
            data = {}
            for split in ("train", "val"):
                with np.load(output / f"{split}_{teacher}.npz", allow_pickle=False) as archive:
                    data[split] = dict(archive)
            for seed in args.seeds:
                train_bc(data["train"], data["val"], output / method / f"seed_{seed}", variant="full", seed=seed,
                         config=dict(belief_state=method != "bc_gt_no_probs", ambiguity_mode=mode, epochs=args.epochs),
                         identity=dict(experiment="r4", teacher=teacher, r4_recipe=recipe), normalization=shared)
    if args.stage in ("evaluate", "all"):
        baseline = json.loads((output / "baselines.json").read_text(encoding="utf-8"))
        policies = [("fixed_sequence", 0, FixedSequencePolicy(tuple(Action(a) for a in baseline["fixed_order"]))),
                    ("pair_lookup", 0, PairLookupPolicy(baseline["lookup"], baseline["fallback"]))]
        policies += [("random", s, RandomPolicy(s)) for s in args.seeds]
        policies += [(method, s, LearnedBCPolicy(output / method / f"seed_{s}" / "best.pt"))
                     for method in METHODS for s in args.seeds]
        # Only development validation/test. There is deliberately no final-test override.
        records, actions = [], []
        for split in ("val", "test"):
            bank = eval_bank.for_split(split)
            for method, seed, policy in policies:
                for index in range(len(bank.groups)):
                    deployed = policy
                    if method == "random":
                        g = bank.groups[index]
                        scene = f"{seed}:{g['instance_id']}:{g['start_index']}:{g['seed']}"
                        # Same randomized action sequence on paired lighting/occlusion scenes.
                        scene_seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], "little")
                        deployed = RandomPolicy(scene_seed)
                    record = run_episode(OfflineEpisode(bank, index, protocol), MovementOnlyPolicy(deployed))
                    record.update(method=method, policy_seed=seed)
                    records.append(record)
                    history = []
                    for t in record["trace"]:
                        history.append(t["view_id"])
                        if t["action"]:
                            actions.append(dict(method=method, seed=seed, split=split, condition=record["condition"],
                                                pair=pair_key(t["probabilities"], [1, 0, 0, 0, 0, 0]).rsplit(":", 1)[0],
                                                current=t["view_id"], history=sorted(history), action=t["action"]))
        rows = summarize_episodes(records, protocol.stop_threshold)
        for row in rows:
            row["utility"] = row["accuracy"] - protocol.cost_weight * row["mean_cost_normalized"]
        write_json(output / "summary.json", rows)
        write_json(output / "episodes.json", records)
        write_json(output / "observed_pair_actions.json", actions)
        grouped = defaultdict(list)
        for r in records:
            p = np.asarray(r["trace"][0]["probabilities"])
            pair = tuple(sorted(np.argsort(-p, kind="stable")[:2].tolist()))
            grouped[r["method"], r["policy_seed"], r["split"], r["condition"], pair].append(r)
        pair_rows = []
        for (method, seed, split, condition, pair), group in grouped.items():
            transitions = [(t0["prediction"] == r["class_index"], t1["prediction"] == r["class_index"])
                           for r in group for t0, t1 in zip(r["trace"], r["trace"][1:])]
            wrong = sum(not a for a, b in transitions)
            right = sum(a for a, b in transitions)
            pair_rows.append(dict(method=method, seed=seed, split=split, condition=condition, pair=list(pair),
                episodes=len(group), accuracy=float(np.mean([r["prediction"] == r["class_index"] for r in group])),
                corrections=sum(not a and b for a, b in transitions), wrong_opportunities=wrong,
                correction_rate=sum(not a and b for a, b in transitions) / wrong if wrong else None,
                damages=sum(a and not b for a, b in transitions), correct_opportunities=right,
                damage_rate=sum(a and not b for a, b in transitions) / right if right else None))
        write_json(output / "pair_summary.json", pair_rows)
        print("EVALUATED development splits only; final test not evaluated", flush=True)


if __name__ == "__main__":
    main()
