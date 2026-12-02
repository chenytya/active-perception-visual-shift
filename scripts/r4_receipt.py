"""Verify completed R4 stages and write their follow-up checksum receipt."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_receipt(root):
    root = Path(root)
    destination = root / "r4_complete.json"
    if destination.exists():
        raise FileExistsError("A completion receipt already exists; preserve the historical run")
    recipe = json.loads((root / "recipe.json").read_text(encoding="utf-8"))
    prepared = json.loads((root / "prepared.json").read_text(encoding="utf-8"))
    for name, expected in prepared.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha(path) != expected:
            raise ValueError(f"Prepared artifact mismatch: {name}")
    model_count = 0
    for method in recipe["methods"]:
        for seed in recipe["seeds"]:
            directory = root / method / f"seed_{seed}"
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            if summary["state"] != "COMPLETE":
                raise ValueError("Incomplete training")
            if not summary.get("artifacts_sha256"):
                raise ValueError("Missing training checksum receipt")
            for name, expected in summary["artifacts_sha256"].items():
                path = (directory / name).resolve()
                if not path.is_relative_to(directory.resolve()) or sha(path) != expected:
                    raise ValueError(f"Training artifact mismatch: {method}/{seed}/{name}")
            if sha(directory / "best.pt") != summary["best_checkpoint_sha256"]:
                raise ValueError("Best checkpoint mismatch")
            model_count += 1
    episodes = json.loads((root / "episodes.json").read_text(encoding="utf-8"))
    if not episodes or any(r["split"] not in ("val", "test") or r["num_views"] != 4 for r in episodes):
        raise ValueError("Missing or incompatible development episodes")
    keys = {(r["method"], r["policy_seed"], r["split"], r["group_id"]) for r in episodes}
    if len(keys) != len(episodes):
        raise ValueError("Duplicate evaluation episodes")
    populations = {}
    expected = {(m, s) for m in recipe["methods"] for s in recipe["seeds"]}
    expected |= {("random", s) for s in recipe["seeds"]}
    expected |= {("fixed_sequence", 0), ("pair_lookup", 0)}
    for method, seed in expected:
        selected = {(r["split"], r["group_id"]) for r in episodes
                    if r["method"] == method and r["policy_seed"] == seed}
        if not selected or {split for split, _ in selected} != {"val", "test"}:
            raise ValueError("Missing evaluation method or split")
        populations[method, seed] = selected
    if any(value != next(iter(populations.values())) for value in populations.values()):
        raise ValueError("Unmatched evaluation scenes")
    if {(r["method"], r["policy_seed"]) for r in episodes} != expected:
        raise ValueError("Unexpected evaluation method")
    names = ("recipe.json", "prepared.json", "provenance.json", "summary.json", "episodes.json",
             "observed_pair_actions.json", "pair_summary.json", "baselines.json")
    receipt = dict(state="COMPLETE", trained_models=model_count, evaluation_episodes=len(episodes),
                   final_test_evaluated=False, artifacts_sha256={name: sha(root / name) for name in names})
    destination.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(json.dumps(create_receipt(parser.parse_args().run), indent=2))
