"""Cache image-quality features of every bank view for R1 ``quality_img`` / ``quality_all`` (Step 7).

Reads the renders referenced by the production bank (``source_root`` / ``images`` of every group;
never the final test) and writes ``quality_bank.npz`` aligned with the bank: ``quality [G, 6, Q]``,
``group_ids [G]``, the feature names and the bank fingerprint. Run once on the machine with the renders:

    python scripts/r1_quality_bank.py --formal-run D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020 \
        --output docs/results/r1/quality_bank.npz

If the renders moved, map the recorded roots with ``--root-map OLD=NEW`` (repeatable).
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_quality_bank(bank, root_map: dict[str, str] | None = None):
    """[G, 6, Q] quality features for every group of an already final-test-free bank."""
    import numpy as np

    from vision.quality_features import QUALITY_FEATURES, image_quality, read_rgb

    root_map = root_map or {}
    out = np.zeros((len(bank.groups), 6, len(QUALITY_FEATURES)), dtype=np.float64)
    for g, group in enumerate(bank.groups):
        source = root_map.get(group["source_root"], group["source_root"])
        for v, image in enumerate(group["images"]):
            out[g, v] = image_quality(read_rgb(Path(source) / image))
    return out


def load_quality_bank(path, bank):
    """The cached [G, 6, Q] array reordered to ``bank.groups`` (matched by group_id)."""
    import numpy as np

    data = np.load(path, allow_pickle=False)
    index = {str(gid): i for i, gid in enumerate(data["group_ids"])}
    missing = [g["group_id"] for g in bank.groups if g["group_id"] not in index]
    if missing:
        raise ValueError(f"quality bank lacks {len(missing)} groups, e.g. {missing[0]}")
    return data["quality"][[index[g["group_id"]] for g in bank.groups]], [str(n) for n in data["feature_names"]]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r1_fusion.yaml")
    parser.add_argument("--formal-run", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "results" / "r1" / "quality_bank.npz")
    parser.add_argument("--root-map", action="append", default=[], help="OLD=NEW replacement of a recorded source_root")
    args = parser.parse_args(argv)

    import numpy as np
    import yaml

    from evaluation.r1_sanity import assert_no_final_test
    from policy.feature_bank import load_feature_bank
    from vision.quality_features import QUALITY_FEATURES

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    bank_dir = Path(args.formal_run or cfg["formal_run"]) / cfg["artifacts"]["production_bank"]
    if not bank_dir.exists():
        raise SystemExit(f"production bank not found: {bank_dir}")
    bank = load_feature_bank(bank_dir)
    assert_no_final_test(bank, "production bank")
    root_map = dict(item.split("=", 1) for item in args.root_map)
    quality = build_quality_bank(bank, root_map)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, quality=quality, group_ids=np.array([g["group_id"] for g in bank.groups]),
                        feature_names=np.array(QUALITY_FEATURES), bank_fingerprint=np.array(bank.fingerprint))
    print(f"{len(bank.groups)} groups x 6 views x {len(QUALITY_FEATURES)} features -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
