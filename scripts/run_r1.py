"""R1 pipeline (evaluation/r1_stages.py): reliability, select, e1, e2, e3, e4 on the frozen v3 run.

Needs a passed Step 1 gate (``sanity.json`` in --output-dir). ``select`` writes
``selection_frozen.json`` from policy_val only; the evaluation stages read dev_test and refuse to run
without it. Nothing here can load the final test.

    python scripts/run_r1.py --config configs/r1_fusion.yaml \
        --formal-run D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020 \
        --output-dir docs/results/r1 --stage all
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORDER = ("reliability", "select", "e1", "e2", "e3", "e4")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "r1_fusion.yaml")
    parser.add_argument("--formal-run", type=Path, default=None, help="overrides formal_run in the config")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "results" / "r1")
    parser.add_argument("--quality-bank", type=Path, default=None,
                        help="quality_bank.npz from scripts/r1_quality_bank.py (default: <output-dir>/quality_bank.npz)")
    parser.add_argument("--stage", choices=ORDER + ("all", "evaluate"), required=True,
                        help="'evaluate' runs e1-e4; 'all' runs every stage in order")
    args = parser.parse_args(argv)

    import yaml

    from evaluation.r1_data import R1Inputs
    from evaluation.r1_stages import STAGES

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    inputs = R1Inputs(cfg, args.formal_run or cfg["formal_run"], args.output_dir, quality_path=args.quality_bank)
    stages = ORDER if args.stage == "all" else ORDER[2:] if args.stage == "evaluate" else (args.stage,)
    for stage in stages:
        start = time.time()
        STAGES[stage](inputs)
        print(f"{stage:12s} done in {time.time() - start:.1f}s -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
