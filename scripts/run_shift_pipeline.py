"""Run the shift-robust v3 experiment stages (docs/shift_v3_plan.md)."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = Path('D:/robot_rl/YCB_Camera_Demo/outputs/shift_v3_20261013')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'shift_v3.yaml')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--stage', default='all', help='all, or one of prepare, recognizer, bank, protocol, bc, ppo, benchmark')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.status:
        path = args.output_root / 'status.json'
        print(path.read_text(encoding='utf-8') if path.exists() else '{"stage":"NOT_STARTED"}')
        return
    import yaml
    from policy.shift_pipeline import STAGES, run_stages
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    stages = STAGES if args.stage == 'all' else (args.stage,)
    results = run_stages(args.output_root, cfg, stages)
    last = results[stages[-1]]
    print(json.dumps({k: last[k] for k in ('state', 'episodes', 'validation_episodes', 'test_episodes') if k in last}, indent=2))


if __name__ == '__main__':
    main()
