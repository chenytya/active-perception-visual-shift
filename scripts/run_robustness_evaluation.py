"""Run frozen models and matching BC ablations on the full repeated benchmark."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DEFAULT_V2 = Path('D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008')
DEFAULT_BC = Path('D:/robot_rl/YCB_Camera_Demo/outputs/rsi_bc_loop_recovered_20261009/candidates/round1_cost0')
DEFAULT_PPO = Path('D:/robot_rl/YCB_Camera_Demo/outputs/ppo_bc_pilot_20261011')
DEFAULT_OUTPUT = Path('D:/robot_rl/YCB_Camera_Demo/outputs/robustness_20261012')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (('v2-root',DEFAULT_V2),('bc-root',DEFAULT_BC),('ppo-root',DEFAULT_PPO),('output-dir',DEFAULT_OUTPUT)):
        parser.add_argument('--'+name,type=Path,default=default)
    parser.add_argument('--status',action='store_true')
    args = parser.parse_args()
    if args.status:
        path = args.output_dir / 'status.json'
        print(path.read_text(encoding='utf-8') if path.exists() else '{"stage":"NOT_STARTED"}')
        return
    from evaluation.robustness import run_robustness
    result = run_robustness(args.v2_root,args.bc_root,args.ppo_root,args.output_dir)
    print(json.dumps({k:result[k] for k in ('state','episodes','validation_episodes','test_episodes')},indent=2))


if __name__ == '__main__':
    main()
