"""Print privileged recognizer/fusion ceilings and fixed-order replays from a frozen feature bank."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_V2 = Path('D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-root', type=Path, default=DEFAULT_V2)
    parser.add_argument('--output', type=Path, help='Optional JSON destination')
    args = parser.parse_args()
    from evaluation.view_ceilings import diagnose
    from policy.feature_bank import load_feature_bank
    protocol = json.loads((args.v2_root / 'experiment/protocol.json').read_text(encoding='utf-8'))
    bank = load_feature_bank(args.v2_root / 'oof_bank')
    result = diagnose(bank, stop_threshold=protocol['stop_threshold'])
    for name, entry in result.items():
        print(f'\n== {name} ({entry["scenes"]} scenes)')
        print('single view %:', {k: round(100 * v, 2) for k, v in entry['single_view'].items()})
        stop = entry['initial_stop']
        print(f"FRONT auto-stop: {100*stop['stopped_fraction']:.2f}% of scenes, {100*stop['wrong_stopped_fraction']:.2f}% wrong before any policy acts")
        print('all six fused %:', {k: round(100 * v, 2) for k, v in entry['all_six'].items()})
        print('best <=4 subset % (privileged):', {k: {kk: round(100 * vv, 2) for kk, vv in v.items()} for k, v in entry['best_subset'].items()})
        for key, row in entry['fixed_orders'].items():
            print(f"  {key:28} acc={100*row['accuracy']:6.2f} views={row['mean_views']:.2f} cost={row['mean_cost_normalized']:.2f} utility={row['utility']:.4f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(stop_threshold=protocol['stop_threshold'], privileged=True, results=result),
                                          indent=2), encoding='utf-8')
        print(f'\nwrote {args.output}')


if __name__ == '__main__':
    main()
