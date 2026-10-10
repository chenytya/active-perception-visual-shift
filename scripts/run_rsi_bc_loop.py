"""Advance one bounded BC improvement round; recurring wakes use this same entry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_V2 = Path('D:/robot_rl/YCB_Camera_Demo/outputs/issue3_bc_oof_v2_20261008')
DEFAULT_OUTPUT = Path('D:/robot_rl/YCB_Camera_Demo/outputs/rsi_bc_loop_recovered_20261009')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-root', type=Path, default=DEFAULT_V2)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--status', action='store_true', help='Read the persisted loop status only')
    mode.add_argument('--pause', action='store_true', help='Block the next round by writing PAUSE')
    mode.add_argument('--recover-from', type=Path, help='Copy verified rounds from the metadata-failed loop; do not train')
    args = parser.parse_args(argv)
    root = args.output_dir.resolve()
    if args.status or args.pause:
        state_path = root / 'loop_state.json'
        if not state_path.is_file():
            parser.error('No initialized loop exists in that directory')
        if args.pause:
            (root / 'PAUSE').write_text('Paused by the user through the local launcher.\n', encoding='utf-8')
        state = json.loads(state_path.read_text(encoding='utf-8'))
        print(json.dumps(dict(state=state, pause_requested=(root / 'PAUSE').exists()),
                         indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.recover_from:
        from policy.rsi_recovery import recover_loop
        state = recover_loop(args.recover_from, root)
    else:
        from policy.rsi_loop import run_next_round
        state = run_next_round(args.v2_root, root)
    print(json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False))
    return 1 if state.get('stage') == 'FAILED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
