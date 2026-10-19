"""Run the shift-robust v3/v4, diversity-v3 and methodology-v2 experiment stages."""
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
    parser.add_argument('--stage', default='all',
                        help='all (never includes final), one stage, or a comma-separated list in order: prepare, recognizer, '
                             'bank, oof_recognizers, strict_bank, protocol, bc, ppo, benchmark; final runs alone')
    parser.add_argument('--ppo-variant', action='append', default=[],
                        help='with the ppo stage: train only this ppo_variants entry (repeatable; default all)')
    parser.add_argument('--allow-final-test', action='store_true',
                        help='deliberate confirmation required by --stage final; only valid after the benchmark froze every selection')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.status:
        path = args.output_root / 'status.json'
        print(path.read_text(encoding='utf-8') if path.exists() else '{"stage":"NOT_STARTED"}')
        return
    import yaml
    from policy.shift_pipeline import STAGES, run_stages
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.stage == 'final' and not args.allow_final_test:
        raise SystemExit('Refusing to touch the final test: pass --allow-final-test after every selection is frozen')
    if args.allow_final_test and args.stage != 'final':
        raise SystemExit('--allow-final-test is only accepted together with --stage final')
    stages = STAGES if args.stage == 'all' else tuple(part.strip() for part in args.stage.split(','))
    if 'final' in stages and len(stages) > 1:
        raise SystemExit('The final stage runs alone')
    unknown = [stage for stage in stages if stage not in STAGES + ('final',)]
    if unknown:
        raise SystemExit(f'Unknown stage(s): {unknown}')
    if args.ppo_variant and 'ppo' not in stages:
        raise SystemExit('--ppo-variant is only accepted with the ppo stage')
    results = run_stages(args.output_root, cfg, stages, allow_final_test=args.allow_final_test,
                         ppo_variants=args.ppo_variant or None)
    last = results[stages[-1]]
    if isinstance(last, dict) and all(isinstance(v, dict) and 'best_updates' in v for v in last.values()):
        print(json.dumps({name: v['best_updates'] for name, v in last.items()}, indent=2))   # PPO variants
    else:
        print(json.dumps({k: last[k] for k in ('state', 'episodes', 'validation_episodes', 'test_episodes', 'final_test_groups') if k in last}, indent=2))


if __name__ == '__main__':
    main()
