"""Build frozen visual features, train BC, then evaluate selected policies."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--recognizer-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs' / 'bc.yaml'))
    parser.add_argument('--device', default='cuda', help='Frozen feature extraction device; BC trains on CPU')
    args = parser.parse_args()
    import yaml
    from policy.feature_bank import build_feature_bank
    from policy.pipeline import run_pipeline
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    recognizer = Path(args.recognizer_dir)
    bank = build_feature_bank(args.prepared_dir, recognizer / 'best.pt', recognizer / 'calibration.json',
                              Path(args.output_dir) / 'feature_bank', device=args.device)
    result = run_pipeline(bank, args.output_dir, config)
    print(f"COMPLETE: {len(result['training_runs'])} BC runs, {result['evaluated_episodes']} matched episodes")
    print(f"Outputs: {Path(args.output_dir).resolve()}")


if __name__ == '__main__':
    main()
