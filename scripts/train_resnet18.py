"""Train the instance-disjoint six-class recognizer from a prepared RGB cache."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import yaml
    from vision.train import run_training
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs' / 'vision.yaml'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int, help='Checkpoint and stop at an epoch boundary (resume verification)')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    run_training(args.prepared_dir, args.output_dir, config.get('training', {}),
                 device=args.device, resume=args.resume, stop_after_epoch=args.stop_after_epoch)


if __name__ == '__main__':
    main()
