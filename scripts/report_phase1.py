"""Extract compact Phase 1 evidence from the completed robustness benchmark."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_SUMMARY = Path('D:/robot_rl/YCB_Camera_Demo/outputs/robustness_20261012/summary.json')
DEFAULT_OUTPUT = ROOT / 'docs' / 'results' / 'phase1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    from evaluation.phase1_report import write_phase1_evidence
    for name, path in write_phase1_evidence(args.summary, args.output_dir).items():
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
