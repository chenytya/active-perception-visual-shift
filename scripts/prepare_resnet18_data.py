"""Verify RGB images and prepare full-frame ResNet18 training inputs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.dataset import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    manifest = prepare_dataset(args.source_root, args.output_dir, args.image_size)
    print(json.dumps({"status": "COMPLETE", "counts": manifest["counts"],
                      "fingerprint": manifest["fingerprint"],
                      "output_dir": str(args.output_dir.resolve())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
