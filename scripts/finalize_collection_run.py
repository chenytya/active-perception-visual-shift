"""Finalize data after the renderer process exits; used by run_collection.ps1."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.collection_status import finalize_collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--process-exit-code", type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(finalize_collection(args.output_dir, args.process_exit_code))
