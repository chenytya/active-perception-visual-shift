"""Download shortlisted Objaverse GLBs into a new, separate folder and record their checksums.

Input: a JSON list of {class_name, uid, object_path, bytes, name, author}. Files go to
<bundle>/assets/objaverse_diversity_v3/<uid>.glb; existing files are verified, not re-fetched.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import hf_hub_download

DEFAULT_DEST = Path("D:/robot_rl/YCB_Camera_Demo/assets/objaverse_diversity_v3")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--max-total-mb", type=float, required=True, help="refuse to exceed the approved budget")
    args = parser.parse_args()
    rows = json.loads(args.list.read_text(encoding="utf-8"))
    total = sum(r["bytes"] for r in rows) / 1e6
    if total > args.max_total_mb:
        raise SystemExit(f"Shortlist is {total:.1f} MB, above the approved {args.max_total_mb} MB")
    args.dest.mkdir(parents=True, exist_ok=True)
    receipts = []
    with tempfile.TemporaryDirectory(prefix=".download_", dir=args.dest) as staging:
        for number, row in enumerate(rows, 1):
            target = args.dest / f"{row['uid']}.glb"
            if not target.exists():
                fetched = hf_hub_download("allenai/objaverse", row["object_path"], repo_type="dataset", local_dir=staging)
                shutil.move(fetched, target)
            size = target.stat().st_size
            if size != row["bytes"]:
                raise SystemExit(f"Size mismatch for {row['uid']}: {size} != {row['bytes']}")
            receipts.append(dict(row, source_sha256=sha256(target), source_bytes=size, local_path=target.name))
            print(f"[{number}/{len(rows)}] {row['class_name']:7} {row['uid'][:8]} {size/1e6:6.1f} MB {row['name'][:40]}", flush=True)
    (args.dest / "download_receipt.json").write_text(json.dumps(receipts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Downloaded {len(receipts)} files, {sum(r['source_bytes'] for r in receipts)/1e6:.1f} MB into {args.dest}", flush=True)


if __name__ == "__main__":
    main()
