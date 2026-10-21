"""Upload the Parquet staging (scripts/build_hf_parquet.py) to the Hugging Face dataset in one commit.

Uses the login stored by `hf auth login` (never a token in code or arguments). The commit adds
data/*.parquet and the dataset card and removes the earlier per-PNG folders (train/, validation/,
test/), which remain in the repository history. Nothing else in the repository is touched.
"""
import argparse
import json
from pathlib import Path

DEFAULT_FOLDER = Path("D:/robot_rl/YCB_Camera_Demo/hf_upload/six_view_active_perception_parquet")
LEGACY_FOLDERS = ("train", "validation", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--repo-id", default="hahaws777/six-view-active-perception")
    args = parser.parse_args()
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    api = HfApi()
    summary = json.loads((args.folder / "staging_summary.json").read_text(encoding="utf-8"))
    files = ["README.md"] + summary["shards"]
    present = {f.split("/")[0] for f in api.list_repo_files(args.repo_id, repo_type="dataset")}
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(args.folder / name)) for name in files]
    operations += [CommitOperationDelete(path_in_repo=f"{folder}/", is_folder=True) for folder in LEGACY_FOLDERS if folder in present]
    info = api.create_commit(args.repo_id, operations, repo_type="dataset",
                             commit_message=f"Repack as Parquet shards: {summary['images']:,} images in six object roles "
                                            "(adds diversity-v3 and methodology-v3 renders)")
    after = api.list_repo_files(args.repo_id, repo_type="dataset")
    print(json.dumps(dict(commit=info.oid, files=len(after), url=f"https://huggingface.co/datasets/{args.repo_id}"), indent=1))


if __name__ == "__main__":
    main()
