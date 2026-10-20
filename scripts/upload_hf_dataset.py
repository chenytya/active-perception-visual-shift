"""Upload the staged image-folder dataset (scripts/build_hf_dataset.py) to the Hugging Face Hub.

Requires a prior `huggingface_hub.login()` with a write token. Uses
`upload_large_folder`, which commits in chunks and resumes after interruption.
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_FOLDER = Path("D:/robot_rl/YCB_Camera_Demo/hf_upload/six_view_active_perception")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--name", default="six-view-active-perception", help="repo name under your account")
    parser.add_argument("--public", action="store_true", help="create the repo as public (default private)")
    args = parser.parse_args()
    if not (args.folder / "README.md").is_file():
        raise SystemExit(f"Not a staged dataset folder: {args.folder}")
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.name}"
    url = api.create_repo(repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
    print(f"Repository: {url} ({'public' if args.public else 'private'})", flush=True)
    api.upload_large_folder(repo_id=repo_id, folder_path=str(args.folder), repo_type="dataset")
    files = api.list_repo_files(repo_id, repo_type="dataset")
    print(f"Uploaded: {len(files)} files in https://huggingface.co/datasets/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
