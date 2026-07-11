"""Upload generated data + results to a PRIVATE HF repo under nityanandmathur
(task.md rule 5). Token from .env (HF_TOKEN).

  python gistkv/scripts/hf_upload.py               # upload data + results
  python gistkv/scripts/hf_upload.py --what results
"""
import os, sys, argparse
from pathlib import Path

ROOT = Path("/root/gistKV")


def load_token():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN not found in .env")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="nityanandmathur/gistkv-artifacts")
    ap.add_argument("--what", nargs="+", default=["data", "results"], choices=["data", "results"])
    args = ap.parse_args()

    from huggingface_hub import HfApi, create_repo
    token = load_token()
    create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True, token=token)
    api = HfApi(token=token)

    targets = {"data": ROOT / "gistkv" / "data", "results": ROOT / "results"}
    for what in args.what:
        folder = targets[what]
        if not folder.exists():
            print(f"skip {what}: {folder} missing"); continue
        print(f"uploading {folder} -> {args.repo}:{what}/ ...", flush=True)
        api.upload_folder(
            folder_path=str(folder), path_in_repo=what, repo_id=args.repo, repo_type="dataset",
            commit_message=f"gistkv {what} upload",
            ignore_patterns=["**/__pycache__/**", "*.pyc"],
        )
    print(f"DONE -> https://huggingface.co/datasets/{args.repo} (private)")


if __name__ == "__main__":
    main()
