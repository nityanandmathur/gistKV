"""Merge generation shards into train/val manifests (see gistkv/src/train/manifests.py).

Usage: python gistkv/scripts/p5_merge_manifests.py --in_dir runs/p5/data/teacher \
          --train runs/p5/data/teacher_train.jsonl --val runs/p5/data/teacher_val.jsonl --n_val 12
"""
import argparse
import json

import _paths  # noqa: F401
from gistkv.src.train.manifests import read_shards, split, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default="/dev/null")
    ap.add_argument("--n_val", type=int, default=0)
    ap.add_argument("--exclude", default=None, help="JSONL whose ids must not enter training")
    args = ap.parse_args()
    ex = [json.loads(line)["id"] for line in open(args.exclude)] if args.exclude else []
    tr, va = split(read_shards(args.in_dir), args.n_val, ex)
    write_jsonl(args.train, tr)
    write_jsonl(args.val, va)
    print(f"[merge] {args.in_dir}: train={len(tr)} val={len(va)} excluded={len(ex)}")


if __name__ == "__main__":
    main()
