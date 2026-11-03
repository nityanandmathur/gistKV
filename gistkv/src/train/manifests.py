"""Merge sharded generation manifests and split train / val deterministically.

Generation runs one shard per GPU (manifest_shard*.jsonl). Rows are de-duplicated by
id and sorted, the LAST n_val ids become validation, and ids listed in `exclude`
(e.g. the teacher's validation ids when building a DAgger set) never enter training.
"""
import glob
import json
import os


def read_shards(in_dir):
    rows = {}
    for f in sorted(glob.glob(os.path.join(in_dir, "manifest_shard*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    if not rows:
        raise FileNotFoundError(f"no manifest_shard*.jsonl rows under {in_dir}")
    return [rows[k] for k in sorted(rows)]


def split(rows, n_val, exclude_ids=()):
    exclude_ids = set(exclude_ids)
    rows = [r for r in rows if r["id"] not in exclude_ids]
    if n_val >= len(rows) and n_val > 0:
        raise ValueError(f"n_val={n_val} leaves no training rows (have {len(rows)})")
    return (rows[:-n_val], rows[-n_val:]) if n_val else (rows, [])


def write_jsonl(path, rows):
    if path in (None, "", "/dev/null"):
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
