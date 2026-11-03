"""Shared paths for the P5 scripts (no hard-coded /root or /workspace).

ROOT  : repository root (derived from this file's location).
RUNS  : where large run outputs go (wavs, checkpoints, JSONL); $GISTKV_RUNS or ROOT/runs.
DATA  : committed small data (eval sets, text lists).
Importing this also puts ROOT and the vendored sources on sys.path, so the scripts work
whether or not vendor/ is pip-installed.
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "gistkv" / "data"
RUNS = pathlib.Path(os.environ.get("GISTKV_RUNS", ROOT / "runs"))

for p in (ROOT, ROOT / "vendor" / "VoxCPM" / "src", ROOT / "vendor" / "nanovllm-voxcpm"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def run_dir(*parts) -> pathlib.Path:
    d = RUNS.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
