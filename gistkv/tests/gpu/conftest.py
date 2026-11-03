"""GPU tests (pytest): need CUDA, the real voxcpm / nanovllm_voxcpm installs and network
access to download openbmb/VoxCPM2 on first run. Skipped automatically otherwise.

    python -m pytest gistkv/tests/gpu -q -x          # experiment E1 (gate before any GPU sweep)
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for p in (ROOT / "vendor/VoxCPM/src", ROOT / "vendor/nanovllm-voxcpm"):
    sys.path.insert(0, str(p))


def pytest_collection_modifyitems(config, items):
    try:
        import torch
        ok = torch.cuda.is_available()
    except Exception:
        ok = False
    if not ok:
        skip = pytest.mark.skip(reason="needs a CUDA GPU")
        here = pathlib.Path(__file__).parent
        for it in items:                      # this hook sees the whole session: only skip GPU tests
            if here in pathlib.Path(str(it.fspath)).parents:
                it.add_marker(skip)


@pytest.fixture(scope="session")
def v2_path():
    from huggingface_hub import snapshot_download
    return snapshot_download("openbmb/VoxCPM2")
