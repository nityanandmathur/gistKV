"""CPU unit tests (pytest). Run from the repo root:  python -m pytest gistkv/tests/unit -q

These tests exercise the REAL vendored code paths (MiniCPM attention, nanovllm block
manager / scheduler) without a GPU or model weights. When the full `voxcpm` /
`nanovllm_voxcpm` packages cannot be imported (no torchaudio, flash-attn, ...), the
package is registered as a bare namespace pointing at the vendored source, so that
light submodules (voxcpm.modules.minicpm4, nanovllm_voxcpm.engine.*) still import
without running the heavy package __init__.
"""
import importlib
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def _ensure_pkg(name, path):
    try:
        importlib.import_module(name)
    except Exception:
        for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[k]
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


_ensure_pkg("voxcpm", ROOT / "vendor/VoxCPM/src/voxcpm")
_ensure_pkg("nanovllm_voxcpm", ROOT / "vendor/nanovllm-voxcpm/nanovllm_voxcpm")
