"""End-to-end self-test: run EVERY GistKV quality metric on the real VoxCPM smoke
sample and confirm each yields a real number. FAIL LOUD on any NaN/None.

Run:
    source /root/gistKV/.venv/bin/activate
    export CUDA_VISIBLE_DEVICES=5 HF_HOME=/workspace/.hf_home
    python -m gistkv.src.eval._selftest
"""
import json
import math
import os

import numpy as np
import soundfile as sf

from .wer import compute_wer
from .spksim import compute_spksim
from .sigmos import compute_sigmos
from .prosody import compute_prosody
from .boundary import compute_boundary
from .drift import drift_gap_recovery
from .quality_grid import run_quality_grid

SMOKE = "/tmp/claude-0/-root-gistKV/869e8d20-bfc3-4568-8d1f-21abd7141a0e/scratchpad/smoke.wav"
REF_TEXT = ("The quick brown fox jumps over the lazy dog, and then it keeps on "
            "running through the quiet countryside.")
OUT_DIR = "/tmp/claude-0/-root-gistKV/869e8d20-bfc3-4568-8d1f-21abd7141a0e/scratchpad"


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _require(name, x):
    """FAIL LOUD: a headline metric must be a real finite number."""
    if x is None or not _finite(float(x)):
        raise AssertionError(f"[FAIL-LOUD] metric {name!r} is not a real number: {x!r}")
    print(f"  OK  {name} = {float(x):.6f}")


def main():
    wav, sr = sf.read(SMOKE)
    wav = np.asarray(wav, dtype=np.float32)
    print(f"smoke.wav: {len(wav)/sr:.2f}s @ {sr} Hz, {len(wav)} samples\n")

    print("== WER (whisper-large-v3) ==")
    wer = compute_wer(wav, sr, REF_TEXT)
    print(json.dumps(wer, indent=2))
    _require("wer_pooled", wer["wer_pooled"])

    print("\n== spksim (WavLM-base+-sv, self as reference) ==")
    spk = compute_spksim(wav, wav, sr)
    print(json.dumps(spk, indent=2))
    _require("spksim_avg", spk["spksim_avg"])
    _require("spksim_late", spk["spksim_late"])
    _require("spksim_curve[0]", spk["spksim_curve"][0])

    print("\n== SIG-MOS proxy (SQUIM_SUBJECTIVE, self-NMR) ==")
    sig = compute_sigmos(wav, sr)
    print(json.dumps(sig, indent=2))
    _require("sigmos_pooled", sig["sigmos_pooled"])

    print("\n== prosody ==")
    pro = compute_prosody(wav, sr)
    print(json.dumps(pro, indent=2))
    for k, v in pro["drift"].items():
        _require(f"prosody.drift.{k}", v)

    print("\n== boundary (synthetic events @ 2/4/6s -- no real evictions in smoke) ==")
    bnd = compute_boundary(wav, sr, [2.0, 4.0, 6.0])
    print(json.dumps(bnd, indent=2))
    _require("cohen_d_spectral_flux", bnd["cohen_d_spectral_flux"])
    # f0 cohen d may be NaN if a window is unvoiced -> honest, reported not asserted
    if not _finite(bnd["cohen_d_f0_discontinuity"]):
        print("  NOTE cohen_d_f0_discontinuity is NaN (an event/control window was "
              "unvoiced) -- honest undefined, not fabricated.")
    else:
        print(f"  OK  cohen_d_f0_discontinuity = {bnd['cohen_d_f0_discontinuity']:.6f}")

    print("\n== drift-gap recovery (synthetic paired P0/P1/P2 arrays) ==")
    # P0=good ref, P1=degraded, P2=partial recovery -> recovery ~0.6
    m_P0 = [0.90, 0.88, 0.92, 0.89]
    m_P1 = [0.70, 0.68, 0.72, 0.69]
    m_P2 = [0.82, 0.80, 0.84, 0.81]
    dg = drift_gap_recovery(m_P0, m_P1, m_P2)
    print(json.dumps(dg, indent=2))
    _require("recovery", dg["recovery"])
    _require("ci_low", dg["ci_low"])
    _require("ci_high", dg["ci_high"])

    print("\n== quality_grid orchestrator (1 item, smoke as gen + own reference) ==")
    out_json = os.path.join(OUT_DIR, "metrics_selftest.json")
    items = [{"item_id": "smoke", "reference_text": REF_TEXT, "ref_wav": SMOKE}]
    metrics = run_quality_grid(items, [SMOKE], sr, "selftest_arm", out_json)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_item", "pins")}, indent=2))
    _require("grid.wer", metrics["wer"])
    _require("grid.spksim_avg", metrics["spksim_avg"])
    _require("grid.spksim_late", metrics["spksim_late"])
    _require("grid.sigmos", metrics["sigmos"])
    for k, v in metrics["prosody"]["drift"].items():
        _require(f"grid.prosody.drift.{k}", v)
    print(f"\nwrote {out_json}")

    print("\nALL METRICS PRODUCED REAL NUMBERS END-TO-END.")


if __name__ == "__main__":
    main()
