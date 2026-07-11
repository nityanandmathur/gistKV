"""Quality-grid orchestrator (EVALS "Quality grid").

run_quality_grid computes WER / spksim / SIG-MOS / prosody per item, pools across
items, and writes metrics.json using EVALS field names.

Item schema (list of dicts), paired positionally with wav_paths:
    {
      "item_id":        str (optional; defaults to index),
      "reference_text": str,     # for WER
      "ref_wav":        path,    # speaker reference clip, for spksim
    }
wav_paths[i] is the generated audio for items[i]. All audio is resampled to `sr`.

FAIL LOUD (EVALS Rule 12): a missing field or a metric that cannot be computed
raises; nothing is silently skipped or fabricated.
"""
import json
import os

import numpy as np
import soundfile as sf
import librosa

from .pins import load_pins
from .wer import compute_wer
from .spksim import compute_spksim
from .sigmos import compute_sigmos
from .prosody import compute_prosody


def _load(path, target_sr):
    wav, file_sr = sf.read(path)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != target_sr:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=target_sr)
    return wav


def _pool_curve(curves):
    """Element-wise mean over per-item curves, truncated to the shortest length."""
    curves = [c for c in curves if len(c)]
    if not curves:
        return []
    L = min(len(c) for c in curves)
    arr = np.array([c[:L] for c in curves], dtype=float)
    return [float(x) for x in np.nanmean(arr, axis=0)]


def run_quality_grid(items, wav_paths, sr, arm_name, out_json):
    if len(items) != len(wav_paths):
        raise ValueError(f"items ({len(items)}) and wav_paths ({len(wav_paths)}) length mismatch.")
    if not items:
        raise ValueError("No items to evaluate.")

    per_item = []
    for i, (item, gen_path) in enumerate(zip(items, wav_paths)):
        if "reference_text" not in item:
            raise KeyError(f"item {i} missing 'reference_text'")
        if "ref_wav" not in item:
            raise KeyError(f"item {i} missing 'ref_wav' (speaker reference clip)")
        item_id = item.get("item_id", i)
        gen = _load(gen_path, sr)
        ref = _load(item["ref_wav"], sr)

        wer = compute_wer(gen, sr, item["reference_text"])
        spk = compute_spksim(gen, ref, sr)
        sig = compute_sigmos(gen, sr)
        pro = compute_prosody(gen, sr)

        per_item.append({
            "item_id": item_id,
            "wer": wer["wer_pooled"],
            "wer_segments": wer["wer_segments"],
            "spksim_avg": spk["spksim_avg"],
            "spksim_late": spk["spksim_late"],
            "spksim_curve": spk["spksim_curve"],
            "sigmos": sig["sigmos_pooled"],
            "prosody_drift": pro["drift"],
        })

    def _mean(key):
        return float(np.mean([pi[key] for pi in per_item]))

    def _drift_mean(feat):
        vals = [pi["prosody_drift"][feat] for pi in per_item]
        return float(np.nanmean(vals))

    metrics = {
        "arm": arm_name,
        "n_items": len(per_item),
        "sr": sr,
        "pins": load_pins(),
        "wer": _mean("wer"),
        "spksim_avg": _mean("spksim_avg"),
        "spksim_late": _mean("spksim_late"),
        "spksim_curve": _pool_curve([pi["spksim_curve"] for pi in per_item]),
        "sigmos": _mean("sigmos"),
        "prosody": {
            "drift": {
                "logf0_mean_z": _drift_mean("logf0_mean_z"),
                "logf0_std_z": _drift_mean("logf0_std_z"),
                "speaking_rate": _drift_mean("speaking_rate"),
                "rms": _drift_mean("rms"),
            }
        },
        "per_item": per_item,
    }

    out_dir = os.path.dirname(os.path.abspath(out_json))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
