"""UTMOS naturalness predictor (EVALS.md §"P5 statistics" -> UTMOS).

A perceptual proxy that TTS papers report alongside WER/SIM. Backend pinned in
PINS.json["utmos"]: SpeechMOS `utmos22_strong` via torch.hub at a fixed tag. UTMOS22
was trained on short utterances, so long audio is scored per `segment_s` chunk and
averaged; the curve exposes late-generation degradation.

FAIL LOUD (EVALS Rule 12): load / scoring failures raise.
"""
import numpy as np
import torch

from .pins import get_pin

_MODEL = None
_DEVICE = None


def _load():
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return
    pin = get_pin("utmos")
    if pin["backend"] != "torch.hub":
        raise RuntimeError(f"Unexpected utmos backend pin: {pin['backend']}")
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL = torch.hub.load(pin["repo"], pin["entry"], trust_repo=True).to(_DEVICE).eval()


def _to_16k_mono(wav, sr):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav


def compute_utmos(wav, sr, segment_s=None, min_s=1.0):
    """Returns dict(utmos, utmos_curve): mean over chunks + per-chunk list."""
    _load()
    pin = get_pin("utmos")
    segment_s = segment_s or pin["segment_s"]
    wav = _to_16k_mono(wav, sr)
    step, n = int(segment_s * 16000), len(wav)
    curve = []
    for s in range(0, n, step):
        e = min(s + step, n)
        if (e - s) < min_s * 16000:
            continue
        x = torch.tensor(wav[s:e], device=_DEVICE).unsqueeze(0)
        with torch.no_grad():
            score = float(_MODEL(x, 16000).squeeze().item())
        curve.append({"start": s / 16000.0, "end": e / 16000.0, "utmos": score})
    if not curve:
        raise ValueError(f"Audio too short to score UTMOS (need >= {min_s}s).")
    return {"utmos": float(np.mean([c["utmos"] for c in curve])), "utmos_curve": curve}
