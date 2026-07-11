"""MOS-predictor proxy via torchaudio SQUIM_SUBJECTIVE (EVALS "Quality grid" -> SIG-MOS).

EVALS permits a pinned MOS-predictor proxy. We use torchaudio.pipelines.
SQUIM_SUBJECTIVE, which predicts a subjective MOS from a signal plus a
non-matching clean reference (NMR). The harness API takes no reference argument,
so each 30s segment is scored with itself as its own NMR (deviation documented in
PINS.json["sigmos"]). Per-30s segment + pooled.

FAIL LOUD (EVALS Rule 12): model load / scoring failures raise.
"""
import numpy as np
import torch

from .pins import get_pin

_MODEL = None
_DEVICE = None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load():
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return
    import torchaudio
    from torchaudio.pipelines import SQUIM_SUBJECTIVE

    pin = get_pin("sigmos")
    if pin["backend"] != "torchaudio.pipelines.SQUIM_SUBJECTIVE":
        raise RuntimeError(f"Unexpected sigmos backend pin: {pin['backend']}")
    if torchaudio.__version__ != pin["torchaudio_version"]:
        # Surface the mismatch loudly rather than silently scoring with a
        # different model than the one pinned.
        raise RuntimeError(
            f"torchaudio {torchaudio.__version__} != pinned "
            f"{pin['torchaudio_version']} for SQUIM_SUBJECTIVE."
        )
    _DEVICE = _device()
    _MODEL = SQUIM_SUBJECTIVE.get_model().to(_DEVICE).eval()


def _to_16k_mono(wav, sr):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav


def _mos(seg16k):
    x = torch.tensor(seg16k, dtype=torch.float32, device=_DEVICE).unsqueeze(0)
    with torch.no_grad():
        out = _MODEL(x, x)  # self as non-matching reference (documented proxy)
    return float(out.squeeze().item())


def compute_sigmos(wav, sr, segment_s=30):
    """Per-30s MOS proxy + pooled mean.

    Returns dict(sigmos_pooled, sigmos_curve) where sigmos_curve is a list of
    {start, end, sigmos} and sigmos_pooled is the mean over segments.
    """
    _load()
    wav = _to_16k_mono(wav, sr)
    step = int(round(segment_s * 16000))
    n = len(wav)
    curve = []
    for s in range(0, max(n, 1), step):
        e = min(s + step, n)
        if e - s < 400:  # SQUIM needs a usable window
            continue
        curve.append({"start": s / 16000.0, "end": e / 16000.0, "sigmos": _mos(wav[s:e])})
    if not curve:
        raise ValueError("Audio too short to score SIG-MOS (need >=~25ms).")
    pooled = float(np.mean([c["sigmos"] for c in curve]))
    return {"sigmos_pooled": pooled, "sigmos_curve": curve}
