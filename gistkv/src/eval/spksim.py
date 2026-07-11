"""Speaker similarity via WavLM-base+ speaker-verification x-vectors.

EVALS "Quality grid" -> Speaker similarity: cosine sim of WavLM-base+ speaker
embeddings between generated audio and the reference clip.
  spksim_avg   -- over the whole utterance.
  spksim_late  -- over the LAST 30s only (drift-sensitive).
  spksim_curve -- per-30s-segment values (the drift curve).

FAIL LOUD (EVALS Rule 12): checkpoint load / embedding failures raise.
"""
import numpy as np
import torch

from .pins import get_pin

_MODEL = None
_FE = None
_DEVICE = None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load():
    global _MODEL, _FE, _DEVICE
    if _MODEL is not None:
        return
    from transformers import WavLMForXVector, AutoFeatureExtractor

    pin = get_pin("spksim")
    _DEVICE = _device()
    _FE = AutoFeatureExtractor.from_pretrained(pin["hf_id"], revision=pin["revision"])
    _MODEL = WavLMForXVector.from_pretrained(
        pin["hf_id"], revision=pin["revision"]
    ).to(_DEVICE).eval()


def _to_16k_mono(wav, sr):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav


def _embed(wav16k):
    """L2-normalized x-vector for one 16k mono clip. Fail loud on empty input."""
    if wav16k.size < 400:
        raise ValueError(f"Clip too short for WavLM x-vector ({wav16k.size} samples).")
    inp = _FE([wav16k], sampling_rate=16000, return_tensors="pt", padding=True)
    inp = {k: v.to(_DEVICE) for k, v in inp.items()}
    with torch.no_grad():
        emb = _MODEL(**inp).embeddings
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb  # (1, D)


def _cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b).item())


def compute_spksim(gen_wav, ref_wav, sr):
    """Cosine speaker similarity of generated audio vs reference clip.

    Returns dict(spksim_avg, spksim_late, spksim_curve).
    """
    _load()
    gen = _to_16k_mono(gen_wav, sr)
    ref = _to_16k_mono(ref_wav, sr)
    ref_emb = _embed(ref)

    spksim_avg = _cos(_embed(gen), ref_emb)

    seg = 30 * 16000
    n = len(gen)
    curve = []
    for s in range(0, max(n, 1), seg):
        e = min(s + seg, n)
        if e - s < 400:
            continue
        curve.append(_cos(_embed(gen[s:e]), ref_emb))
    if not curve:  # gen shorter than the min clip -> reuse the whole-utterance value
        curve = [spksim_avg]

    # last 30s: the final full segment window (or the whole clip if <30s)
    late_start = max(0, n - seg)
    spksim_late = _cos(_embed(gen[late_start:n]), ref_emb)

    return {
        "spksim_avg": spksim_avg,
        "spksim_late": spksim_late,
        "spksim_curve": curve,
    }
