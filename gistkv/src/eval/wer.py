"""WER via Whisper large-v3 (EVALS "Quality grid" -> WER).

Whisper large-v3 transcription vs. input text, standard whisper English text
normalization. For long audio, transcribe per `segment_s` (default 30s) chunk
then pool, so segment-level failures are visible.

FAIL LOUD (EVALS Rule 12): if the checkpoint will not load or a chunk cannot be
transcribed, an exception is raised -- never a silent None or a fabricated WER.
"""
import numpy as np
import torch
import jiwer

from .pins import get_pin

_MODEL = None
_PROC = None
_NORM = None
_DEVICE = None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load():
    """Lazy singleton: whisper model + processor + English normalizer."""
    global _MODEL, _PROC, _NORM, _DEVICE
    if _MODEL is not None:
        return
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    pin = get_pin("wer")
    _DEVICE = _device()
    dtype = torch.float16 if _DEVICE == "cuda" else torch.float32
    _PROC = AutoProcessor.from_pretrained(pin["hf_id"], revision=pin["revision"])
    _MODEL = AutoModelForSpeechSeq2Seq.from_pretrained(
        pin["hf_id"], revision=pin["revision"], dtype=dtype
    ).to(_DEVICE).eval()
    mapping = getattr(_PROC.tokenizer, "english_spelling_normalizer", None)
    if mapping is None:
        raise RuntimeError(
            "Whisper tokenizer has no english_spelling_normalizer; cannot build "
            "the pinned EnglishTextNormalizer (EVALS requires standard whisper norm)."
        )
    _NORM = EnglishTextNormalizer(mapping)


def _to_16k_mono(wav, sr):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav


def _transcribe(chunk):
    """Transcribe one <=30s 16k mono chunk -> raw text."""
    feats = _PROC(
        chunk, sampling_rate=16000, return_tensors="pt"
    )
    input_features = feats.input_features.to(_DEVICE, _MODEL.dtype)
    kwargs = {}
    if "attention_mask" in feats:
        kwargs["attention_mask"] = feats.attention_mask.to(_DEVICE)
    with torch.no_grad():
        ids = _MODEL.generate(
            input_features,
            language="en",
            task="transcribe",
            **kwargs,
        )
    return _PROC.batch_decode(ids, skip_special_tokens=True)[0]


def _wer(ref_norm, hyp_norm):
    """jiwer WER on already-normalized strings. Empty ref -> fail loud."""
    if not ref_norm.strip():
        raise ValueError("Empty reference after normalization; cannot compute WER.")
    return float(jiwer.wer(ref_norm, hyp_norm if hyp_norm.strip() else " "))


def compute_wer(wav, sr, reference_text, segment_s=30):
    """WER of Whisper-large-v3 transcription vs reference_text.

    Returns dict:
      wer_pooled   -- WER of the concatenated per-chunk hypotheses vs the full
                      reference (the honest headline number).
      wer_segments -- list of per-chunk dicts {start, end, wer, hyp, n_ref_words}.
                      Per-chunk reference is a contiguous slice of the normalized
                      reference words, split proportionally to chunk audio duration
                      (DOCUMENTED approximation: no forced aligner available, so
                      per-segment WER surfaces catastrophic chunk failures rather
                      than being a token-exact per-segment score).
    """
    _load()
    wav = _to_16k_mono(wav, sr)
    step = int(round(segment_s * 16000))
    n = len(wav)
    starts = list(range(0, max(n, 1), step)) if n > 0 else [0]

    ref_norm = _NORM(reference_text)
    ref_words = ref_norm.split()
    if not ref_words:
        raise ValueError("Reference text is empty after normalization.")

    chunks = [(s, min(s + step, n)) for s in starts]
    hyps_norm = []
    seg_meta = []
    for (s, e) in chunks:
        raw = _transcribe(wav[s:e])
        hn = _NORM(raw)
        hyps_norm.append(hn)
        seg_meta.append({"start": s / 16000.0, "end": e / 16000.0, "hyp": hn})

    # pooled: concat hypotheses vs full reference
    pooled_hyp = " ".join(h for h in hyps_norm if h)
    wer_pooled = _wer(ref_norm, pooled_hyp)

    # per-segment: split ref words proportionally to chunk duration
    total_dur = sum(e - s for (s, e) in chunks)
    wer_segments = []
    cursor = 0
    for i, (s, e) in enumerate(chunks):
        frac = (e - s) / total_dur if total_dur > 0 else 1.0 / len(chunks)
        take = int(round(frac * len(ref_words)))
        if i == len(chunks) - 1:
            take = len(ref_words) - cursor  # last chunk absorbs the remainder
        take = max(0, take)
        ref_slice = " ".join(ref_words[cursor:cursor + take])
        cursor += take
        n_ref = len(ref_slice.split())
        seg_wer = _wer(ref_slice, seg_meta[i]["hyp"]) if n_ref > 0 else float("nan")
        wer_segments.append({
            "start": seg_meta[i]["start"],
            "end": seg_meta[i]["end"],
            "wer": seg_wer,
            "hyp": seg_meta[i]["hyp"],
            "n_ref_words": n_ref,
        })

    return {"wer_pooled": wer_pooled, "wer_segments": wer_segments}
