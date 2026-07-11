"""Prosody consistency / drift proxies (EVALS "Quality grid" -> Prosody consistency).

Per 30s segment:
  - mean & std of log-F0 over voiced frames (librosa.pyin), per-speaker z-scored
    across the whole utterance.
  - a speaking-rate proxy. DOCUMENTED PROXY: no forced aligner is available, so
    instead of syllables/s from alignment we report the voiced-region onset rate
    (contiguous voiced runs per second) -- a crude syllable-nucleus proxy.
  - mean RMS energy.

Drift statistic per feature = |segment value(last 30s) - segment value(first 30s
after warm-up)|. Warm-up handling: with >=3 segments the first segment is treated
as warm-up and the baseline is the second segment; with 2 segments the baseline is
the first; with 1 segment drift = 0.0 (last == first).

FAIL LOUD (EVALS Rule 12): failures raise; genuinely-undefined per-segment values
(a segment with zero voiced frames) are NaN, never a fabricated number.
"""
import numpy as np
import librosa

from .pins import get_pin  # noqa: F401  (prosody uses no pinned checkpoint; import kept for parity)

_HOP = 512
_FRAME = 2048
_FMIN = 65.0    # ~C2
_FMAX = 500.0   # speech upper bound (documented)


def _to_mono(wav):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def _seg_index(frame_times, segment_s):
    return np.floor(frame_times / segment_s).astype(int)


def _drift(values, seg_durations):
    """|last - baseline| with warm-up handling. values: per-segment scalars."""
    v = [x for x in values]
    n = len(v)
    if n == 0:
        raise ValueError("No segments to compute drift over.")
    if n == 1:
        return 0.0
    last = v[-1]
    baseline = v[1] if n >= 3 else v[0]
    return float(abs(last - baseline))


def compute_prosody(wav, sr, segment_s=30):
    """Returns per-segment curves + a per-feature drift subdict.

    dict(
      segments=[{start,end}...],
      logf0_mean_z_curve, logf0_std_z_curve, speaking_rate_curve, rms_curve,
      drift={logf0_mean_z, logf0_std_z, speaking_rate, rms},
    )
    """
    wav = _to_mono(wav)
    if wav.size < _FRAME:
        raise ValueError(f"Audio too short for prosody analysis ({wav.size} samples).")

    # F0 over the whole utterance (consistent frame grid for global z-scoring).
    f0, voiced_flag, _ = librosa.pyin(
        wav, sr=sr, fmin=_FMIN, fmax=_FMAX,
        frame_length=_FRAME, hop_length=_HOP,
    )
    voiced = np.isfinite(f0) & (voiced_flag if voiced_flag is not None else True)
    logf0 = np.full_like(f0, np.nan, dtype=np.float64)
    logf0[voiced] = np.log(f0[voiced])

    # Per-speaker (whole-utterance) z-score of voiced log-F0.
    if voiced.sum() >= 2:
        mu = float(np.nanmean(logf0[voiced]))
        sd = float(np.nanstd(logf0[voiced]))
    else:
        mu, sd = 0.0, 1.0
    if sd == 0.0:
        sd = 1.0
    z = (logf0 - mu) / sd  # NaN where unvoiced

    # RMS on the same hop grid.
    rms = librosa.feature.rms(y=wav, frame_length=_FRAME, hop_length=_HOP)[0]

    n_frames = len(f0)
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=_HOP)
    seg_idx = _seg_index(frame_times, segment_s)
    n_seg = int(seg_idx.max()) + 1

    segments, logf0_mean_z, logf0_std_z, speaking_rate, rms_curve, seg_durs = ([] for _ in range(6))
    for si in range(n_seg):
        m = seg_idx == si
        if not m.any():
            continue
        t0 = float(frame_times[m][0])
        t1 = float(frame_times[m][-1]) + _HOP / sr
        seg_durs.append(t1 - t0)
        segments.append({"start": t0, "end": t1})

        vseg = voiced & m
        if vseg.sum() >= 1:
            zseg = z[vseg]
            logf0_mean_z.append(float(np.mean(zseg)))
            logf0_std_z.append(float(np.std(zseg)))
        else:
            logf0_mean_z.append(float("nan"))
            logf0_std_z.append(float("nan"))

        # voiced-region onset rate: count False->True transitions of voicing
        vbool = voiced[m].astype(int)
        onsets = int(np.sum((vbool[1:] == 1) & (vbool[:-1] == 0)))
        if vbool.size and vbool[0] == 1:
            onsets += 1  # a run starting at the segment edge counts once
        dur = max(t1 - t0, 1e-6)
        speaking_rate.append(onsets / dur)

        rms_curve.append(float(np.mean(rms[m])))

    drift = {
        "logf0_mean_z": _drift(logf0_mean_z, seg_durs),
        "logf0_std_z": _drift(logf0_std_z, seg_durs),
        "speaking_rate": _drift(speaking_rate, seg_durs),
        "rms": _drift(rms_curve, seg_durs),
    }

    return {
        "segments": segments,
        "logf0_mean_z_curve": logf0_mean_z,
        "logf0_std_z_curve": logf0_std_z,
        "speaking_rate_curve": speaking_rate,
        "rms_curve": rms_curve,
        "drift": drift,
    }
