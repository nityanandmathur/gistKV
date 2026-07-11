"""Boundary metric (EVALS "Boundary metric").

For each eviction event timestamp, compute spectral flux and F0 discontinuity in
a +/-100ms window across the event, and compare the distribution *at* events vs a
matched random-timestamp control. Report the effect size (Cohen's d) + the 10
worst events (for the targeted listening check).

FAIL LOUD (EVALS Rule 12): <2 events -> raise (Cohen's d undefined). Genuinely
undefined per-event values (unvoiced windows) are NaN, never fabricated.
"""
import numpy as np
import librosa

_WIN_S = 0.1  # +/-100ms


def _to_mono(wav):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def _mag(seg):
    """Unit-L2-normalized magnitude spectrum of a short segment (fail-soft on empty)."""
    if seg.size < 8:
        return None
    w = np.hanning(seg.size)
    mag = np.abs(np.fft.rfft(seg * w))
    nrm = np.linalg.norm(mag)
    if nrm == 0:
        return None
    return mag / nrm


def _spectral_flux(pre, post):
    """Spectral discontinuity across the boundary: L2 distance of normalized spectra.

    pre/post are resampled to a common length so their rFFT bins align.
    """
    L = min(pre.size, post.size)
    if L < 8:
        return float("nan")
    mp, mq = _mag(pre[-L:]), _mag(post[:L])
    if mp is None or mq is None:
        return float("nan")
    return float(np.linalg.norm(mq - mp))


def _f0(seg, sr):
    """Median F0 (Hz) over a short window via librosa.yin, or NaN if unusable."""
    if seg.size < 512:
        return float("nan")
    fl = min(1024, seg.size)
    try:
        f = librosa.yin(seg, fmin=65.0, fmax=500.0, sr=sr,
                        frame_length=fl, hop_length=max(fl // 4, 1))
    except Exception:
        return float("nan")
    f = f[np.isfinite(f)]
    if f.size == 0:
        return float("nan")
    return float(np.median(f))


def _f0_disc(pre, post, sr):
    """|semitone| F0 jump across the boundary, NaN if either side unvoiced."""
    fp, fq = _f0(pre, sr), _f0(post, sr)
    if not (np.isfinite(fp) and np.isfinite(fq)) or fp <= 0 or fq <= 0:
        return float("nan")
    return float(abs(12.0 * np.log2(fq / fp)))


def _measure(wav, sr, t):
    """(spectral_flux, f0_discontinuity) across a +/-100ms window centered at t."""
    w = int(round(_WIN_S * sr))
    c = int(round(t * sr))
    a, b = max(0, c - w), min(len(wav), c + w)
    pre, post = wav[a:c], wav[c:b]
    if pre.size < 8 or post.size < 8:
        return float("nan"), float("nan")
    return _spectral_flux(pre, post), _f0_disc(pre, post, sr)


def _cohen_d(event, control):
    """Cohen's d between two 1-D samples (NaNs dropped). NaN if underdetermined."""
    e = np.asarray([x for x in event if np.isfinite(x)], dtype=float)
    c = np.asarray([x for x in control if np.isfinite(x)], dtype=float)
    if e.size < 2 or c.size < 2:
        return float("nan")
    s1, s2 = e.var(ddof=1), c.var(ddof=1)
    n1, n2 = e.size, c.size
    pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if pooled == 0:
        return float("nan")
    return float((e.mean() - c.mean()) / pooled)


def compute_boundary(wav, sr, event_times):
    """Effect size of boundary discontinuity at events vs random controls.

    Returns dict(
      n_events, n_controls,
      cohen_d_spectral_flux, cohen_d_f0_discontinuity,
      event_spectral_flux=[...], event_f0_discontinuity=[...],
      control_mean/std for each feature,
      worst_events=[{time, spectral_flux, f0_discontinuity, z_score}] (<=10),
    )
    Controls are oversampled random timestamps (>= max(200, 10*n_events), guarded
    away from real events by +/-100ms) for a stable null (documented).
    """
    wav = _to_mono(wav)
    dur = len(wav) / sr
    ev = [float(t) for t in event_times if 0.0 <= float(t) <= dur]
    if len(ev) < 2:
        raise ValueError(
            f"Need >=2 in-range eviction events for Cohen's d, got {len(ev)}."
        )

    ev_flux = np.array([_measure(wav, sr, t)[0] for t in ev])
    ev_f0 = np.array([_measure(wav, sr, t)[1] for t in ev])

    # matched random-timestamp control (oversampled, guarded away from events)
    rng = np.random.default_rng(0)
    lo, hi = _WIN_S, max(dur - _WIN_S, _WIN_S + 1e-3)
    n_ctrl = max(200, 10 * len(ev))
    ctrl_t, guard = [], _WIN_S
    tries = 0
    while len(ctrl_t) < n_ctrl and tries < 50 * n_ctrl:
        tries += 1
        t = float(rng.uniform(lo, hi))
        if all(abs(t - e) > guard for e in ev):
            ctrl_t.append(t)
    if len(ctrl_t) < 2:
        raise ValueError("Could not draw enough control timestamps (audio too short).")
    ct_flux = np.array([_measure(wav, sr, t)[0] for t in ctrl_t])
    ct_f0 = np.array([_measure(wav, sr, t)[1] for t in ctrl_t])

    def _ms(a):
        a = a[np.isfinite(a)]
        return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))

    cf_mean, cf_std = _ms(ct_flux)
    c0_mean, c0_std = _ms(ct_f0)

    # rank events by combined z relative to the control null
    def _z(v, m, s):
        return (v - m) / s if (np.isfinite(v) and np.isfinite(m) and s and s > 0) else 0.0
    scored = []
    for i, t in enumerate(ev):
        zf = _z(ev_flux[i], cf_mean, cf_std)
        z0 = _z(ev_f0[i], c0_mean, c0_std)
        scored.append({
            "time": t,
            "spectral_flux": float(ev_flux[i]) if np.isfinite(ev_flux[i]) else float("nan"),
            "f0_discontinuity": float(ev_f0[i]) if np.isfinite(ev_f0[i]) else float("nan"),
            "z_score": float(zf + z0),
        })
    worst = sorted(scored, key=lambda d: d["z_score"], reverse=True)[:10]

    return {
        "n_events": len(ev),
        "n_controls": len(ctrl_t),
        "cohen_d_spectral_flux": _cohen_d(ev_flux, ct_flux),
        "cohen_d_f0_discontinuity": _cohen_d(ev_f0, ct_f0),
        "event_spectral_flux": [float(x) if np.isfinite(x) else float("nan") for x in ev_flux],
        "event_f0_discontinuity": [float(x) if np.isfinite(x) else float("nan") for x in ev_f0],
        "control_spectral_flux_mean": cf_mean,
        "control_spectral_flux_std": cf_std,
        "control_f0_discontinuity_mean": c0_mean,
        "control_f0_discontinuity_std": c0_std,
        "worst_events": worst,
    }
