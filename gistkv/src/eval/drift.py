"""Drift-gap recovery (EVALS "Drift-gap recovery", H3's headline number).

    recovery(m) = (m_P1 - m_P2) / (m_P1 - m_P0)

computed on the long set, with a 1000-resample bootstrap CI over items. The
formula is self-orienting so that larger = better recovery: it is the fraction of
the P1->P0 gap that P2 closes, regardless of whether the metric is higher- or
lower-is-better, as long as P0 is the reference ("good") arm and P1 the degraded
arm. recovery = 1 means P2 fully recovers to P0; recovery = 0 means no recovery.

Inputs are per-item arrays for the three phases, paired by item (equal length).

FAIL LOUD (EVALS Rule 12): unequal lengths or a ~zero P1-P0 gap raise.
"""
import numpy as np

_N_BOOT = 1000


def _recovery(p0, p1, p2):
    denom = p1.mean() - p0.mean()
    if abs(denom) < 1e-12:
        raise ValueError(
            "Drift-gap denominator (mean(P1) - mean(P0)) is ~0; recovery is "
            "undefined (P0 and P1 are indistinguishable)."
        )
    return float((p1.mean() - p2.mean()) / denom)


def drift_gap_recovery(m_P0, m_P1, m_P2, n_boot=_N_BOOT, seed=0):
    """Returns dict(recovery, ci_low, ci_high) with a 1000-resample bootstrap CI.

    m_P0, m_P1, m_P2: per-item metric values (paired across phases, equal length).
    CI is the 2.5/97.5 percentile of the bootstrap recovery distribution.
    """
    p0 = np.asarray(m_P0, dtype=float)
    p1 = np.asarray(m_P1, dtype=float)
    p2 = np.asarray(m_P2, dtype=float)
    if not (p0.shape == p1.shape == p2.shape):
        raise ValueError(
            f"Phase arrays must be paired/equal length: {p0.shape} {p1.shape} {p2.shape}"
        )
    n = p0.shape[0]
    if n < 1:
        raise ValueError("Need >=1 item for drift-gap recovery.")

    point = _recovery(p0, p1, p2)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b0, b1, b2 = p0[idx], p1[idx], p2[idx]
        denom = b1.mean() - b0.mean()
        if abs(denom) < 1e-12:
            continue  # degenerate resample; skip (do not fabricate)
        boots.append((b1.mean() - b2.mean()) / denom)
    if len(boots) < 2:
        raise ValueError("Too few non-degenerate bootstrap resamples for a CI.")
    ci_low, ci_high = (float(x) for x in np.percentile(boots, [2.5, 97.5]))

    return {"recovery": point, "ci_low": ci_low, "ci_high": ci_high, "n_items": n,
            "n_boot_effective": len(boots)}
