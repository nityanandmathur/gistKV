"""Statistics for the P5 evaluation protocol (EVALS.md §"P5 statistics").

Every arm is evaluated on items x seeds. Seeds of the same item are NOT independent
(the text is shared), so confidence intervals use a CLUSTER bootstrap over items:
resample items with replacement, keep all of each sampled item's seeds. With fewer
than two items there is nothing to resample at the item level, so the bootstrap
falls back to i.i.d. resampling of generations and says so (`iid_fallback=True`).

Records are dicts (one per generation, written as JSONL by p5_wer_grid.py) with at
least: arm, item_id, seed, wer, hit_cap. Optional metrics are summarized if present.

FAIL LOUD (EVALS Rule 12): empty inputs and NaN metrics raise; nothing is imputed.
"""
import json
import math
from collections import defaultdict

import numpy as np

N_BOOT = 2000
RUNAWAY_WER = 0.5          # EVALS.md: a generation with WER above this is a runaway
OPTIONAL_METRICS = ("spksim_avg", "spksim_late", "utmos", "kv_mb", "dur_s")


def load_jsonl(paths):
    rows = []
    for p in ([paths] if isinstance(paths, str) else paths):
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def group_by(records, key="arm"):
    out = defaultdict(list)
    for r in records:
        out[r[key]].append(r)
    return dict(out)


def _check(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        raise ValueError("No values to summarize.")
    if not np.isfinite(v).all():
        raise ValueError("Non-finite metric values; fix the run instead of dropping them.")
    return v


def cluster_bootstrap(values, clusters, stat=np.mean, n_boot=N_BOOT, alpha=0.05, seed=0):
    """Point estimate + percentile CI of `stat`, resampling clusters (items).

    Returns dict(point, lo, hi, n, n_clusters, iid_fallback)."""
    v = _check(values)
    c = np.asarray(clusters)
    if c.shape != v.shape:
        raise ValueError(f"values {v.shape} and clusters {c.shape} differ in shape")
    point = float(stat(v))
    uniq = np.unique(c)
    rng = np.random.default_rng(seed)
    iid = len(uniq) < 2
    if iid:
        if v.size < 2:
            return {"point": point, "lo": point, "hi": point, "n": int(v.size),
                    "n_clusters": int(len(uniq)), "iid_fallback": True}
        boots = [stat(v[rng.integers(0, v.size, v.size)]) for _ in range(n_boot)]
    else:
        members = [v[c == u] for u in uniq]
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(members), len(members))
            boots.append(stat(np.concatenate([members[i] for i in pick])))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n": int(v.size),
            "n_clusters": int(len(uniq)), "iid_fallback": bool(iid)}


def p90(x):
    return float(np.quantile(x, 0.9))


def runaway_flags(records, wer_thresh=RUNAWAY_WER):
    """EVALS.md runaway: hit the max_len cap OR WER > wer_thresh."""
    return np.array([bool(r.get("hit_cap", False)) or float(r["wer"]) > wer_thresh for r in records],
                    dtype=float)


def summarize_arm(records, metric="wer", wer_thresh=RUNAWAY_WER, n_boot=N_BOOT, seed=0):
    """Headline numbers for one arm: mean / median / p90 / runaway rate with cluster CIs."""
    if not records:
        raise ValueError("summarize_arm: no records")
    vals = [float(r[metric]) for r in records]
    items = [r["item_id"] for r in records]
    out = {
        "n": len(records),
        "n_items": len(set(items)),
        "std": float(np.std(vals)),
        "mean": cluster_bootstrap(vals, items, np.mean, n_boot, seed=seed),
        "median": cluster_bootstrap(vals, items, np.median, n_boot, seed=seed),
        "p90": cluster_bootstrap(vals, items, p90, n_boot, seed=seed),
        "runaway_rate": cluster_bootstrap(runaway_flags(records, wer_thresh), items, np.mean, n_boot, seed=seed),
    }
    for m in OPTIONAL_METRICS:
        if all(m in r and r[m] is not None for r in records):
            out[m] = cluster_bootstrap([float(r[m]) for r in records], items, np.mean, n_boot, seed=seed)
    return out


def sign_test_p(n_pos, n_neg):
    """Two-sided exact binomial sign test p-value (ties excluded by the caller)."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def paired_delta(recs_a, recs_b, metric="wer", keys=("item_id", "seed"), lower_is_better=True,
                 n_boot=N_BOOT, seed=0):
    """Matched comparison B - A on generations paired by (item, seed).

    Returns the mean delta with an item-cluster CI, the fraction of pairs where B is
    better, and an exact sign-test p-value. Unpaired generations are reported, not used."""
    ka = {tuple(r[k] for k in keys): float(r[metric]) for r in recs_a}
    kb = {tuple(r[k] for k in keys): float(r[metric]) for r in recs_b}
    common = sorted(set(ka) & set(kb))
    if not common:
        raise ValueError("paired_delta: no (item, seed) pairs in common")
    d = np.array([kb[k] - ka[k] for k in common])
    items = [k[0] for k in common]
    better = (d < 0) if lower_is_better else (d > 0)
    worse = (d > 0) if lower_is_better else (d < 0)
    return {
        "n_pairs": len(common),
        "unpaired_a": len(ka) - len(common),
        "unpaired_b": len(kb) - len(common),
        "delta_mean": cluster_bootstrap(d, items, np.mean, n_boot, seed=seed),
        "frac_b_better": float(better.mean()),
        "sign_test_p": sign_test_p(int(better.sum()), int(worse.sum())),
    }


def coverage_report(records, keys=("item_id", "seed")):
    """Which (item, seed) pairs each arm is missing relative to the union of all arms."""
    by_arm = {a: {tuple(r[k] for k in keys) for r in rs} for a, rs in group_by(records).items()}
    union = set().union(*by_arm.values()) if by_arm else set()
    return {a: sorted(union - s) for a, s in by_arm.items()}


def _fmt(ci, digits=3):
    return f"{ci['point']:.{digits}f} [{ci['lo']:.{digits}f}, {ci['hi']:.{digits}f}]"


def markdown_table(summaries, order=None):
    """summaries: {arm: summarize_arm(...)} -> GitHub markdown table (95% CIs in brackets)."""
    arms = order or sorted(summaries)
    extra = [m for m in OPTIONAL_METRICS if all(m in summaries[a] for a in arms)]
    head = ["arm", "n (items)", "mean WER", "median WER", "p90 WER", "runaway rate"] + extra
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for a in arms:
        s = summaries[a]
        row = [a, f"{s['n']} ({s['n_items']})", _fmt(s["mean"]), _fmt(s["median"]), _fmt(s["p90"]),
               _fmt(s["runaway_rate"], 2)] + [_fmt(s[m]) for m in extra]
        lines.append("| " + " | ".join(row) + " |")
    if any(s["mean"]["iid_fallback"] for s in summaries.values()):
        lines.append("")
        lines.append("_Arms with a single item use i.i.d. bootstrap over seeds (no item-level CI)._")
    return "\n".join(lines)
