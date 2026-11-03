"""Blinded A/B (CMOS) listening-test kit (EVALS.md §"P5 statistics" -> CMOS).

Long-form clips are too long to rate whole, so each pair is an excerpt taken at the
SAME relative position of both generations (default: the late part, where drift
shows). Side assignment is randomized per pair and kept in a separate key file so
raters are blind. Ratings use the usual -3..+3 scale: positive = RIGHT side better.

analyze_cmos() un-blinds with the key and reports the mean score of system B over A
with a bootstrap CI clustered by pair, plus an exact sign test.
"""
import random

import numpy as np

from .stats import cluster_bootstrap, sign_test_p


def excerpt_window(dur_s: float, length_s: float = 20.0, rel_center: float = 0.75):
    """(start, end) seconds of a `length_s` excerpt centred at `rel_center` of the clip."""
    if dur_s <= length_s:
        return 0.0, dur_s
    c = rel_center * dur_s
    start = min(max(0.0, c - length_s / 2), dur_s - length_s)
    return start, start + length_s


def build_pairs(rows, seed=0):
    """rows: [{pair_id, a_path, b_path}] -> (public, key).

    public: [{pair_id, left, right}]  (what raters see)
    key:    {pair_id: "AB" if left is A else "BA"}  (kept by the experimenter)"""
    rng = random.Random(seed)
    public, key = [], {}
    for r in rows:
        if rng.random() < 0.5:
            public.append({"pair_id": r["pair_id"], "left": r["a_path"], "right": r["b_path"]})
            key[r["pair_id"]] = "AB"
        else:
            public.append({"pair_id": r["pair_id"], "left": r["b_path"], "right": r["a_path"]})
            key[r["pair_id"]] = "BA"
    rng.shuffle(public)
    return public, key


def analyze_cmos(ratings, key, n_boot=2000, seed=0):
    """ratings: [{pair_id, rater_id, score}] with score in [-3, 3], positive = right better.

    Returns the CMOS of B relative to A (positive = B preferred)."""
    b_scores, pairs = [], []
    for r in ratings:
        s = float(r["score"])
        if not -3 <= s <= 3:
            raise ValueError(f"score {s} outside [-3, 3]")
        order = key[r["pair_id"]]
        b_scores.append(s if order == "AB" else -s)   # AB: right is B
        pairs.append(r["pair_id"])
    b = np.array(b_scores)
    return {
        "n_ratings": int(b.size),
        "n_pairs": len(set(pairs)),
        "cmos_b_over_a": cluster_bootstrap(b, pairs, np.mean, n_boot, seed=seed),
        "frac_b_preferred": float((b > 0).mean()),
        "sign_test_p": sign_test_p(int((b > 0).sum()), int((b < 0).sum())),
    }
