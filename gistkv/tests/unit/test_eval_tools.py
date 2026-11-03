"""Runaway classifier, length guard, listening kit and head probe."""
import pytest
import torch

from gistkv.src.eval import runaway, listening
from gistkv.src.eval.head_probe import evicted_attention_mass, allocate_head_windows, evicted_mask


def test_repetition_rate_separates_loops_from_prose():
    prose = "it is a truth universally acknowledged that a single man in possession of a good fortune"
    loop = "image of his " * 20
    assert runaway.repetition_rate(prose) == 0.0
    assert runaway.repetition_rate(loop) > 0.8


def test_classify_failure_priority():
    assert runaway.classify_failure({"wer": 0.1, "hit_cap": True}) == "cap_hit"
    assert runaway.classify_failure({"wer": 0.9, "hyp": "image of his " * 20}) == "loop"
    assert runaway.classify_failure({"wer": 0.9, "hyp": "completely different words here"}) == "drift"
    assert runaway.classify_failure({"wer": 0.05, "hyp": "fine"}) == "ok"


def test_length_guard_scales_with_text_and_rejects_bad_ratio():
    a = runaway.length_guard_max_len(900, patches_per_s=6.25, words_per_s=2.5, ratio=1.5)
    b = runaway.length_guard_max_len(1800, patches_per_s=6.25, words_per_s=2.5, ratio=1.5)
    assert a == pytest.approx(3375, abs=1) and b == pytest.approx(2 * a, abs=1)
    with pytest.raises(ValueError):
        runaway.length_guard_max_len(900, 6.25, 2.5, ratio=1.0)


def test_excerpt_window_is_inside_clip():
    s, e = listening.excerpt_window(200.0, 20.0, 0.75)
    assert e - s == pytest.approx(20.0) and 0 <= s and e <= 200
    assert listening.excerpt_window(10.0, 20.0) == (0.0, 10.0)
    s, e = listening.excerpt_window(30.0, 20.0, 0.99)
    assert e == pytest.approx(30.0)


def test_listening_kit_unblinds_correctly():
    rows = [{"pair_id": f"p{i}", "a_path": f"a{i}.wav", "b_path": f"b{i}.wav"} for i in range(40)]
    public, key = listening.build_pairs(rows, seed=3)
    assert {"AB", "BA"} <= set(key.values())                 # both sides used
    assert all(set(p) == {"pair_id", "left", "right"} for p in public)
    # every rater always prefers whichever side holds B -> CMOS must be +2 exactly
    ratings = []
    for p in public:
        b_on_right = p["right"].startswith("b")
        ratings.append({"pair_id": p["pair_id"], "rater_id": "r1", "score": 2 if b_on_right else -2})
    res = listening.analyze_cmos(ratings, key)
    assert res["cmos_b_over_a"]["point"] == pytest.approx(2.0)
    assert res["frac_b_preferred"] == 1.0
    with pytest.raises(ValueError):
        listening.analyze_cmos([{"pair_id": "p0", "rater_id": "r", "score": 5}], key)


def _probe_inputs(L=64, S=8, d=16, window=8):
    """Head 0 attends far back (to the first audio key), head 1 to the newest key."""
    torch.manual_seed(0)
    text_mask = torch.zeros(L)
    text_mask[:S] = 1
    k = torch.randn(2, L, d) * 0.01
    q = torch.zeros(2, L, d)
    k[0, S, 0] = 50.0                      # a single "landmark" early audio key for head 0
    q[0, :, 0] = 1.0
    k[1, :, 1] = torch.arange(L, dtype=torch.float32)   # head 1: logit grows with key index
    q[1, :, 1] = 10.0                                    # -> mass concentrates on the newest keys
    return q, k, text_mask, window


def test_evicted_mass_finds_long_range_head():
    q, k, tm, W = _probe_inputs()
    m = evicted_attention_mass(q, k, tm, W, chunk=16)
    assert m.shape == (2,)
    assert m[0] > 0.9 and m[1] < 0.05


def test_evicted_mask_never_evicts_text_or_recent():
    tm = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0.])
    ev = evicted_mask(tm, window=3)
    assert not ev[:, :2].any()                      # text (sink) never evicted
    assert ev[7, 4] and not ev[7, 5]                # j <= i - W evicted, else kept


def test_allocate_head_windows_meets_budget():
    scores = {("base_lm", 0): [0.9, 0.0], ("base_lm", 1): [0.1, 0.5], ("residual_lm", 0): [0.0, 0.0]}
    alloc = allocate_head_windows(scores, avg_window=384, w_small=256, w_large=1024)
    flat = [w for lm in alloc.values() for layer in lm for w in layer]
    assert sum(flat) / len(flat) <= 384
    assert alloc["base_lm"][0][0] == 1024              # the highest-mass head gets the long window
    with pytest.raises(ValueError):
        allocate_head_windows(scores, avg_window=100, w_small=256, w_large=1024)
