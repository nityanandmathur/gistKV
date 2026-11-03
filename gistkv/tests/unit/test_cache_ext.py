"""P5 cache options. Each test pins down the property the experiment relies on:
the default path is still exact, every option bounds what it claims to bound, and
block mode keeps EXACTLY the positions the nanovllm server keeps."""
import math

import pytest
import torch
import torch.nn.functional as F

from gistkv.src.cache.manager import ThreeRegionCache, region_decode_step
from gistkv.src.cache.kv_quant import fake_quant, bytes_per_value
from gistkv.src.cache.positions import apply_rope_single
from gistkv.src.cache.scored import ScoredCache, scored_decode_step
from gistkv.src.cache.text_evict import TextEvictTracker
from gistkv.src.model.hybrid_attn import install_hybrid_cache, reset_hybrid_caches
from gistkv.tests.unit.tiny import tiny_lm, run_backbone, inputs


def _stock(lm, pre, steps):
    lm.setup_cache(batch_size=1, max_length=256, device="cpu", dtype=torch.float32)
    return run_backbone(lm, pre, steps)


def _hybrid(lm, pre, steps, window, **kw):
    install_hybrid_cache(lm, window=window, position_mode="absolute", **kw)
    reset_hybrid_caches(lm)
    return run_backbone(lm, pre, steps)


@pytest.mark.parametrize("no_rope", [False, True])
def test_default_path_still_lossless(no_rope):
    lm = tiny_lm(no_rope)
    pre, steps = inputs(lm)
    base = _stock(lm, pre, steps)
    hyb = _hybrid(lm, pre, steps, window=10_000, mode="sink_window")
    assert torch.allclose(base, hyb, atol=1e-5)


@pytest.mark.parametrize("no_rope", [False, True])
@pytest.mark.parametrize("policy", ["h2o", "tova"])
def test_scored_cache_lossless_when_budget_covers_everything(no_rope, policy):
    lm = tiny_lm(no_rope)
    pre, steps = inputs(lm)
    base = _stock(lm, pre, steps)
    hyb = _hybrid(lm, pre, steps, window=10_000, mode="scored", policy=policy)
    assert torch.allclose(base, hyb, atol=1e-5)


@pytest.mark.parametrize("policy", ["h2o", "tova"])
def test_scored_cache_respects_budget_and_differs_from_window(policy):
    lm = tiny_lm()
    pre, steps = inputs(lm, N=40)
    scored = _hybrid(lm, pre, steps, window=8, mode="scored", policy=policy)
    c = lm.layers[0].self_attn._region_cache
    assert c.win_len == 8 and c.occupied == 12 + 8 and c.n_evicted == 40 - 8
    win = _hybrid(lm, pre, steps, window=8, mode="sink_window")
    assert not torch.allclose(scored, win, atol=1e-4)       # it really keeps different tokens


def _layer_inputs(T=30, hq=4, hkv=2, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, hq, T, d, generator=g), torch.randn(1, hkv, T, d, generator=g),
            torch.randn(1, hkv, T, d, generator=g))


def test_h2o_keeps_heavy_hitter_and_recent_tokens():
    q, k, v = _layer_inputs()
    k[:, :, 3] = 0
    k[:, :, 3, 0] = 30.0
    q[..., 0] = 1.0                                   # every query loves position 3
    c = ScoredCache(budget=6, policy="h2o", recent=2)
    c.set_sink(k[:, :, :2], v[:, :, :2])
    for t in range(2, 30):
        scored_decode_step(c, q[:, :, t:t + 1], k[:, :, t:t + 1], v[:, :, t:t + 1], None)
    held = c.pos[0, 0].tolist()
    assert 3 in held and {28, 29} <= set(held) and len(held) == 6


def _rope():
    from gistkv.tests.unit.tiny import tiny_config
    from voxcpm.modules.minicpm4.model import MiniCPMLongRoPE
    cfg = tiny_config(hidden=32, heads=4)               # head_dim 8
    return MiniCPMLongRoPE(cfg)


def _reference_masked(q, k, v, rope, keep):
    """Full-history reference: rotate at true positions, attend with keep[t] (bool [T])."""
    T = q.size(2)
    pos = torch.arange(T)
    qr, kr = apply_rope_single(q, pos, rope), apply_rope_single(k, pos, rope)
    outs = []
    for t in range(T):
        m = keep(t)
        outs.append(F.scaled_dot_product_attention(qr[:, :, t:t + 1], kr[:, :, :t + 1][:, :, m[:t + 1]],
                                                   v[:, :, :t + 1][:, :, m[:t + 1]], enable_gqa=True))
    return torch.cat(outs, 2)


def _decode(cache, q, k, v, rope, S):
    cache.set_sink(k[:, :, :S], v[:, :, :S])
    outs = [region_decode_step(cache, q[:, :, t:t + 1], k[:, :, t:t + 1], v[:, :, t:t + 1], rope)
            for t in range(S, q.size(2))]
    return torch.cat(outs, 2)


def test_block_mode_equals_server_mask():
    rope = _rope()
    S, bs, W, T = 5, 4, 6, 40                        # sink rounds up to 8; window_blocks = 2
    q, k, v = _layer_inputs(T)
    sink_end = math.ceil(S / bs) * bs
    wb = math.ceil(W / bs)

    def keep(t):
        j = torch.arange(T)
        return (j < sink_end) | (j // bs > t // bs - wb)
    ref = _reference_masked(q, k, v, rope, keep)[:, :, S:]
    out = _decode(ThreeRegionCache(W, "sink_window", "absolute", block_size=bs), q, k, v, rope, S)
    assert torch.allclose(out, ref, atol=1e-5)


def test_block_mode_retains_exactly_what_nanovllm_retains():
    """Drive nanovllm's real BlockManager.evict_middle and compare retained positions."""
    from nanovllm_voxcpm.engine.block_manager import BlockManager
    from nanovllm_voxcpm.engine.sequence import Sequence
    bs, S, W, steps = 256, 300, 512, 1500
    bm = BlockManager(num_blocks=64, block_size=bs)
    seq = Sequence("s", list(range(S)), bs)
    seq.sink_blocks, seq.window_blocks = math.ceil(S / bs), math.ceil(W / bs)
    bm.allocate(seq)
    cache = ThreeRegionCache(W, "sink_window", "absolute", block_size=bs)
    cache.set_sink(torch.zeros(1, 1, S, 2), torch.zeros(1, 1, S, 2))
    for _ in range(steps):
        # engine: the newest token is appended, then the scheduler prepares its decode step
        seq.append_token(b"x")
        bm.may_append(seq)
        bm.evict_middle(seq)
        cache.append_window(torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2), pos=cache.next_pos())
        p = len(seq) - 1
        n_blocks = len(seq.block_table)          # sink blocks + the most recent logical blocks
        logical_blocks = list(range(seq.sink_blocks)) + list(range(p // bs - (n_blocks - seq.sink_blocks) + 1, p // bs + 1))
        server = {lb * bs + i for lb in logical_blocks for i in range(bs) if lb * bs + i <= p}
        ours = set(range(cache.S)) | set(range(cache.next_pos() - cache.win_len, cache.next_pos()))
        assert ours == server, f"step {p}: {sorted(ours ^ server)[:5]}"


def test_head_windows_equal_explicit_per_head_mask():
    rope = _rope()
    S, T = 4, 30
    hw = [3, 9]
    q, k, v = _layer_inputs(T)
    pos = torch.arange(T)
    qr, kr = apply_rope_single(q, pos, rope), apply_rope_single(k, pos, rope)
    ref = []
    for t in range(S, T):
        heads = []
        for h in range(4):                           # query head h -> kv head h // 2
            w = hw[h // 2]
            m = (pos < S) | ((pos <= t) & (pos > t - w))
            m &= pos <= t
            heads.append(F.scaled_dot_product_attention(qr[:, h:h + 1, t:t + 1], kr[:, h // 2:h // 2 + 1][:, :, m],
                                                        v[:, h // 2:h // 2 + 1][:, :, m]))
        ref.append(torch.cat(heads, 1))
    ref = torch.cat(ref, 2)
    out = _decode(ThreeRegionCache(9, "sink_window", "absolute", head_windows=hw), q, k, v, rope, S)
    assert torch.allclose(out, ref, atol=1e-5)


def test_uniform_head_windows_equal_plain_window_and_bytes_are_per_head():
    rope = _rope()
    q, k, v = _layer_inputs()
    a = _decode(ThreeRegionCache(6, "sink_window", "absolute"), q, k, v, rope, 4)
    c = ThreeRegionCache(6, "sink_window", "absolute", head_windows=[6, 6])
    assert torch.allclose(a, _decode(c, q, k, v, rope, 4), atol=1e-6)
    small = ThreeRegionCache(6, "sink_window", "absolute", head_windows=[2, 6])
    _decode(small, q, k, v, rope, 4)
    assert small.occupied_bytes(2) == 2 * 8 * 2 * ((4 + 2) + (4 + 6))
    assert c.occupied_bytes(2) == 2 * 8 * 2 * 2 * (4 + 6)


@pytest.mark.parametrize("mode,tol", [("fp8", 0.07), ("int8", 0.01), ("int4", 0.2)])
def test_fake_quant_error_matches_bit_width(mode, tol):
    x = torch.randn(2, 2, 50, 64)
    xq = fake_quant(x, mode, group=32)
    rel = ((xq - x).norm() / x.norm()).item()
    assert 0 < rel < tol
    assert torch.allclose(fake_quant(xq, mode, 32), xq, atol=1e-2 * x.abs().max().item())


def test_quant_bytes_and_bad_mode():
    assert bytes_per_value("none", 128) == 2
    assert bytes_per_value("int4", 128, group=32) == pytest.approx(0.5625)
    assert bytes_per_value("fp8", 128) == pytest.approx(1 + 2 / 128)
    with pytest.raises(ValueError):
        fake_quant(torch.zeros(1, 4), "int3")


def test_quantized_cache_changes_output_a_little_and_bytes_shrink():
    q, k, v = _layer_inputs(d=32)
    from gistkv.tests.unit.tiny import tiny_config
    from voxcpm.modules.minicpm4.model import MiniCPMLongRoPE
    rope = MiniCPMLongRoPE(tiny_config(hidden=128, heads=4))   # head_dim 32
    plain = ThreeRegionCache(8, "sink_window", "absolute")
    quant = ThreeRegionCache(8, "sink_window", "absolute", kv_quant="int8")
    a, b = _decode(plain, q, k, v, rope, 4), _decode(quant, q, k, v, rope, 4)
    assert 0 < (a - b).abs().max() < 0.05
    assert quant.occupied_bytes(2) < 0.6 * plain.occupied_bytes(2)


def test_text_evict_drops_only_spoken_text_and_keeps_positions():
    lm = tiny_lm(layers=2)
    pre, steps = inputs(lm, P=20, N=40)
    ref = _hybrid(lm, pre, steps, window=10_000, mode="sink_window")

    # lookback larger than the text -> nothing may be dropped -> identical outputs
    tr = TextEvictTracker(lookback=1000)
    install_hybrid_cache(lm, window=10_000, position_mode="absolute", text_evict=tr)
    lm.layers[0].self_attn._region_cache.text_commit = True
    lm.layers[1].self_attn._region_cache.text_probe = True
    reset_hybrid_caches(lm); tr.reset()
    out = run_backbone(lm, pre, steps)
    assert torch.allclose(out, ref, atol=1e-6) and tr.cutoff == 0

    # lookback 0 with the probe forced to the end of the text -> text dropped, rest kept
    tr = TextEvictTracker(lookback=0, protect_head=3)
    install_hybrid_cache(lm, window=10_000, position_mode="absolute", text_evict=tr)
    c0 = lm.layers[0].self_attn._region_cache
    c0.text_commit = True
    lm.layers[1].self_attn._region_cache.text_probe = True
    reset_hybrid_caches(lm); tr.reset()
    tr.propose = lambda probs, positions: setattr(tr, "proposed", tr.span[1])   # "fully spoken"
    run_backbone(lm, pre, steps)
    assert tr.cutoff == 20 - 1                       # protect_tail=1 keeps the audio-start token
    assert c0.S == 3 + 1 and c0.sink_dropped == 16   # protected head (3) + tail (1) remain
    assert c0.next_pos() == 20 + 40                  # absolute positions are unaffected
