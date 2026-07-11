"""Toy-tensor unit tests for the three-region cache (task.md global rule #3).

  1. Equivalence: sink+window with W >= seq_len reproduces full causal attention.
  2. Sink always present in the attended set.
  3. RoPE re-index: compacted positions stay bounded (<= S+W-1) under eviction.

Run:  CUDA_VISIBLE_DEVICES="" python gistkv/tests/test_cache_equivalence.py
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from gistkv.src.cache.manager import ThreeRegionCache, region_decode_step
from gistkv.src.cache.positions import apply_rope_single
from voxcpm.modules.minicpm4.config import MiniCPM4Config, RopeScalingConfig
from voxcpm.modules.minicpm4.model import MiniCPMLongRoPE

torch.manual_seed(0)
D = 8          # head_dim (dim used by RoPE)
HQ, HKV = 4, 2 # GQA: 4 query heads, 2 kv heads
L = 24         # sequence length


def make_rope():
    factors = [1.0 + 0.1 * i for i in range(D // 2)]  # length d/2 = 4
    cfg = MiniCPM4Config(
        bos_token_id=1, eos_token_id=2, hidden_size=HQ * D, intermediate_size=64,
        max_position_embeddings=2048, num_attention_heads=HQ, num_hidden_layers=2,
        num_key_value_heads=HKV, rms_norm_eps=1e-5,
        rope_scaling=RopeScalingConfig(type="longrope", long_factor=factors,
                                       short_factor=factors, original_max_position_embeddings=2048),
        vocab_size=0, scale_emb=1.0, dim_model_base=256, scale_depth=1.0, rope_theta=10000.0,
    )
    return MiniCPMLongRoPE(cfg)


def full_attention_ref(q_seq, k_seq, v_seq, rope_emb):
    """Independent reference: rotate at absolute positions, causal SDPA over full seq."""
    pos = torch.arange(q_seq.size(2))
    qr = apply_rope_single(q_seq, pos, rope_emb)
    kr = apply_rope_single(k_seq, pos, rope_emb)
    return F.scaled_dot_product_attention(qr, kr, v_seq, is_causal=True, enable_gqa=True)


def _rand_seq():
    q = torch.randn(1, HQ, L, D, dtype=torch.float32)
    k = torch.randn(1, HKV, L, D, dtype=torch.float32)
    v = torch.randn(1, HKV, L, D, dtype=torch.float32)
    return q, k, v


def _run_region(q, k, v, rope_emb, S, W, mode, position_mode="compact"):
    cache = ThreeRegionCache(window=W, mode=mode, position_mode=position_mode)
    cache.set_sink(k[:, :, :S, :], v[:, :, :S, :])
    outs = []
    q_positions, key_span = [], []
    for i in range(S, L):
        o = region_decode_step(cache, q[:, :, i:i + 1, :], k[:, :, i:i + 1, :], v[:, :, i:i + 1, :], rope_emb)
        outs.append(o)
        q_positions.append(cache.S + cache.win_len - 1)
        key_span.append(cache.occupied)
    return torch.cat(outs, dim=2), cache, q_positions, key_span


def test_equivalence_window_ge_len():
    rope = make_rope()
    q, k, v = _rand_seq()
    ref = full_attention_ref(q, k, v, rope)
    for mode, W, pm in [("sink_window", 1000, "compact"), ("sink_window", 1000, "absolute"),
                        ("full", None, "compact"), ("full", None, "absolute")]:
        out, _, _, _ = _run_region(q, k, v, rope, S=5, W=W, mode=mode, position_mode=pm)
        assert torch.allclose(out, ref[:, :, 5:, :], atol=1e-4, rtol=1e-4), \
            f"{mode}/W={W}/{pm} max err {(out - ref[:, :, 5:, :]).abs().max().item():.2e}"
    print("PASS test_equivalence_window_ge_len (compact & absolute, W>=len == full attention)")


def test_sink_always_present():
    rope = make_rope()
    q, k, v = _rand_seq()
    S, W = 5, 4
    out, cache, q_pos, span = _run_region(q, k, v, rope, S=S, W=W, mode="sink_window")
    assert cache.S == S, "sink must never shrink"
    n_generated = L - S
    assert cache.n_evicted == max(0, n_generated - W), f"evicted {cache.n_evicted}"
    assert cache.win_len == min(n_generated, W)
    # every attended set contained the S sink positions
    assert all(sp >= S for sp in span), "sink must be in every attended set"
    print(f"PASS test_sink_always_present (S={S} pinned, evicted={cache.n_evicted})")


def test_rope_reindex_bounded():
    rope = make_rope()
    q, k, v = _rand_seq()
    S, W = 5, 4
    _, cache, q_pos, span = _run_region(q, k, v, rope, S=S, W=W, mode="sink_window")
    # once the window is full, query position is pinned at S+W-1 (bounded), not L
    assert max(q_pos) == S + W - 1, f"max q_pos {max(q_pos)} should be {S+W-1}"
    assert max(span) == S + W, f"attended span should cap at {S+W}, got {max(span)}"
    assert max(q_pos) < L - 1, "compacted positions must stay below absolute length"
    print(f"PASS test_rope_reindex_bounded (q_pos capped at {S+W-1} << L-1={L-1})")


if __name__ == "__main__":
    test_equivalence_window_ge_len()
    test_sink_always_present()
    test_rope_reindex_bounded()
    print("\nALL CACHE UNIT TESTS PASSED")
