"""The gist is TRAINED with the parallel masked forward (gist_attn.py) and SERVED with
the incremental decode (manager.region_decode_step + GistState). If the two disagree,
a trained gate means something different at inference. VoxCPM2 adds a no-RoPE
backbone (residual_lm) and the server evicts whole blocks, so both are covered here,
on a real (tiny, random-weight) MiniCPM attention layer."""
import pytest
import torch

from gistkv.src.cache.gist_state import GistState
from gistkv.src.cache.manager import ThreeRegionCache, region_decode_step
from gistkv.src.train import gist_attn
from gistkv.src.train.gist_attn import _gist_attn_forward, build_gist_masks, build_block_gist_masks, install_gist_attn
from gistkv.tests.unit.tiny import tiny_lm


def _proj(attn, x, P, nh):
    return P(x).view(1, x.size(1), nh, attn.head_dim).transpose(1, 2)


@pytest.mark.parametrize("no_rope", [False, True])
@pytest.mark.parametrize("block", [None, 4])
@pytest.mark.parametrize("gate_scale", [0.0, 1.0])
def test_parallel_gist_equals_incremental_decode(no_rope, block, gate_scale):
    assert gist_attn.MODE == "linear" and gist_attn.GAMMAS == [1.0]
    lm = tiny_lm(no_rope, layers=1)
    attn = lm.layers[0].self_attn
    rope = lm.rope_emb
    Hq, Hkv, d = attn.num_heads, attn.num_key_value_heads, attn.head_dim
    S, A, W = 6, 40, 8
    T = S + A
    g = torch.Generator().manual_seed(0)
    hs = torch.randn(1, T, lm.config.hidden_size, generator=g) * 0.5
    tmask = torch.zeros(1, T)
    tmask[:, :S] = 1
    gate = torch.randn(Hq, d, generator=g) * gate_scale

    install_gist_attn(lm)
    attn.gist_gate.data = gate.view(1, Hq, d).clone()
    win, decay = build_block_gist_masks(tmask, W, block) if block else build_gist_masks(tmask, W)
    attn._gist_enabled, attn._gist_win_mask, attn._gist_decay_mask = True, win, decay
    with torch.no_grad():
        out_par, _ = _gist_attn_forward(attn, hs, rope(torch.arange(T)) if rope is not None else None, True)

        cache = ThreeRegionCache(W, "gist", "absolute", block_size=block)
        gist = GistState(gate.clone(), Hkv, Hq, d, gamma=1.0)
        cache.gist = gist
        cache.evict_callback = lambda k, v: gist.fold(k, v, W)
        cache.set_sink(_proj(attn, hs[:, :S], attn.k_proj, Hkv), _proj(attn, hs[:, :S], attn.v_proj, Hkv))
        outs = []
        for a in range(S, T):
            x = hs[:, a:a + 1]
            outs.append(region_decode_step(cache, _proj(attn, x, attn.q_proj, Hq), _proj(attn, x, attn.k_proj, Hkv),
                                           _proj(attn, x, attn.v_proj, Hkv), rope))
        out_dec = attn.o_proj(torch.cat(outs, 2).transpose(1, 2).reshape(1, A, Hq * d))
    assert cache.n_evicted > 0 and (gist.S is not None)
    err = (out_par[:, S:] - out_dec).abs().max().item()
    assert err < 1e-4, err


def test_gist_actually_changes_output():
    """Guard against a vacuous pass: a non-zero gate must move the output."""
    lm = tiny_lm(layers=1)
    attn = lm.layers[0].self_attn
    T, S = 40, 6
    hs = torch.randn(1, T, lm.config.hidden_size)
    tm = torch.zeros(1, T)
    tm[:, :S] = 1
    install_gist_attn(lm)
    win, decay = build_gist_masks(tm, 8)
    attn._gist_enabled, attn._gist_win_mask, attn._gist_decay_mask = True, win, decay
    with torch.no_grad():
        a, _ = _gist_attn_forward(attn, hs, lm.rope_emb(torch.arange(T)), True)
        attn.gist_gate.data.normal_()
        b, _ = _gist_attn_forward(attn, hs, lm.rope_emb(torch.arange(T)), True)
    assert (a[:, S + 8:] - b[:, S + 8:]).abs().max() > 1e-3
    assert torch.allclose(a[:, :S + 8], b[:, :S + 8])        # nothing evicted yet -> identical


def test_block_masks_pin_the_partial_prompt_block():
    tm = torch.zeros(1, 20)
    tm[:, :5] = 1                                 # prompt 5 -> sink rounds up to 8 (block 4)
    win, decay = build_block_gist_masks(tm, window=4, block_size=4)
    ev = decay[0, 0] > 0
    assert not ev[:, :8].any()                    # positions 5..7 share the prompt block: never evicted
    assert ev[19, 8] and not ev[19, 16]           # query 19 (block 4) keeps blocks >= 4 only
    assert bool(win[0, 0, 19, 7]) and not bool(win[0, 0, 19, 12])
