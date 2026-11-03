"""VoxCPM2 gist port on real weights (GPU). Gate for experiments E3/E4."""
import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def v2_model(v2_path):
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    m = VoxCPM2Model.from_local(v2_path, optimize=False, training=True, device="cuda").to("cuda").eval()
    return m


def _fake_batch(m, n_text=40, n_audio=120, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    L = n_text + 1 + n_audio + 1
    P, D = m.patch_size, m.feat_dim
    tt = torch.randint(200, 5000, (1, L), device="cuda", generator=g)
    tm = torch.zeros(1, L, device="cuda")
    tm[:, :n_text + 1] = 1
    tm[:, -1] = 1
    am = 1 - tm
    af = torch.randn(1, L, P, D, device="cuda", generator=g) * am.view(1, L, 1, 1)
    labels = torch.zeros(1, L, dtype=torch.long, device="cuda")
    labels[:, -2] = 1
    return tt, tm, af, am, am.clone(), labels


def test_conditioning_forward_v2_matches_model(v2_model):
    """Our replica of VoxCPM2Model.forward up to dit_hidden must be the model's own mu."""
    from gistkv.src.train.windowed_mask import conditioning_forward_v2
    m = v2_model
    tt, tm, af, am, lm_, labels = _fake_batch(m)
    got = {}
    orig = m.feat_decoder.compute_loss

    def capture(*a, **k):
        got["mu"] = a[1] if len(a) > 1 else k["mu"]
        return orig(*a, **k)
    m.feat_decoder.compute_loss = capture
    try:
        with torch.no_grad():
            m(tt, tm, af, am, lm_, None, labels)
            ours = conditioning_forward_v2(m, tt, tm, af, am)
    finally:
        m.feat_decoder.compute_loss = orig
    ref = got["mu"].view(1, tt.shape[1], -1)
    assert ours.shape == ref.shape
    assert torch.allclose(ours.float(), ref.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("which", ["base_lm", "residual_lm"])
@pytest.mark.parametrize("block", [None, 32])
def test_v2_parallel_gist_equals_decode_real_layer(v2_model, which, block):
    """Same check as the CPU test, on a real v2 layer (base: longrope; residual: no-RoPE)."""
    from gistkv.src.cache.gist_state import GistState
    from gistkv.src.cache.manager import ThreeRegionCache, region_decode_step
    from gistkv.src.train.gist_attn import _gist_attn_forward, build_gist_masks, build_block_gist_masks, install_gist_attn
    lm = getattr(v2_model, which)
    attn = lm.layers[0].self_attn
    rope = lm.rope_emb
    Hq, Hkv, d = attn.num_heads, attn.num_key_value_heads, attn.head_dim
    S, A, W = 24, 120, 48
    T = S + A
    dt = next(attn.parameters()).dtype
    torch.manual_seed(0)
    hs = torch.randn(1, T, attn.q_proj.in_features, device="cuda", dtype=dt) * 0.1
    tm = torch.zeros(1, T, device="cuda")
    tm[:, :S] = 1
    gate = torch.randn(Hq, d, device="cuda", dtype=dt) * 0.5
    install_gist_attn(lm)
    attn.gist_gate.data = gate.view(1, Hq, d).clone()
    win, decay = build_block_gist_masks(tm, W, block) if block else build_gist_masks(tm, W)
    attn._gist_enabled, attn._gist_win_mask, attn._gist_decay_mask = True, win, decay

    def proj(x, P, nh):
        return P(x).view(1, x.size(1), nh, d).transpose(1, 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        par, _ = _gist_attn_forward(attn, hs, rope(torch.arange(T, device="cuda")) if rope is not None else None, True)
        cache = ThreeRegionCache(W, "gist", "absolute", block_size=block)
        gist = GistState(gate.clone(), Hkv, Hq, d)
        cache.gist, cache.evict_callback = gist, (lambda k, v: gist.fold(k, v, W))
        cache.set_sink(proj(hs[:, :S], attn.k_proj, Hkv), proj(hs[:, :S], attn.v_proj, Hkv))
        outs = [region_decode_step(cache, proj(hs[:, a:a + 1], attn.q_proj, Hq), proj(hs[:, a:a + 1], attn.k_proj, Hkv),
                                   proj(hs[:, a:a + 1], attn.v_proj, Hkv), rope) for a in range(S, T)]
        dec = attn.o_proj(torch.cat(outs, 2).transpose(1, 2).reshape(1, A, Hq * d))
    err = (par[:, S:].float() - dec.float()).abs().max().item()
    ref = par[:, S:].float().abs().max().item()
    assert cache.n_evicted > 0
    assert err < 1e-2 * max(ref, 1.0), (err, ref)


ARMS = [
    dict(arm="full"),
    dict(arm="sink_window", window=256, position_mode="absolute"),
    dict(arm="sink_window", window=256, position_mode="absolute", block_size=256),
    dict(arm="sink_window", window=256, position_mode="absolute", kv_quant="int8"),
    dict(arm="scored", window=256, position_mode="absolute", scored_policy="h2o"),
    dict(arm="sink_window", window=256, position_mode="absolute", text_evict_lookback=64),
    dict(arm="sink_window", window=256, position_mode="absolute", block_size=256, compile_head=True),
]


@pytest.mark.parametrize("cfg", ARMS, ids=lambda c: "-".join(str(v) for v in c.values()))
def test_v2_every_arm_generates_finite_audio(cfg):
    from gistkv.src.serve.generate import GistKVModel
    m = GistKVModel(hf_id="openbmb/VoxCPM2", max_length=2048, **cfg)
    wav = np.asarray(m.generate("A short sentence to check that this arm runs end to end.", seed=0,
                                max_len=96), dtype=np.float32)
    assert wav.size > m.sample_rate // 2 and np.isfinite(wav).all()
    assert m.occupied_kv_bytes() > 0
