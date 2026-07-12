"""Locate the decode-gist bug: compare the PARALLEL gist attention (_gist_attn_forward,
used in training) against the INCREMENTAL decode gist (region_decode_step + GistState,
used at inference) for one real attention layer on the same input. They must match on
the audio positions; a large error localizes the bug (and the gate=0 variant isolates
whether it's the window part or the gist readout)."""
import os, sys
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch
from voxcpm import VoxCPM
from gistkv.src.train.gist_attn import _gist_attn_forward, build_gist_masks, install_gist_attn
from gistkv.src.cache.manager import ThreeRegionCache, region_decode_step
from gistkv.src.cache.gist_state import GistState


def run(gate_scale):
    dev = "cuda"
    vox = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device=dev)
    m = vox.tts_model; m.eval()
    attn = m.base_lm.layers[0].self_attn
    rope = m.base_lm.rope_emb
    Hq, Hkv, d = attn.num_heads, attn.num_key_value_heads, attn.head_dim
    hidden = attn.q_proj.in_features
    S, A, W = 16, 40, 8
    T = S + A
    dt = next(attn.parameters()).dtype
    torch.manual_seed(0)
    Hs = torch.randn(1, T, hidden, device=dev, dtype=dt) * 0.1
    tmask = torch.zeros(1, T, device=dev); tmask[:, :S] = 1

    gate = torch.randn(Hq, d, device=dev, dtype=dt) * gate_scale

    # PARALLEL
    install_gist_attn(m.base_lm)
    attn.gist_gate.data = gate.clone()
    win, decay = build_gist_masks(tmask, W, 1.0)
    attn._gist_enabled = True; attn._gist_win_mask = win; attn._gist_decay_mask = decay
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_par, _ = _gist_attn_forward(attn, Hs, rope(torch.arange(T, device=dev)), True)  # [1,T,Hq*d] post o_proj

    # DECODE (incremental)
    def proj(x, P, nh):
        return P(x).view(1, x.size(1), nh, d).transpose(1, 2)
    cache = ThreeRegionCache(window=W, mode="gist", position_mode="absolute")
    gist = GistState(gate.clone(), Hkv, Hq, d, gamma=1.0)
    cache.gist = gist
    cache.evict_callback = lambda k, v: gist.fold(k, v, W)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cache.set_sink(proj(Hs[:, :S], attn.k_proj, Hkv), proj(Hs[:, :S], attn.v_proj, Hkv))
        outs = []
        for a in range(S, T):
            Ha = Hs[:, a:a + 1]
            o = region_decode_step(cache, proj(Ha, attn.q_proj, Hq), proj(Ha, attn.k_proj, Hkv),
                                   proj(Ha, attn.v_proj, Hkv), rope)  # [1,Hq,1,d] pre o_proj
            outs.append(o)
        out_dec = torch.cat(outs, dim=2).transpose(1, 2).reshape(1, A, Hq * d)
        out_dec = attn.o_proj(out_dec)

    err = (out_par[:, S:].float() - out_dec.float()).abs().max().item()
    ref = out_par[:, S:].float().abs().max().item()
    print(f"[equiv gate_scale={gate_scale}] max|parallel - decode| = {err:.4e}  (ref scale {ref:.3f})  "
          f"{'MATCH' if err < 1e-2 * max(ref,1) else 'MISMATCH'}", flush=True)
    del vox; torch.cuda.empty_cache()


if __name__ == "__main__":
    run(0.0)   # gist off: isolates the window/sink path (should match — it's P1-validated)
    run(1.0)   # gist on: tests the incremental gist readout vs parallel
