"""P4 correctness milestone: the bounded sink+window cache is LOSSLESS on VoxCPM2 when
window >= sequence length — for BOTH backbones, including the new no-RoPE residual_lm path.

Part A (strict, fp32): with W >> len, the hybrid decode path reproduces the stock
StaticKVCache decode path at the backbone-hidden level, for base_lm (RoPE, head_dim 128,
longrope) AND residual_lm (no-RoPE — exercises the new rope_emb=None branch).
Part B (smoke): with a small window, decode stays finite and occupancy is bounded to sink+W.

Run:  CUDA_VISIBLE_DEVICES=6 python gistkv/tests/test_v2_hybrid_equivalence.py
"""
import os, sys
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, "/root/gistKV/vendor/VoxCPM/src")
import torch
from voxcpm import VoxCPM
from gistkv.src.model.hybrid_attn import install_hybrid_cache, reset_hybrid_caches

DEV = "cuda"
P, N = 16, 40   # prefill length, decode steps


def run_backbone(lm, inputs_embeds, step_embeds):
    enc, kv = lm.forward(inputs_embeds=inputs_embeds, is_causal=True)
    lm.kv_cache.fill_caches(kv)
    hiddens = [enc[:, -1, :].clone()]
    for n in range(step_embeds.size(0)):
        pos = torch.tensor([lm.kv_cache.step()], device=inputs_embeds.device)
        h = lm.forward_step(step_embeds[n], pos)
        hiddens.append(h.clone())
    return torch.stack(hiddens, dim=0)


def check(lm, name):
    lm.float()
    H = lm.config.hidden_size
    rope = "RoPE" if lm.rope_emb is not None else "no-RoPE"
    torch.manual_seed(0)
    inputs_embeds = torch.randn(1, P, H, device=DEV, dtype=torch.float32)
    step_embeds = torch.randn(N, 1, H, device=DEV, dtype=torch.float32)

    lm.setup_cache(batch_size=1, max_length=512, device=DEV, dtype=torch.float32)
    base = run_backbone(lm, inputs_embeds, step_embeds)

    install_hybrid_cache(lm, window=10_000, mode="sink_window")
    reset_hybrid_caches(lm)
    hyb = run_backbone(lm, inputs_embeds, step_embeds)

    err = (base - hyb).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(base.flatten(), hyb.flatten(), dim=0).item()
    ok = torch.allclose(base, hyb, atol=1e-4, rtol=1e-4)
    print(f"  [{name} · {rope} · {len(lm.layers)}L · d={H//lm.config.num_attention_heads if lm.config.kv_channels is None else lm.config.kv_channels}] "
          f"{'PASS' if ok else 'FAIL'}  max err {err:.2e}  cos {cos:.6f}")
    return ok


def smoke_small_window(lm, name):
    lm.setup_cache(batch_size=1, max_length=512, device=DEV, dtype=torch.float32)
    W = 8
    install_hybrid_cache(lm, window=W, mode="sink_window")
    reset_hybrid_caches(lm)
    torch.manual_seed(1)
    H = lm.config.hidden_size
    inputs_embeds = torch.randn(1, P, H, device=DEV, dtype=torch.float32)
    step_embeds = torch.randn(N, 1, H, device=DEV, dtype=torch.float32)
    out = run_backbone(lm, inputs_embeds, step_embeds)
    c = lm.layers[0].self_attn._region_cache
    finite = torch.isfinite(out).all().item()
    print(f"  [{name}] W={W}: finite={finite}  sink={c.S}  win_len={c.win_len} (<= {W})  occupied={c.occupied}")
    return finite and c.win_len <= W


def main():
    print("Loading VoxCPM2 ...")
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device=DEV)
    tts = model.tts_model
    print(f"loaded {type(tts).__name__}\n\nPart A — lossless when W >> len (fp32):")
    a = check(tts.base_lm, "base_lm")
    b = check(tts.residual_lm, "residual_lm")
    print("\nPart B — small-window eviction smoke:")
    sa = smoke_small_window(tts.base_lm, "base_lm")
    sb = smoke_small_window(tts.residual_lm, "residual_lm")
    print(f"\nRESULT: Part A {'PASS' if a and b else 'FAIL'} · Part B {'PASS' if sa and sb else 'FAIL'}")
    assert a and b and sa and sb, "v2 hybrid cache equivalence FAILED"
    print("v2 bounded sink+window cache is LOSSLESS on both backbones (incl. no-RoPE residual_lm).")


if __name__ == "__main__":
    main()
