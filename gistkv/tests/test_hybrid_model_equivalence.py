"""Real-model equivalence test for the hybrid cache on VoxCPM's base_lm.

Part A (strict): with window >= sequence length, the hybrid decode path
reproduces the stock StaticKVCache decode path at the backbone-hidden level, in
fp32 (isolating attention equivalence from autoregressive/bf16 chaos).

Part B (smoke): with a small window, decode stays finite and occupancy is bounded
to sink + W with the correct eviction count.

Run:  CUDA_VISIBLE_DEVICES=4 python gistkv/tests/test_hybrid_model_equivalence.py
"""
import os, sys
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from voxcpm import VoxCPM
from gistkv.src.model.hybrid_attn import install_hybrid_cache, reset_hybrid_caches

DEV = "cuda"
P, N = 16, 40   # prefill length, decode steps


def run_backbone(lm, inputs_embeds, step_embeds, positions_from_counter):
    """Prefill then N decode steps; return prefill-last hidden + per-step hiddens."""
    enc, kv = lm.forward(inputs_embeds=inputs_embeds, is_causal=True)
    lm.kv_cache.fill_caches(kv)
    hiddens = [enc[:, -1, :].clone()]
    for n in range(step_embeds.size(0)):
        pos = torch.tensor([lm.kv_cache.step()], device=inputs_embeds.device)
        h = lm.forward_step(step_embeds[n], pos)
        hiddens.append(h.clone())
    return torch.stack(hiddens, dim=0)  # [N+1, 1, hidden]


def main():
    model = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device=DEV)
    lm = model.tts_model.base_lm
    lm.float()  # fp32 for a tight comparison
    H = lm.config.hidden_size

    torch.manual_seed(0)
    inputs_embeds = torch.randn(1, P, H, device=DEV, dtype=torch.float32)
    step_embeds = torch.randn(N, 1, H, device=DEV, dtype=torch.float32)

    # ---- baseline: stock StaticKVCache (fp32) ----
    lm.setup_cache(batch_size=1, max_length=512, device=DEV, dtype=torch.float32)
    base = run_backbone(lm, inputs_embeds, step_embeds, None)

    # ---- hybrid, W >> len: must match baseline ----
    install_hybrid_cache(lm, window=10_000, mode="sink_window")
    reset_hybrid_caches(lm)
    hyb = run_backbone(lm, inputs_embeds, step_embeds, None)

    err = (base - hyb).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(base.flatten(), hyb.flatten(), dim=0).item()
    assert torch.allclose(base, hyb, atol=1e-4, rtol=1e-4), f"max err {err:.2e}, cos {cos:.6f}"
    print(f"PASS Part A: hybrid(W>>len) == stock decode  (max err {err:.2e}, cos {cos:.6f})")

    # ---- Part B: small window eviction smoke ----
    W = 8
    install_hybrid_cache(lm, window=W, mode="sink_window")
    reset_hybrid_caches(lm)
    hyb_s = run_backbone(lm, inputs_embeds, step_embeds, None)
    c0 = lm.layers[0].self_attn._region_cache
    assert torch.isfinite(hyb_s).all(), "non-finite hidden under eviction"
    assert c0.S == P, f"sink shrank: {c0.S}"
    assert c0.win_len == min(N, W), f"win_len {c0.win_len} != {min(N, W)}"
    assert c0.n_evicted == max(0, N - W), f"evicted {c0.n_evicted} != {max(0, N - W)}"
    assert c0.occupied == P + W, f"occupied {c0.occupied} != {P + W}"
    print(f"PASS Part B: eviction bounded  (sink={c0.S}, win={c0.win_len}, evicted={c0.n_evicted}, occ={c0.occupied})")
    print("\nHYBRID MODEL EQUIVALENCE OK")


if __name__ == "__main__":
    main()
