"""Isolated single-variable test: does flash_attn_with_kvcache produce CORRECT paged
attention at page/block sizes below 256? Only block_size varies; q/k/v, seq length,
heads, dtype are all fixed. If small block sizes match the reference, nanovllm's
`kvcache_block_size % 256 == 0` assertion is removable -> short utterances can pack
into finer blocks (less padding waste -> higher concurrency)."""
import torch
from flash_attn import flash_attn_with_kvcache, flash_attn_func

DEV, DT = "cuda", torch.bfloat16
NHEADS, NHEADS_K, D, L = 16, 2, 64, 300   # fixed: 16 q-heads, 2 kv-heads, d=64, seq 300


def ref_and_paged(B):
    torch.manual_seed(0)
    q = torch.randn(1, 1, NHEADS, D, device=DEV, dtype=DT)
    k = torch.randn(1, L, NHEADS_K, D, device=DEV, dtype=DT)
    v = torch.randn(1, L, NHEADS_K, D, device=DEV, dtype=DT)
    ref = flash_attn_func(q, k, v, causal=False)                 # non-paged reference
    nb = (L + B - 1) // B
    kc = torch.zeros(nb, B, NHEADS_K, D, device=DEV, dtype=DT)
    vc = torch.zeros(nb, B, NHEADS_K, D, device=DEV, dtype=DT)
    idx = torch.arange(L)
    kc.view(nb * B, NHEADS_K, D)[idx] = k[0]
    vc.view(nb * B, NHEADS_K, D)[idx] = v[0]
    bt = torch.arange(nb, device=DEV, dtype=torch.int32).unsqueeze(0)
    cs = torch.tensor([L], device=DEV, dtype=torch.int32)
    o = flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cs, block_table=bt)
    return (o - ref).abs().max().item(), ref.abs().max().item()


if __name__ == "__main__":
    print(f"flash_attn_with_kvcache paged correctness by block_size (seq={L}, {NHEADS}q/{NHEADS_K}kv heads, d={D}):")
    for B in [256, 128, 64, 32, 16]:
        try:
            err, scale = ref_and_paged(B)
            ok = "OK" if err < 1e-2 * max(scale, 1) else "WRONG"
            print(f"  block_size={B:4d}: max|paged - ref| = {err:.2e}  (ref scale {scale:.2f})  {ok}")
        except Exception as e:
            print(f"  block_size={B:4d}: RAISED {type(e).__name__}: {str(e)[:90]}")
