"""P4 kickoff smoke: load VoxCPM2, confirm the backbone KV cache batches (B>1), and measure
per-stream KV bytes. De-risks the whole P4 direction — if the cache batches, the gist multiplies
concurrency; if it's structurally batch-1, it doesn't.
"""
import os, sys
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV/vendor/VoxCPM/src")
import torch
from voxcpm import VoxCPM

m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
tts = m.tts_model
arch = type(tts).__name__
base, res = tts.base_lm, tts.residual_lm
print(f"[p4] loaded {arch}; base_lm layers={len(base.layers)} residual_lm layers={len(res.layers)}")

# does setup_cache accept B>1?
dev = next(base.parameters()).device; dt = next(base.parameters()).dtype
for B in [1, 8, 32]:
    try:
        base.setup_cache(B, 8192, dev, dt); res.setup_cache(B, 8192, dev, dt)
        # StaticKVCache buffer: single tensor [2, layers, B, kv_heads, max_len, head_dim]
        shp = tuple(base.kv_cache.kv_cache.shape)
        def bytes_per_stream(c):
            t = c.kv_cache  # divide out the B dim (dim 2)
            return t.numel() // t.shape[2] * t.element_size()
        bps = bytes_per_stream(base.kv_cache) + bytes_per_stream(res.kv_cache)
        print(f"[p4] setup_cache(B={B}) OK  base.k_cache shape={shp}  per-stream KV={bps/1e6:.1f} MB")
    except Exception as e:
        print(f"[p4] setup_cache(B={B}) FAILED: {type(e).__name__}: {str(e)[:120]}")

print(f"[p4] max_length(config)={getattr(tts.config,'max_length','?')} "
      f"patch_size={getattr(tts.config,'patch_size','?')} "
      f"sample_rate={getattr(tts,'sample_rate','?')}")
print("[p4] VERDICT: if setup_cache(B>1) OK and per-stream KV ~300MB, the batched-KV path is live -> "
      "gist multiplies concurrency on v2 (as it did on v1).")
