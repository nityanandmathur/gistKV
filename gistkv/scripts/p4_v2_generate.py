"""P4.1a/b: wire the bounded cache into VoxCPM2 generation and verify it end-to-end.

Generates the SAME text with (a) stock full attention and (b) the bounded sink+window cache,
at matched seed. With a large window (W >= generated length) the two should be ~identical
(lossless wiring). Also reports occupied KV bytes per arm -> the memory/concurrency lever.

Usage: CUDA_VISIBLE_DEVICES=6 python gistkv/scripts/p4_v2_generate.py --window 4096
"""
import os, sys, argparse
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
sys.path.insert(0, "/root/gistKV/vendor/VoxCPM/src")
import numpy as np
from gistkv.src.serve.generate import GistKVModel

TEXT = ("The bounded cache keeps only a pinned prompt sink and a sliding window of recent "
        "acoustic frames, folding everything else into a fixed-size state. This lets one GPU "
        "serve far more concurrent long-form streams without growing memory per stream.")


def gen(arm, window, seed, max_len):
    m = GistKVModel(hf_id="openbmb/VoxCPM2", arm=arm, window=window,
                    max_length=8192 if arm == "full" else 6144)
    wav = m.generate(text=TEXT, cfg_value=2.0, inference_timesteps=10, max_len=max_len, seed=seed)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    kv = m.occupied_kv_bytes()
    patches = m.occupied_patches()
    sr = m.sample_rate
    del m
    import torch, gc; gc.collect(); torch.cuda.empty_cache()
    return wav, kv, patches, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=4096)   # >= expected gen length -> lossless
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=1024)
    args = ap.parse_args()

    print(f"[p4.1] generating on VoxCPM2 (full vs sink_window W={args.window}) ...", flush=True)
    full_wav, full_kv, full_p, sr = gen("full", args.window, args.seed, args.max_len)
    print(f"  full:        {len(full_wav)/sr:.1f}s  occupied {full_p} patches = {full_kv/1e6:.1f} MB KV", flush=True)
    win_wav, win_kv, win_p, _ = gen("sink_window", args.window, args.seed, args.max_len)
    print(f"  sink_window: {len(win_wav)/sr:.1f}s  occupied {win_p} patches = {win_kv/1e6:.1f} MB KV", flush=True)

    n = min(len(full_wav), len(win_wav))
    if n > 0:
        a, b = full_wav[:n], win_wav[:n]
        mse = float(np.mean((a - b) ** 2))
        corr = float(np.corrcoef(a, b)[0, 1]) if n > 1 else 1.0
        print(f"\n[p4.1] full vs bounded(W={args.window}) audio: len {len(full_wav)} vs {len(win_wav)}, "
              f"MSE={mse:.2e}, corr={corr:.4f}")
        print(f"[p4.1] KV: full {full_kv/1e6:.1f} MB vs bounded {win_kv/1e6:.1f} MB "
              f"= {full_kv/max(win_kv,1):.2f}x smaller at this length")
        print(f"[p4.1] VERDICT: v2 generation wiring {'WORKS (bounded ~= full at W>=len)' if corr > 0.99 else 'DIFFERS — investigate'}")
    else:
        print("[p4.1] ERROR: empty audio")


if __name__ == "__main__":
    main()
