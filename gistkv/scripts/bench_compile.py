"""Measure decode speedup from torch.compile (max-autotune on the diffusion head +
VAE). RTF = gen wall-clock / audio duration; lower is better. Reports which compile
targets succeeded (watch stderr for 'torch.compile(...) failed')."""
import os, sys, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import numpy as np, torch
from voxcpm import VoxCPM

TEXT = ("The quick brown fox jumps over the lazy dog, and then it keeps on running through "
        "the quiet countryside for a good long while, past the river and over the hill.")


def bench(optimize, label, n_warm=3, n_time=4):
    t0 = time.time()
    m = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=optimize, device="cuda")
    load_t = time.time() - t0
    for _ in range(n_warm):  # absorb compile/autotune
        m.generate(text=TEXT, cfg_value=2.0, inference_timesteps=10, max_len=400)
    torch.cuda.synchronize()
    ts, durs = [], []
    for _ in range(n_time):
        t1 = time.time()
        wav = m.generate(text=TEXT, cfg_value=2.0, inference_timesteps=10, max_len=400)
        torch.cuda.synchronize()
        ts.append(time.time() - t1); durs.append(len(wav) / 16000)
    rtf = [t / d for t, d in zip(ts, durs)]
    print(f"[{label}] load+compile={load_t:.1f}s  dur~{np.mean(durs):.1f}s  "
          f"gen={[round(t,2) for t in ts]}  RTF={np.mean(rtf):.3f} (min {min(rtf):.3f})", flush=True)
    del m; torch.cuda.empty_cache()
    return np.mean(rtf), min(rtf)


if __name__ == "__main__":
    r0, r0m = bench(False, "optimize=False (baseline)")
    r1, r1m = bench(True, "optimize=True (compiled: diffusion+VAE max-autotune)")
    print(f"\nSPEEDUP mean {r0/r1:.2f}x (RTF {r0:.3f} -> {r1:.3f}); best {r0m/r1m:.2f}x (RTF {r0m:.3f} -> {r1m:.3f})")
