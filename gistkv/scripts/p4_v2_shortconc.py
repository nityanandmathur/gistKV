"""P4 short-utterance concurrency on VoxCPM2 (the 10-20s regime).

Question: can we boost concurrency for SHORT utterances? A 10-20s v2 utterance is only 62-125 patches
(6.25 Hz), but the stock StaticKVCache preallocates 8192 slots = 302 MB/stream. So there are two
regimes:
  - stock preallocation (302 MB/stream): MEMORY-bound at ~GPU/302MB streams regardless of how short.
  - right-sized preallocation (n+margin slots, lossless since nothing evicts): tiny per-stream KV ->
    concurrency limited by DECODE COMPUTE, not memory.

This measures the right-sized compute ceiling (max batch B at per-stream RTF <= target) + peak memory,
and prints the stock memory cap for contrast. Static batching, text-only prompt tiled to B.

Usage: CUDA_VISIBLE_DEVICES=g python gistkv/scripts/p4_v2_shortconc.py --n_patches 94 --gpu_gb 170
"""
import os, sys, time, argparse, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
sys.path.insert(0, "/root/gistKV/vendor/VoxCPM/src")
import torch
from voxcpm import VoxCPM
from voxcpm.model.utils import get_dtype, next_and_close

TEXT = ("The meeting is confirmed for tomorrow at ten in the morning, and I will send the details "
        "to everyone shortly after lunch.")   # ~15 s of speech
SEC_PER_PATCH = 0.16   # v2: 6.25 Hz -> 0.16 s/patch


def build_batch(tts, text, B, device):
    tok = torch.LongTensor(tts.text_tokenizer(text))
    tok = torch.cat([tok, torch.tensor([tts.audio_start_token], dtype=torch.int32)])
    T = tok.shape[0]
    text_token = tok.unsqueeze(0).repeat(B, 1).to(device)
    audio_feat = torch.zeros(B, T, tts.patch_size, tts.audio_vae.latent_dim,
                             dtype=get_dtype(tts.config.dtype), device=device)
    text_mask = torch.ones(B, T, dtype=torch.int32, device=device)
    audio_mask = torch.zeros(B, T, dtype=torch.int32, device=device)
    return text_token, text_mask, audio_feat, audio_mask


@torch.inference_mode()
def time_batch(tts, B, n_patches, device):
    tt, tm, af, am = build_batch(tts, TEXT, B, device)
    torch.cuda.synchronize(); t0 = time.time()
    _ = next_and_close(tts._inference(tt, tm, af, am, min_len=n_patches + 1, max_len=n_patches,
                                      inference_timesteps=10, cfg_value=2.0))
    torch.cuda.synchronize()
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_patches", type=int, default=94)   # ~15 s @ 6.25 Hz (10s=62, 20s=125)
    ap.add_argument("--rtf_target", type=float, default=0.3)
    ap.add_argument("--gpu_gb", type=float, default=170.0)  # usable HBM for the stock-cap estimate
    ap.add_argument("--optimize", type=int, default=1)      # cudagraph the diffusion head
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32, 64, 96, 128, 192, 256])
    args = ap.parse_args()
    device = "cuda"

    vox = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device=device)
    tts = vox.tts_model
    if args.optimize:
        try:
            tts.optimize()  # v2: cudagraph forward_step + diffusion estimator (the per-patch bottleneck)
            print("[shortconc] optimize=on (diffusion+VAE compiled)", flush=True)
        except Exception as e:
            print(f"[shortconc] optimize failed ({type(e).__name__}); running uncompiled", flush=True)
    dtype = get_dtype(tts.config.dtype)
    audio_s = args.n_patches * SEC_PER_PATCH
    maxlen = args.n_patches + 160                       # right-sized: prompt + gen + margin
    # per-patch bytes across both backbones
    bpp = 0
    for lm in (tts.base_lm, tts.residual_lm):
        a = lm.layers[0].self_attn
        bpp += 2 * len(lm.layers) * a.num_key_value_heads * a.head_dim * (torch.finfo(dtype).bits // 8)
    rightsized_mb = maxlen * bpp / 1e6
    stock_mb = 8192 * bpp / 1e6
    weights_gb = 5.0
    print(f"[shortconc] {args.n_patches} patches (~{audio_s:.0f}s) · bytes/patch={bpp}", flush=True)
    print(f"[shortconc] per-stream KV: right-sized({maxlen} slots)={rightsized_mb:.1f}MB  vs  "
          f"stock(8192)={stock_mb:.1f}MB", flush=True)
    stock_cap = int((args.gpu_gb - weights_gb) * 1e3 / stock_mb)
    rs_mem_cap = int((args.gpu_gb - weights_gb) * 1e3 / rightsized_mb)
    print(f"[shortconc] memory cap: stock={stock_cap} streams · right-sized={rs_mem_cap} streams "
          f"(before compute) on {args.gpu_gb:.0f}GB", flush=True)

    print(f"[shortconc] measuring right-sized COMPUTE ceiling (max B @ RTF<={args.rtf_target}):", flush=True)
    rows, max_ok = [], 0
    for B in args.batches:
        try:
            tts.base_lm.setup_cache(B, maxlen, device, dtype)
            tts.residual_lm.setup_cache(B, maxlen, device, dtype)
            time_batch(tts, B, 6, device)  # warmup this shape
            tts.base_lm.setup_cache(B, maxlen, device, dtype)
            tts.residual_lm.setup_cache(B, maxlen, device, dtype)
            wall = time_batch(tts, B, args.n_patches, device)
            rtf = wall / audio_s
            ok = rtf <= args.rtf_target
            if ok: max_ok = B
            mem = torch.cuda.max_memory_allocated() / 1e9
            thr = B / wall
            rows.append({"B": B, "wall_s": round(wall, 2), "rtf": round(rtf, 3), "ok": ok,
                         "streams_per_s": round(thr, 1), "peak_gb": round(mem, 1)})
            print(f"  B={B:>4} wall={wall:5.2f}s RTF={rtf:.3f} {'OK ' if ok else 'over'} "
                  f"throughput={thr:5.1f} streams/s peakmem={mem:.1f}GB", flush=True)
            torch.cuda.reset_peak_memory_stats()
            # sweep the full range (bounded list) to trace throughput saturation; stop only on OOM
        except torch.cuda.OutOfMemoryError:
            print(f"  B={B} OOM", flush=True); torch.cuda.empty_cache(); break

    os.makedirs("/root/gistKV/results/serving", exist_ok=True)
    json.dump({"n_patches": args.n_patches, "audio_s": audio_s, "bytes_per_patch": bpp,
               "rightsized_mb": rightsized_mb, "stock_mb": stock_mb, "stock_mem_cap": stock_cap,
               "compute_ceiling": max_ok, "rows": rows},
              open("/root/gistKV/results/serving/v2_shortconc.json", "w"), indent=2)
    verdict = ("COMPUTE-bound: right-sizing frees memory but decode throughput caps concurrency"
               if max_ok < rs_mem_cap else "memory-bound even right-sized")
    print(f"\n[shortconc] right-sized COMPUTE ceiling @ RTF<={args.rtf_target}: {max_ok} streams", flush=True)
    print(f"[shortconc] vs stock memory cap {stock_cap} -> boost from right-sizing = "
          f"{max_ok/max(stock_cap,1):.1f}x (min of compute {max_ok}, stock-mem {stock_cap})", flush=True)
    print(f"[shortconc] VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
