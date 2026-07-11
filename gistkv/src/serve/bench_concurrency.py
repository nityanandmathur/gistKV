"""bench_concurrency — max concurrent streams @ RTF <= target (EVALS "Serving").

Static batching: B identical streams decoded together for a fixed patch count.
Per-stream RTF = wall_clock / audio_duration (all B finish together). Sweep B,
report the largest B with per-stream RTF <= target. This is the compute-bound
concurrency; combine with the KV-memory bound (bench_memory) for the full picture.

  CUDA_VISIBLE_DEVICES=4 python -m gistkv.src.serve.bench_concurrency --arm full --optimize
  CUDA_VISIBLE_DEVICES=4 python -m gistkv.src.serve.bench_concurrency --arm sink_window --window 1024 --optimize
"""
import os, sys, time, argparse
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import torch
sys.path.insert(0, "/root/gistKV")
from voxcpm import VoxCPM
from voxcpm.model.utils import get_dtype
from gistkv.src.model.hybrid_attn import install_on_voxcpm, reset_on_voxcpm

TEXT = ("The quick brown fox jumps over the lazy dog and keeps running through the countryside "
        "past the river and over the hills under a bright and quiet morning sky.")
SEC_PER_PATCH = 0.08


def build_batch(tts, text, B, device):
    """Text-only prompt, tiled to B streams (no ref audio -> minimal prep)."""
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
def time_batch(tts, B, n_patches, device, warmup=False):
    text_token, text_mask, audio_feat, audio_mask = build_batch(tts, TEXT, B, device)
    torch.cuda.synchronize(); t0 = time.time()
    # min_len >= max_len so the stop token never breaks the loop -> fixed length.
    _ = tts.inference(text_token, text_mask, audio_feat, audio_mask,
                      min_len=n_patches + 1, max_len=n_patches, inference_timesteps=10, cfg_value=2.0)
    torch.cuda.synchronize()
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="full", choices=["full", "sink_window"])
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--rtf_target", type=float, default=0.3)
    ap.add_argument("--n_patches", type=int, default=125)  # 10s of audio
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 48, 64])
    ap.add_argument("--out", default="results/serving")
    args = ap.parse_args()
    device = "cuda"

    # For hybrid we skip LM compile (forward_step is patched); still compile diffusion+VAE.
    vox = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device=device)
    tts = vox.tts_model
    if args.optimize:
        tts.optimize(compile_lm=(args.arm == "full"))
    if args.arm == "sink_window":
        install_on_voxcpm(tts, window=args.window, mode="sink_window", position_mode="absolute")

    audio_s = args.n_patches * SEC_PER_PATCH
    dtype = get_dtype(tts.config.dtype)
    maxlen = args.n_patches + 160  # prompt (~40 tok) + generated + margin
    tag = f"{args.arm}{'_W'+str(args.window) if args.arm!='full' else ''}{'_compiled' if args.optimize else ''}"
    rows, max_ok = [], 0
    for B in args.batches:
        try:
            if args.arm == "full":
                # stock cache is preallocated batch=1 at load; re-size for this B.
                tts.base_lm.setup_cache(B, maxlen, device, dtype)
                tts.residual_lm.setup_cache(B, maxlen, device, dtype)
            else:
                reset_on_voxcpm(tts)
            time_batch(tts, B, 8, device, warmup=True)  # warmup/compile this batch shape
            if args.arm == "sink_window":
                reset_on_voxcpm(tts)
            wall = time_batch(tts, B, args.n_patches, device)
            rtf = wall / audio_s
            ok = rtf <= args.rtf_target
            if ok:
                max_ok = B
            mem = torch.cuda.max_memory_allocated() / 1e9
            rows.append({"B": B, "wall_s": round(wall, 2), "rtf_per_stream": round(rtf, 3),
                         "ok": ok, "peak_mem_GB": round(mem, 1)})
            print(f"[{tag}] B={B:>3} wall={wall:5.2f}s per-stream RTF={rtf:.3f} "
                  f"{'OK' if ok else 'over'} peakmem={mem:.1f}GB", flush=True)
            torch.cuda.reset_peak_memory_stats()
            # stop only once we're clearly past saturation (RTF > 1.5x target) or OOM
            if rtf > 1.5 * args.rtf_target and B > 1:
                break
        except torch.cuda.OutOfMemoryError:
            print(f"[{tag}] B={B} OOM", flush=True); torch.cuda.empty_cache(); break

    import json
    os.makedirs(f"/root/gistKV/{args.out}", exist_ok=True)
    out = {"arm": tag, "rtf_target": args.rtf_target, "audio_s": audio_s,
           "max_concurrency": max_ok, "rows": rows}
    json.dump(out, open(f"/root/gistKV/{args.out}/concurrency_{tag}.json", "w"), indent=2)
    print(f"\n[{tag}] MAX CONCURRENCY @ RTF<={args.rtf_target}: {max_ok} streams")


if __name__ == "__main__":
    main()
