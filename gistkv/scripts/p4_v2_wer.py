"""P4.1b: VoxCPM2 WER frontier — does bounding the KV hurt quality, and at what window?

Mirrors p2_eval.py but on VoxCPM2 (hf_id openbmb/VoxCPM2). One arm per invocation so arms
run in parallel on separate GPUs. Reports WER (whisper) + per-stream KV bytes (the concurrency
lever). WER — not audio-correlation — is the right quality metric: VoxCPM long-form is chaotic,
so two mathematically-equal caches produce different-but-valid samples; only WER measures whether
bounding degrades intelligibility.

Usage: CUDA_VISIBLE_DEVICES=g python p4_v2_wer.py --arm sink_window --window 256 --reps 4 --out ...
"""
import os, sys, json, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
sys.path.insert(0, "/root/gistKV/vendor/VoxCPM/src")
import numpy as np
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.eval.wer import compute_wer

DATA = "/root/gistKV/gistkv/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["full", "sink_window"])
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--set", default="long")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = dict(hf_id="openbmb/VoxCPM2", max_length=8192)
    if args.arm == "full":
        tag = "full"
    else:
        cfg.update(arm="sink_window", window=args.window, position_mode="absolute")
        tag = f"w{args.window}"
    model = GistKVModel(**cfg)
    sr = model.sample_rate
    bpp = model.bytes_per_patch()

    items = [json.loads(l) for l in open(f"{DATA}/{args.set}_set.jsonl")]
    text = items[0]["text"]
    out = open(args.out, "w") if args.out else None
    wers = []
    for r in range(args.reps):
        t0 = time.time()
        wav = np.asarray(model.generate(text, seed=args.seed_base + r, max_len=args.max_len), dtype=np.float32)
        dur = len(wav) / sr
        wer = compute_wer(wav, sr, text)["wer_pooled"]
        wers.append(wer)
        occ = model.occupied_patches()
        kv_mb = model.occupied_kv_bytes() / 1e6
        print(f"[v2/{tag}/{args.set}] rep{r} dur={dur:.0f}s WER={wer:.3f} occ={occ}patches "
              f"KV={kv_mb:.1f}MB ({time.time()-t0:.0f}s)", flush=True)
        if out:
            out.write(json.dumps({"arm": tag, "rep": r, "dur": dur, "wer": wer,
                                  "occ_patches": occ, "kv_mb": kv_mb, "bytes_per_patch": bpp}) + "\n"); out.flush()
    w = np.array(wers)
    print(f"[v2/{tag}/{args.set}] SUMMARY n={len(w)} WER mean={w.mean():.3f} med={np.median(w):.3f} "
          f"std={w.std():.3f} vals={[round(x,3) for x in wers]} bytes/patch={bpp}", flush=True)
    if out: out.close()


if __name__ == "__main__":
    main()
