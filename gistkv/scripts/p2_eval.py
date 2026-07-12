"""P2 rung1 eval — the real test. Generate with one arm on held-out text(s) x reps
and report WER. Compare across arms (run one per GPU):
  full       : full attention (baseline)
  w256_free  : training-free W256 windowed decode (the broken frontier point, ~0.82)
  w256_lora  : W256 windowed decode + trained adaptation LoRA (the student)
Win = w256_lora WER approaches full and closes the free-W256 gap.

Usage: CUDA_VISIBLE_DEVICES=g python p2_eval.py --arm w256_lora --set long --reps 4 \
         --lora_path gistkv/data/p2/lora_W256.pt
"""
import os, sys, json, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.eval.wer import compute_wer

DATA = "/root/gistKV/gistkv/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["full", "w256_free", "w256_lora", "w256_gist"])
    ap.add_argument("--set", default="long", choices=["long", "mid"])
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed_base", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--lora_path", default=f"{DATA}/p2/lora_W256.pt")
    ap.add_argument("--gist_ckpt", default=f"{DATA}/p2/gist_W256.pt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = {"full": dict(arm="full"),
           "w256_free": dict(arm="sink_window", window=args.window, position_mode="absolute"),
           "w256_lora": dict(arm="sink_window", window=args.window, position_mode="absolute",
                             lora_path=args.lora_path),
           "w256_gist": dict(arm="gist", window=args.window, position_mode="absolute",
                             gist_ckpt=args.gist_ckpt)}[args.arm]
    model = GistKVModel(**cfg)
    sr = model.sample_rate

    items = [json.loads(l) for l in open(f"{DATA}/{args.set}_set.jsonl")]
    text = items[0]["text"]           # the frontier benchmark uses the first item
    out = open(args.out, "w") if args.out else None
    wers = []
    for r in range(args.reps):
        t0 = time.time()
        wav = np.asarray(model.generate(text, seed=args.seed_base + r, max_len=args.max_len), dtype=np.float32)
        dur = len(wav) / sr
        wer = compute_wer(wav, sr, text)["wer_pooled"]
        wers.append(wer)
        line = f"[{args.arm}/{args.set}] rep{r} dur={dur:.0f}s WER={wer:.3f} occ_patches={model.occupied_patches()} ({time.time()-t0:.0f}s)"
        print(line, flush=True)
        if out:
            out.write(json.dumps({"arm": args.arm, "set": args.set, "rep": r, "dur": dur, "wer": wer}) + "\n"); out.flush()
    w = np.array(wers)
    print(f"[{args.arm}/{args.set}] SUMMARY n={len(w)} WER mean={w.mean():.3f} med={np.median(w):.3f} std={w.std():.3f} vals={[round(x,3) for x in wers]}", flush=True)
    if out:
        out.close()


if __name__ == "__main__":
    main()
