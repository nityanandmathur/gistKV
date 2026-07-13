"""P2 point 1: multi-metric eval (WER + SIGMOS naturalness + speaker-sim) with VOICE CLONING.
Tests the '2x at zero perceptual-quality loss' hypothesis — the gist may match full on
speaker identity / naturalness even where long-form WER wobbles.

Generates the long target text while cloning a fixed reference voice (prompt), for one arm.
Usage: CUDA_VISIBLE_DEVICES=g python p2_eval_multi.py --arm w256_gist --window 256 \
         --gist_ckpt gistkv/data/p2/gist_dagger.pt --reps 3
"""
import os, sys, json, argparse, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, soundfile as sf
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.eval.wer import compute_wer
from gistkv.src.eval.sigmos import compute_sigmos
from gistkv.src.eval.spksim import compute_spksim

DATA = "/root/gistKV/gistkv/data"
REF = f"{DATA}/reference_clips/spk_121_female.wav"
REF_ID = "121"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["full", "w256_gist", "w512_gist"])
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--gist_ckpt", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = {"full": dict(arm="full"),
           "w256_gist": dict(arm="gist", window=args.window, position_mode="absolute", gist_ckpt=args.gist_ckpt),
           "w512_gist": dict(arm="gist", window=args.window, position_mode="absolute", gist_ckpt=args.gist_ckpt)}[args.arm]
    model = GistKVModel(**cfg)
    sr = model.sample_rate

    text = json.loads(open(f"{DATA}/long_set.jsonl").readline())["text"]
    prompt_text = json.load(open(f"{DATA}/ref_texts.json"))[REF_ID]
    ref_wav, ref_sr = sf.read(REF)
    out = open(args.out, "w") if args.out else None
    W, S, K = [], [], []
    for r in range(args.reps):
        t0 = time.time()
        wav = np.asarray(model.generate(text, prompt_wav=REF, prompt_text=prompt_text, seed=1000 + r, max_len=4096), dtype=np.float32)
        dur = len(wav) / sr
        wer = compute_wer(wav, sr, text)["wer_pooled"]
        try: sig = compute_sigmos(wav, sr)["sigmos_pooled"]
        except Exception: sig = float("nan")
        try: spk = compute_spksim(wav, ref_wav, sr)["spksim_avg"]
        except Exception: spk = float("nan")
        W.append(wer); S.append(sig); K.append(spk)
        print(f"[{args.arm}] rep{r} dur={dur:.0f}s WER={wer:.3f} SIGMOS={sig:.2f} SpkSim={spk:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if out: out.write(json.dumps({"arm": args.arm, "rep": r, "wer": wer, "sigmos": sig, "spksim": spk}) + "\n"); out.flush()
    print(f"[{args.arm}] SUMMARY  WER={np.nanmean(W):.3f}  SIGMOS={np.nanmean(S):.2f}  SpkSim={np.nanmean(K):.3f}  (n={len(W)})", flush=True)
    if out: out.close()


if __name__ == "__main__":
    main()
