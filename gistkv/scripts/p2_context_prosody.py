"""P3 make-or-break: does preceding CONTEXT improve TTS prosody realism?

One clean variable: context LENGTH in the prompt. Same base VoxCPM (arm=full), same
target text, same seed -> generate the target utterance twice:
  - short-context: prompt = the 1 immediately-preceding utterance (~voice + minimal ctx)
  - full-context : prompt = the K preceding utterances (~45-60s of passage context)
Then measure how well each generated tail's prosodic register matches the GROUND-TRUTH
next utterance (the real continuation). If full-context matches GT better than
short-context, context is informative -> the gist (which compresses that context to O(1))
has something worth delivering. If not, the context-aware direction is moot.

Later (--arm gist --gist_ckpt ...): does gist-compressed full context retain the benefit
at bounded memory.

Usage: python p2_context_prosody.py --n 12 --seeds 2 --arm full
"""
import os, sys, glob, re, json, argparse, tempfile
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, soundfile as sf, librosa
from gistkv.src.serve.generate import GistKVModel

LIBRI = "/workspace/libritts_r/LibriTTS_R/train-clean-100"


def chapter_runs(min_ctx_s, tgt_lo, tgt_hi, k_ctx, n_want):
    """Consecutive same-chapter utterances -> (ctx_utts[list of (txt,wav)], tgt_txt, tgt_wav)."""
    chapters = {}
    for txt in glob.glob(f"{LIBRI}/*/*/*.normalized.txt"):
        wav = txt.replace(".normalized.txt", ".wav")
        if os.path.exists(wav):
            chapters.setdefault(os.path.dirname(txt), []).append(txt)
    runs = []
    for d, txts in sorted(chapters.items()):
        txts.sort(key=lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))])
        if len(txts) < k_ctx + 1:
            continue
        # take utts[0:k_ctx] as context, utts[k_ctx] as target
        ctx, cs = [], 0.0
        ok = True
        for t in txts[:k_ctx]:
            w = t.replace(".normalized.txt", ".wav")
            try: a, sr = sf.read(w)
            except Exception: ok = False; break
            ctx.append((open(t).read().strip(), w)); cs += len(a) / sr
        if not ok or cs < min_ctx_s:
            continue
        tt = txts[k_ctx]; tw = tt.replace(".normalized.txt", ".wav")
        try: a, sr = sf.read(tw)
        except Exception: continue
        if not (tgt_lo <= len(a) / sr <= tgt_hi):
            continue
        runs.append((ctx, open(tt).read().strip(), tw))
        if len(runs) >= n_want:
            break
    return runs


def register(wav, sr):
    """Prosodic register: F0 (semitones) median+IQR over voiced frames, RMS (dB) median+std."""
    y = wav if wav.ndim == 1 else wav.mean(1)
    if sr != 16000:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000); sr = 16000
    f0, vflag, _ = librosa.pyin(y, fmin=65, fmax=400, sr=sr, frame_length=1024)
    v = f0[np.isfinite(f0) & (vflag if vflag is not None else True)]
    st = 12 * np.log2(np.clip(v, 1e-6, None) / 55.0) if v.size else np.array([0.0])
    rms = librosa.feature.rms(y=y)[0]
    db = 20 * np.log10(np.clip(rms, 1e-6, None))
    return np.array([np.median(st), np.subtract(*np.percentile(st, [75, 25])),
                     np.median(db), np.std(db)])


def cat_wav(items, path):
    a = np.concatenate([sf.read(w)[0].astype(np.float32) for _, w in items])
    sr = sf.read(items[0][1])[1]
    sf.write(path, a, sr); return path, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--k_ctx", type=int, default=12)      # up to K preceding utts as full context
    ap.add_argument("--arm", default="full", choices=["full", "gist"])
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--gist_ckpt", default=None)
    ap.add_argument("--out", default="results/serving/context_prosody.jsonl")
    args = ap.parse_args()

    runs = chapter_runs(min_ctx_s=40.0, tgt_lo=4.0, tgt_hi=14.0, k_ctx=args.k_ctx, n_want=args.n)
    print(f"[ctx] {len(runs)} passages (>=40s context, 4-14s target)", flush=True)

    m = GistKVModel(arm=args.arm, window=args.window, gist_ckpt=args.gist_ckpt,
                    max_length=8192 if args.arm == "full" else 6144)
    tmp = tempfile.mkdtemp()
    rows = []
    for i, (ctx, tgt_txt, tgt_wav) in enumerate(runs):
        gt_a, sr = sf.read(tgt_wav); reg_gt = register(gt_a, sr)
        short_p, short_t = cat_wav(ctx[-1:], f"{tmp}/short{i}.wav")[0], ctx[-1][0]
        full_p, full_t = cat_wav(ctx, f"{tmp}/full{i}.wav")[0], " ".join(c[0] for c in ctx)
        for seed in range(args.seeds):
            for cond, pwav, ptxt in [("short", short_p, short_t), ("full", full_p, full_t)]:
                wav = m.generate(text=tgt_txt, prompt_wav=pwav, prompt_text=ptxt, seed=1000 + seed)
                reg = register(np.asarray(wav, np.float32), m.sample_rate)
                d = np.abs(reg - reg_gt)  # per-component match to ground truth (lower=better)
                rows.append({"i": i, "seed": seed, "cond": cond, "arm": args.arm,
                             "f0med_d": float(d[0]), "f0iqr_d": float(d[1]),
                             "rmsmed_d": float(d[2]), "rmsstd_d": float(d[3]),
                             "dist": float(np.linalg.norm(d / np.array([4, 3, 6, 3])))})
        if (i + 1) % 3 == 0: print(f"[ctx] {i+1}/{len(runs)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"\n[ctx] arm={args.arm} — prosody-register match to ground-truth continuation "
          f"(mean |gen - GT|, lower=better; n={len(runs)}x{args.seeds}seeds):")
    for cond in ["short", "full"]:
        s = [r for r in rows if r["cond"] == cond]
        print(f"  {cond:5s}-context: dist={np.mean([r['dist'] for r in s]):.3f}  "
              f"f0med={np.mean([r['f0med_d'] for r in s]):.2f}st f0iqr={np.mean([r['f0iqr_d'] for r in s]):.2f}st "
              f"rmsmed={np.mean([r['rmsmed_d'] for r in s]):.2f}dB rmsstd={np.mean([r['rmsstd_d'] for r in s]):.2f}dB")
    sh = np.mean([r["dist"] for r in rows if r["cond"] == "short"])
    fu = np.mean([r["dist"] for r in rows if r["cond"] == "full"])
    print(f"\n[ctx] VERDICT: full-context {'IMPROVES' if fu < sh else 'does NOT improve'} "
          f"prosody match ({fu:.3f} vs {sh:.3f}, {100*(sh-fu)/sh:+.0f}%)")


if __name__ == "__main__":
    main()
