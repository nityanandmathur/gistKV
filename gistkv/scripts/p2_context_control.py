"""P3 adversarial control: is the 2a +38% genuine CONTEXT-continuity, or just more
reference audio (better voice/level estimate)?

Length- and speaker-matched control. For a chapter with >=2K+1 utterances, generate the
SAME target utterance (utts[2K]) from two prompts of equal length and identical speaker:
  - adjacent: utts[K:2K]  — the K utterances immediately preceding the target (real context)
  - far     : utts[0:K]   — K utterances from the chapter START (same speaker, same length,
                            same domain, but NOT the immediate context)
If adjacent matches the ground-truth prosody better than far, the benefit is genuine
prosodic/semantic CONTINUITY with the immediate context — it cannot be explained by
reference-audio length or speaker identity, which are held fixed.

Usage: python p2_context_control.py --n 12 --seeds 2
"""
import os, sys, glob, re, json, argparse, tempfile
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, soundfile as sf
from gistkv.src.serve.generate import GistKVModel
from gistkv.scripts.p2_context_prosody import register, cat_wav

LIBRI = "/workspace/libritts_r/LibriTTS_R/train-clean-100"


def _dur(t):
    try: f = sf.SoundFile(t.replace(".normalized.txt", ".wav")); return len(f) / f.samplerate
    except Exception: return None


def _accum_fwd(txts, budget):
    """Accumulate utts from the front until >= budget seconds; return (items, dur, next_idx)."""
    out, dur = [], 0.0
    for i, t in enumerate(txts):
        d = _dur(t)
        if d is None: return None, 0.0, 0
        out.append((open(t).read().strip(), t.replace(".normalized.txt", ".wav"))); dur += d
        if dur >= budget: return out, dur, i + 1
    return None, 0.0, len(txts)


def control_runs(budget_s, tgt_lo, tgt_hi, n_want):
    """Duration-matched: far block (chapter start, ~budget_s) and adjacent block (~budget_s,
    immediately before target), non-overlapping, same speaker. Target = utt after adjacent."""
    chapters = {}
    for txt in glob.glob(f"{LIBRI}/*/*/*.normalized.txt"):
        w = txt.replace(".normalized.txt", ".wav")
        if os.path.exists(w):
            chapters.setdefault(os.path.dirname(txt), []).append(txt)
    runs = []
    for d, txts in sorted(chapters.items()):
        txts.sort(key=lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))])
        far, fd, p = _accum_fwd(txts, budget_s)                 # [0:p] = far (chapter start)
        if far is None: continue
        adj, ad, q = _accum_fwd(txts[p:], budget_s)             # [p:p+q] = adjacent
        if adj is None or p + q >= len(txts): continue          # need a target after adjacent
        tt = txts[p + q]; tw = tt.replace(".normalized.txt", ".wav")
        td = _dur(tt)
        if td is None or not (tgt_lo <= td <= tgt_hi): continue
        if abs(fd - ad) > 8.0: continue                         # keep the two blocks within 8s
        runs.append((adj, far, open(tt).read().strip(), tw, ad, fd))
        if len(runs) >= n_want:
            break
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--budget", type=float, default=45.0)
    ap.add_argument("--out", default="results/serving/context_control.jsonl")
    args = ap.parse_args()

    runs = control_runs(args.budget, 4.0, 14.0, args.n)
    ad = np.mean([r[4] for r in runs]); fd = np.mean([r[5] for r in runs])
    print(f"[ctrl] {len(runs)} passages; adjacent ctx {ad:.0f}s vs far ctx {fd:.0f}s "
          f"(length-matched, same speaker)", flush=True)

    m = GistKVModel(arm="full", max_length=8192)
    tmp = tempfile.mkdtemp(); rows = []
    for i, (adj, far, tgt_txt, tgt_wav, _, _) in enumerate(runs):
        ga, gsr = sf.read(tgt_wav); gt = register(ga, gsr)
        adj_p, adj_t = cat_wav(adj, f"{tmp}/adj{i}.wav")[0], " ".join(c[0] for c in adj)
        far_p, far_t = cat_wav(far, f"{tmp}/far{i}.wav")[0], " ".join(c[0] for c in far)
        for seed in range(args.seeds):
            for cond, pw, pt in [("adjacent", adj_p, adj_t), ("far", far_p, far_t)]:
                wav = m.generate(text=tgt_txt, prompt_wav=pw, prompt_text=pt, seed=2000 + seed)
                d = np.abs(register(np.asarray(wav, np.float32), m.sample_rate) - gt)
                rows.append({"i": i, "seed": seed, "cond": cond,
                             "f0med_d": float(d[0]), "f0iqr_d": float(d[1]),
                             "rmsmed_d": float(d[2]), "rmsstd_d": float(d[3]),
                             "dist": float(np.linalg.norm(d / np.array([4, 3, 6, 3])))})
        if (i + 1) % 3 == 0: print(f"[ctrl] {i+1}/{len(runs)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
    aj = np.mean([r["dist"] for r in rows if r["cond"] == "adjacent"])
    fr = np.mean([r["dist"] for r in rows if r["cond"] == "far"])
    # per-passage paired win-rate (robustness, not just mean)
    wins = 0; npass = 0
    for i in set(r["i"] for r in rows):
        a = np.mean([r["dist"] for r in rows if r["i"] == i and r["cond"] == "adjacent"])
        f = np.mean([r["dist"] for r in rows if r["i"] == i and r["cond"] == "far"])
        wins += a < f; npass += 1
    print(f"\n[ctrl] prosody match to GT (lower=better; length+speaker matched):")
    for cond in ["adjacent", "far"]:
        s = [r for r in rows if r["cond"] == cond]
        print(f"  {cond:8s}: dist={np.mean([r['dist'] for r in s]):.3f}  "
              f"f0iqr={np.mean([r['f0iqr_d'] for r in s]):.2f}st rmsmed={np.mean([r['rmsmed_d'] for r in s]):.2f}dB")
    print(f"\n[ctrl] VERDICT: adjacent {'BEATS' if aj < fr else 'does NOT beat'} far "
          f"({aj:.3f} vs {fr:.3f}, {100*(fr-aj)/fr:+.0f}%); per-passage adjacent wins {wins}/{npass}")
    print(f"[ctrl] => benefit is {'genuine context-continuity (not reference length)' if aj < fr else 'explained by reference length/speaker, NOT context'}")


if __name__ == "__main__":
    main()
