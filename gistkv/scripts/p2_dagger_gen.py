"""P2 rung2 DAgger: generate audio with the CURRENT (gate-only) gist model on the training
texts, so the next training round sees the student's OWN free-running distribution (the real
test distribution) — the faithful exposure-bias fix, now viable because the base is stable
(0.67, recoverable) rather than garbage. Saves wav + a manifest shard. Shardable across GPUs.

Usage: CUDA_VISIBLE_DEVICES=g python p2_dagger_gen.py --shard K --nshards N --gist_ckpt ...
"""
import os, sys, json, argparse
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, soundfile as sf
from gistkv.src.serve.generate import GistKVModel

DATA = "/root/gistKV/gistkv/data/p2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--gist_ckpt", default=f"{DATA}/gist_gateonly.pt")
    ap.add_argument("--src", default="ltrain")     # reuse the same training texts
    ap.add_argument("--tag", default="")            # round tag: wavs_dagger<tag>/ + dmanifest<tag>_shard
    args = ap.parse_args()

    model = GistKVModel(arm="gist", window=int(os.environ.get("GISTW","256")), position_mode="absolute", gist_ckpt=args.gist_ckpt)
    sr = model.sample_rate
    wdir = f"{DATA}/wavs_dagger{args.tag}"; os.makedirs(wdir, exist_ok=True)
    rows = [json.loads(l) for l in open(f"{DATA}/{args.src}.jsonl")]
    mine = [(i, r) for i, r in enumerate(rows) if i % args.nshards == args.shard]
    out = open(f"{DATA}/dmanifest{args.tag}_shard{args.shard}.jsonl", "w")
    ok = 0
    for j, (i, r) in enumerate(mine):
        wpath = f"{wdir}/d{i:04d}.wav"
        try:
            if not os.path.exists(wpath):
                wav = np.asarray(model.generate(r["text"], seed=7000 + i, max_len=4096), dtype=np.float32)
                if wav.size < sr:
                    print(f"[d{args.shard}] SKIP short {i}", flush=True); continue
                sf.write(wpath, wav, sr)
            out.write(json.dumps({"text": r["text"], "audio": wpath}) + "\n"); out.flush()
            ok += 1
            if j % 5 == 0:
                print(f"[d{args.shard}] {j+1}/{len(mine)} ok={ok}", flush=True)
        except Exception as e:
            print(f"[d{args.shard}] ERR {i}: {e}", flush=True)
    out.close()
    print(f"[d{args.shard}] DONE ok={ok}/{len(mine)}", flush=True)


if __name__ == "__main__":
    main()
