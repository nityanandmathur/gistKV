"""E8 · blinded CMOS listening test (EVALS.md §"P5 statistics" -> CMOS). CPU only.

build   : pair the SAME (item, seed) from two arms' --save_wavs dirs, cut 20 s excerpts at
          75% of each clip, randomize sides -> <out>/clips/*.wav, public.csv (for raters),
          key.json (keep private).
analyze : ratings.csv (pair_id, rater_id, score in -3..3, positive = RIGHT better) + key.json
          -> CMOS of B over A with a pair-cluster CI and a sign test.

  python gistkv/scripts/p5_listening_kit.py build --a_dir runs/p5/wavs/full --b_dir runs/p5/wavs/gist_w256b \
      --n 30 --out runs/p5/cmos_full_vs_gist
  python gistkv/scripts/p5_listening_kit.py analyze --ratings ratings.csv --key runs/p5/cmos_full_vs_gist/key.json
"""
import argparse
import csv
import json
import os
import random

import _paths  # noqa: F401
from gistkv.src.eval.listening import analyze_cmos, build_pairs, excerpt_window


def build(args):
    import soundfile as sf
    common = sorted(set(os.listdir(args.a_dir)) & set(os.listdir(args.b_dir)))
    common = [f for f in common if f.endswith(".wav")]
    if len(common) < args.n:
        raise SystemExit(f"only {len(common)} matched wavs, need {args.n}")
    random.Random(args.seed).shuffle(common)
    clips = os.path.join(args.out, "clips")
    os.makedirs(clips, exist_ok=True)
    rows = []
    for i, f in enumerate(common[:args.n]):
        pid = f"p{i:03d}"
        paths = {}
        for side, d in (("a", args.a_dir), ("b", args.b_dir)):
            wav, sr = sf.read(os.path.join(d, f))
            s, e = excerpt_window(len(wav) / sr, args.length, args.rel_center)
            paths[side] = os.path.join(clips, f"{pid}_{side}.wav")
            sf.write(paths[side], wav[int(s * sr):int(e * sr)], sr)
        rows.append({"pair_id": pid, "a_path": paths["a"], "b_path": paths["b"], "source": f})
    public, key = build_pairs(rows, seed=args.seed)
    # raters must not see which file is A or B: copy to neutral names
    neutral = []
    for p in public:
        left = os.path.join(clips, f"{p['pair_id']}_L.wav")
        right = os.path.join(clips, f"{p['pair_id']}_R.wav")
        os.replace(p["left"], left)
        os.replace(p["right"], right)
        neutral.append({"pair_id": p["pair_id"], "left": os.path.basename(left), "right": os.path.basename(right)})
    with open(os.path.join(args.out, "public.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "left", "right"])
        w.writeheader()
        w.writerows(neutral)
    json.dump({"key": key, "a_dir": args.a_dir, "b_dir": args.b_dir,
               "sources": {r["pair_id"]: r["source"] for r in rows}}, open(os.path.join(args.out, "key.json"), "w"), indent=2)
    print(f"[cmos] {len(neutral)} pairs -> {args.out}/public.csv (share) and key.json (keep private)")


def analyze(args):
    key = json.load(open(args.key))["key"]
    ratings = list(csv.DictReader(open(args.ratings)))
    res = analyze_cmos(ratings, key)
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--a_dir", required=True)
    b.add_argument("--b_dir", required=True)
    b.add_argument("--n", type=int, default=30)
    b.add_argument("--length", type=float, default=20.0)
    b.add_argument("--rel_center", type=float, default=0.75)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--ratings", required=True)
    a.add_argument("--key", required=True)
    a.add_argument("--out", default="")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else analyze(args)


if __name__ == "__main__":
    main()
