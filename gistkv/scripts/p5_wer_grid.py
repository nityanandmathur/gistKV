"""E2/E4/E5/E7 · one arm x (items x seeds) on the plain-PyTorch VoxCPM2 path -> JSONL.

The unit of evidence is one generation (EVALS.md §"P5 statistics"). Work is split over
GPUs by (item, seed) pairs; each shard appends to its own file and skips pairs it has
already written, so a killed run resumes where it stopped.

  CUDA_VISIBLE_DEVICES=k python gistkv/scripts/p5_wer_grid.py --tag w512b \
     --arm '{"arm": "sink_window", "window": 512, "block_size": 256}' \
     --set gistkv/data/p5/long_set.jsonl --seeds 3 --shard k --nshards 8 --out runs/p5/grid/w512b

Arm JSON = GistKVModel kwargs (hf_id defaults to openbmb/VoxCPM2, bounded arms default to
absolute positions). --clone uses each item's reference clip (voice cloning) and adds
speaker similarity; --utmos adds the pinned UTMOS; --save_wavs keeps audio for listening.
"""
import argparse
import json
import os
import time

import _paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", required=True, help="JSON GistKVModel kwargs")
    ap.add_argument("--set", required=True)
    ap.add_argument("--items", type=int, default=0, help="first N items (0 = all)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=2400, help="patches (VoxCPM2: 6.25 per second)")
    ap.add_argument("--max_len_ratio", type=float, default=0.0, help=">1: length guard (EVALS.md)")
    ap.add_argument("--words_per_s", type=float, default=4.0, help="for the length guard (measure on full)")
    ap.add_argument("--clone", action="store_true")
    ap.add_argument("--utmos", action="store_true")
    ap.add_argument("--save_wavs", default="")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.s<shard>.jsonl")
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    from gistkv.src.eval.data import seed_for
    from gistkv.src.eval.runaway import length_guard_max_len
    from gistkv.src.eval.wer import compute_wer
    from gistkv.src.serve.generate import GistKVModel

    cfg = json.loads(args.arm)
    cfg.setdefault("hf_id", "openbmb/VoxCPM2")
    if cfg.get("arm", "full") != "full":
        cfg.setdefault("position_mode", "absolute")
    else:
        cfg.setdefault("max_length", 8192)
    set_dir = os.path.dirname(os.path.abspath(args.set))
    items = [json.loads(line) for line in open(args.set)]
    items = items[:args.items] if args.items else items
    pairs = [(it, s) for it in items for s in range(args.seeds)]
    mine = [p for i, p in enumerate(pairs) if i % args.nshards == args.shard]

    out_path = f"{args.out}.s{args.shard}.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        done = {(r["item_id"], r["seed"]) for r in map(json.loads, open(out_path)) if r}
    todo = [(it, s) for it, s in mine if (it["item_id"], s) not in done]
    print(f"[grid:{args.tag}] shard {args.shard}/{args.nshards}: {len(todo)} to do ({len(done)} done)", flush=True)
    if not todo:
        return

    model = GistKVModel(**cfg)
    sr, spp = model.sample_rate, model.seconds_per_patch
    if args.clone or args.utmos:
        import librosa
    if args.clone:
        from gistkv.src.eval.spksim import compute_spksim
    if args.utmos:
        from gistkv.src.eval.utmos import compute_utmos
    with open(out_path, "a") as out:
        for it, s in todo:
            n_words = len(it["text"].split())
            max_len = args.max_len
            if args.max_len_ratio > 1:
                max_len = min(max_len, length_guard_max_len(n_words, 1 / spp, args.words_per_s, args.max_len_ratio))
            ref = os.path.join(set_dir, it["ref_clip"]) if args.clone else None
            t0 = time.time()
            wav = np.asarray(model.generate(it["text"], seed=seed_for(it["item_id"]) + s, max_len=max_len,
                                            reference_wav=ref), dtype=np.float32).reshape(-1)
            gen_s = time.time() - t0
            dur = wav.size / sr
            n_patches = int(round(dur / spp))
            w = compute_wer(wav, sr, it["text"])
            rec = {"arm": args.tag, "arm_cfg": cfg, "item_id": it["item_id"], "seed": s,
                   "set": os.path.basename(args.set), "n_words": n_words, "dur_s": dur, "n_patches": n_patches,
                   "max_len": max_len, "hit_cap": n_patches >= max_len - 1, "wer": w["wer_pooled"],
                   "hyp": " ".join(seg["hyp"] for seg in w["wer_segments"]),
                   "wer_curve": [seg["wer"] for seg in w["wer_segments"]],
                   "occ_patches": model.occupied_patches(), "kv_mb": model.occupied_kv_bytes() / 1e6,
                   "gen_s": gen_s, "rtf_solo": gen_s / max(dur, 1e-6)}
            if cfg.get("arm") == "gist":
                from gistkv.src.model.hybrid_attn import gist_state_bytes
                rec["gist_mb"] = gist_state_bytes(model.tts) / 1e6
            if args.clone:
                ref_wav, _ = librosa.load(ref, sr=sr)
                rec.update(compute_spksim(wav, ref_wav, sr))
            if args.utmos:
                u = compute_utmos(wav, sr)
                rec.update(utmos=u["utmos"], utmos_curve=[c["utmos"] for c in u["utmos_curve"]])
            if args.save_wavs:
                os.makedirs(args.save_wavs, exist_ok=True)
                rec["wav"] = os.path.join(args.save_wavs, f"{it['item_id']}_s{s}.wav")
                sf.write(rec["wav"], wav, sr)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"[grid:{args.tag}] {it['item_id']} s{s} dur={dur:.0f}s WER={rec['wer']:.3f} "
                  f"cap={rec['hit_cap']} KV={rec['kv_mb']:.1f}MB ({gen_s:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
