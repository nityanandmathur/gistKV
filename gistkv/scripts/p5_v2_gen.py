"""P5 · generate distillation data on VoxCPM2 (teacher or DAgger), sharded across GPUs.

--arm full : the full-attention TEACHER speaks each training text. With --max_wer the
             generation is transcribed and kept only if WER <= max_wer (a runaway
             teacher sample would teach the gist garbage).
--arm gist : the current GIST model speaks the texts (DAgger): the next training round
             then sees the student's own free-running distribution. Keep everything.

Writes <out_dir>/wavs/<id>.wav and <out_dir>/manifest_shard<K>.jsonl ({"text","audio",...}).
Resumable: existing wavs are reused.

Usage: CUDA_VISIBLE_DEVICES=k python gistkv/scripts/p5_v2_gen.py --arm full \
          --texts gistkv/data/p2/long_train_texts.jsonl --out_dir runs/p5/data/teacher --shard k --nshards N
"""
import argparse
import json
import os

import _paths  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="openbmb/VoxCPM2")
    ap.add_argument("--arm", required=True, choices=["full", "gist"])
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--block_size", type=int, default=0)
    ap.add_argument("--gist_ckpt", default=None)
    ap.add_argument("--texts", required=True, help="JSONL with id, text")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=2048, help="patches (v2: 6.25/s -> 2048 = 5.5 min)")
    ap.add_argument("--max_wer", type=float, default=None)
    ap.add_argument("--seed_base", type=int, default=7000)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    from gistkv.src.serve.generate import GistKVModel

    if args.arm == "gist":
        if not args.gist_ckpt:
            raise SystemExit("--arm gist needs --gist_ckpt")
        model = GistKVModel(hf_id=args.hf_id, arm="gist", window=args.window, position_mode="absolute",
                            block_size=args.block_size or None, gist_ckpt=args.gist_ckpt)
    else:
        model = GistKVModel(hf_id=args.hf_id, arm="full", max_length=8192)
    sr = model.sample_rate
    wdir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wdir, exist_ok=True)
    rows = [json.loads(line) for line in open(args.texts)]
    mine = [r for i, r in enumerate(rows) if i % args.nshards == args.shard]
    out = open(os.path.join(args.out_dir, f"manifest_shard{args.shard}.jsonl"), "w")
    kept = dropped = 0
    for j, r in enumerate(mine):
        wpath = os.path.join(wdir, f"{r['id']}.wav")
        try:
            rec = {"id": r["id"], "text": r["text"], "audio": wpath}
            if not os.path.exists(wpath):
                wav = np.asarray(model.generate(r["text"], seed=args.seed_base + j, max_len=args.max_len),
                                 dtype=np.float32).reshape(-1)
                if wav.size < sr:
                    print(f"[gen{args.shard}] SKIP short {r['id']}", flush=True)
                    dropped += 1
                    continue
                if round(wav.size / sr / model.seconds_per_patch) >= args.max_len - 1:
                    print(f"[gen{args.shard}] SKIP hit max_len {r['id']}", flush=True)
                    dropped += 1
                    continue
                if args.max_wer is not None:
                    from gistkv.src.eval.wer import compute_wer
                    rec["wer"] = compute_wer(wav, sr, r["text"])["wer_pooled"]
                    if rec["wer"] > args.max_wer:
                        print(f"[gen{args.shard}] DROP {r['id']} WER={rec['wer']:.3f}", flush=True)
                        dropped += 1
                        continue
                sf.write(wpath, wav, sr)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            kept += 1
            if j % 5 == 0:
                print(f"[gen{args.shard}] {j + 1}/{len(mine)} kept={kept} dropped={dropped}", flush=True)
        except Exception as e:  # keep going, but say so (fail loud per item, not per run)
            print(f"[gen{args.shard}] ERR {r['id']}: {e!r}", flush=True)
            dropped += 1
    out.close()
    print(f"[gen{args.shard}] DONE kept={kept} dropped={dropped} of {len(mine)}", flush=True)


if __name__ == "__main__":
    main()
