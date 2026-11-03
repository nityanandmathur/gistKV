"""E6 · real-server (nanovllm, paged KV + continuous batching) concurrency on VoxCPM2.

One ARM per invocation; the arm is chosen by environment variables read at server start:
  (none)                                  full attention
  GISTKV_WINDOW=W                         bounded sink + window (block eviction)
  GISTKV_WINDOW=W GISTKV_GIST_CKPT=ck     bounded + server gist
  GISTKV_RESERVE=1                        admission reservation (combine with any arm)

For each N, N streams start together (stream i speaks item i % n_items); per-stream RTF =
wall time / audio duration, first-chunk latency, preemptions (from GISTKV_STATS_FILE).
Max concurrency = largest N with p95 RTF <= --rtf_target and no failed stream.
A memory-bound pool is made with a small --gpu_mem (the regime where bounding matters).

  GISTKV_WINDOW=256 python gistkv/scripts/p5_server_bench.py --tag w256 --set gistkv/data/p5/xl_set.jsonl \
      --Ns 16 32 64 96 128 --gpu_mem 0.3 --max_gen 6000 --max_model_len 12288 --out runs/p5/server/w256.json
--wer N : instead, generate the first item N times sequentially and report WER (server-path quality).
"""
import argparse
import asyncio
import json
import os
import subprocess
import tempfile
import time

import _paths  # noqa: F401


def gpu_mem_gb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return round(int(out.decode().split()[0]) / 1024, 1)
    except Exception:
        return None


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


async def one_stream(server, text, max_gen, sr):
    t0, first, n = time.time(), None, 0
    async for chunk in server.generate(target_text=text, cfg_value=2.0, max_generate_length=max_gen):
        first = first or time.time() - t0
        n += len(chunk)
    wall = time.time() - t0
    return {"wall_s": wall, "ttfb_s": first, "dur_s": n / sr, "rtf": wall / max(n / sr, 1e-6)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--Ns", type=int, nargs="+", default=[16, 32, 64, 96, 128])
    ap.add_argument("--gpu_mem", type=float, default=0.3)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--max_gen", type=int, default=2400)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--rtf_target", type=float, default=0.5)
    ap.add_argument("--wer", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import numpy as np
    from nanovllm_voxcpm import VoxCPM
    items = [json.loads(line) for line in open(args.set)]
    stats_file = tempfile.NamedTemporaryFile(prefix="gistkv_stats_", delete=False).name
    os.environ["GISTKV_STATS_FILE"] = stats_file
    env = {k: os.environ.get(k) for k in ("GISTKV_WINDOW", "GISTKV_GIST_CKPT", "GISTKV_RESERVE", "GISTKV_GIST_SLOTS")}
    server = VoxCPM.from_pretrained(model="openbmb/VoxCPM2", max_num_batched_tokens=max(16384, args.max_model_len),
                                    max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
                                    gpu_memory_utilization=args.gpu_mem, devices=[0])
    await server.wait_for_ready()
    sr = int((await server.get_model_info())["sample_rate"])
    out = {"tag": args.tag, "env": env, "set": args.set, "gpu_mem_util": args.gpu_mem, "pool_mem_GB": gpu_mem_gb(),
           "rtf_target": args.rtf_target, "max_gen": args.max_gen, "rows": []}

    if args.wer:
        from gistkv.src.eval.wer import compute_wer
        text = items[0]["text"]
        wers = []
        for r in range(args.wer):
            buf = [c async for c in server.generate(target_text=text, cfg_value=2.0, max_generate_length=args.max_gen)]
            wav = np.concatenate(buf).astype(np.float32).reshape(-1)
            wers.append(compute_wer(wav, sr, text)["wer_pooled"] if np.isfinite(wav).all() and wav.size > sr else 9.99)
            print(f"[bench:{args.tag}] WER rep{r} = {wers[-1]:.3f}", flush=True)
        out["wers"] = wers
    else:
        max_ok = 0
        await one_stream(server, items[0]["text"], 32, sr)          # warm-up
        for N in args.Ns:
            open(stats_file, "w").close()
            t0 = time.time()
            res = await asyncio.gather(*[one_stream(server, items[i % len(items)]["text"], args.max_gen, sr)
                                         for i in range(N)], return_exceptions=True)
            ok_res = [r for r in res if isinstance(r, dict)]
            failed = len(res) - len(ok_res)
            rtfs = [r["rtf"] for r in ok_res]
            row = {"N": N, "wall_s": time.time() - t0, "failed": failed,
                   "preemptions": sum(1 for _ in open(stats_file)),
                   "rtf_p50": pct(rtfs, 0.5) if rtfs else None, "rtf_p95": pct(rtfs, 0.95) if rtfs else None,
                   "ttfb_p95": pct([r["ttfb_s"] for r in ok_res], 0.95) if ok_res else None,
                   "mean_dur_s": float(np.mean([r["dur_s"] for r in ok_res])) if ok_res else None,
                   "mem_GB": gpu_mem_gb()}
            row["ok"] = failed == 0 and row["rtf_p95"] is not None and row["rtf_p95"] <= args.rtf_target
            max_ok = N if row["ok"] else max_ok
            out["rows"].append(row)
            print(f"[bench:{args.tag}] N={N:4d} p50={row['rtf_p50']} p95={row['rtf_p95']} "
                  f"preempt={row['preemptions']} failed={failed} {'OK' if row['ok'] else 'OVER'}", flush=True)
        out["max_concurrency"] = max_ok
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[bench:{args.tag}] -> {args.out}", flush=True)
    await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
