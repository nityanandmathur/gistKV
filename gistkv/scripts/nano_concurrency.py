"""nanovllm-voxcpm concurrency: fire N concurrent streams, measure per-stream RTF
and GPU memory; find max concurrency @ RTF <= target. This is the real
serving-stack (paged KV + continuous batching) baseline -> the memory-bound regime
where bounded KV (GistKV) pays off.

  CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/nano_concurrency.py --gpu_mem 0.9 --Ns 1 16 64 128 256
"""
import asyncio, time, os, argparse, subprocess, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import json
import numpy as np
from nanovllm_voxcpm import VoxCPM

# ~1 min of speech (~150 words)
TEXT_MID = ("It is a truth universally acknowledged that a single man in possession of a good fortune "
        "must be in want of a wife. However little known the feelings or views of such a man may be "
        "on his first entering a neighbourhood, this truth is so well fixed in the minds of the "
        "surrounding families that he is considered as the rightful property of some one or other of "
        "their daughters. My dear Mr Bennet, said his lady to him one day, have you heard that "
        "Netherfield Park is let at last? And so the long evening of gossip began in earnest again.")
# ~5 min (long-form) text
TEXT_LONG = next(json.loads(l) for l in open("/root/gistKV/gistkv/data/long_set.jsonl"))["text"]
TEXT = TEXT_MID


def gpu_mem_gb(idx=0):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(idx)]).decode()
    return round(int(out.strip().split("\n")[0]) / 1024, 1)


async def one_stream(server, text, max_gen=2000):
    t0 = time.time(); n = 0
    async for d in server.generate(target_text=text, cfg_value=2, max_generate_length=max_gen):
        n += len(d)
    return time.time() - t0, n


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu_mem", type=float, default=0.9)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--gpu_idx", type=int, default=0)  # physical idx for nvidia-smi (matches CUDA_VISIBLE_DEVICES)
    ap.add_argument("--Ns", type=int, nargs="+", default=[1, 16, 64, 128, 256])
    ap.add_argument("--rtf_target", type=float, default=0.3)
    ap.add_argument("--long", action="store_true", help="use 5-min long-form text")
    ap.add_argument("--textfile", default=None, help="jsonl whose first line's 'text' overrides the benchmark text (longer sessions)")
    ap.add_argument("--max_gen", type=int, default=2000)
    ap.add_argument("--max_model_len", type=int, default=6144)
    ap.add_argument("--eager", action="store_true", help="enforce_eager (disable nanovllm cudagraphs; needed with compile)")
    ap.add_argument("--model", default="openbmb/VoxCPM-0.5B", help="HF id: VoxCPM-0.5B (v1) or VoxCPM2")
    args = ap.parse_args()
    if args.textfile:
        text = next(json.loads(l) for l in open(args.textfile))["text"]
    else:
        text = TEXT_LONG if args.long else TEXT_MID
    win = os.environ.get("GISTKV_WINDOW", "0")

    server = VoxCPM.from_pretrained(
        model=args.model, max_num_batched_tokens=16384, max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
        enforce_eager=args.eager, devices=[0])
    await server.wait_for_ready()
    sr = int((await server.get_model_info())["sample_rate"])
    pool_mem = gpu_mem_gb(args.gpu_idx)
    print(f"ready sr={sr} pool={pool_mem}GB util={args.gpu_mem} win={win} long={args.long} maxgen={args.max_gen}", flush=True)

    rows, max_ok = [], 0
    for N in args.Ns:
        # warm
        await one_stream(server, text, args.max_gen)
        t0 = time.time()
        res = await asyncio.gather(*[one_stream(server, text, args.max_gen) for _ in range(N)])
        wall = time.time() - t0
        durs = [n / sr for _, n in res]
        rtfs = sorted(t / (n / sr) for t, n in res)
        p50, p95 = rtfs[len(rtfs) // 2], rtfs[int(len(rtfs) * 0.95) - 1]
        mem = gpu_mem_gb(args.gpu_idx)
        ok = p95 <= args.rtf_target
        if ok:
            max_ok = N
        rows.append({"N": N, "wall_s": round(wall, 1), "mean_dur_s": round(float(np.mean(durs)), 1),
                     "rtf_p50": round(p50, 3), "rtf_p95": round(p95, 3), "mem_GB": mem, "ok": ok})
        print(f"N={N:>4} wall={wall:5.1f}s dur~{np.mean(durs):4.1f}s RTF p50={p50:.3f} p95={p95:.3f} "
              f"mem={mem}GB {'OK' if ok else 'OVER'}", flush=True)

    arm = ("gistkv_W" + win) if win != "0" else "full"
    arm += "_long" if args.long else "_mid"
    out = {"arm": arm, "window": win, "long": args.long, "rtf_target": args.rtf_target,
           "pool_mem_GB": pool_mem, "gpu_mem_util": args.gpu_mem, "max_concurrency": max_ok, "rows": rows}
    os.makedirs("/root/gistKV/results/serving", exist_ok=True)
    json.dump(out, open(f"/root/gistKV/results/serving/nano_conc_{arm}.json", "w"), indent=2)
    print(f"\nMAX CONCURRENCY @ RTF<={args.rtf_target}: {max_ok} streams (pool {pool_mem}GB)", flush=True)
    await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
