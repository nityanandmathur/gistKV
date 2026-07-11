"""bench_latency — decode-step time vs position (EVALS "Serving").

Streams one long generation and records the wall-clock gap between successive
emitted patches, bucketed into 10s windows of generated-audio position. Reports
p50/p95 per bucket and the flatness ratio p95(last)/p95(first-after-warmup).

VoxCPM's per-step cost is dominated by the diffusion head (constant); the backbone
attention is the only part that grows with position, so this quantifies how much
"latency creep" full attention actually causes here vs the bounded sink+window.

  CUDA_VISIBLE_DEVICES=4 python gistkv/src/serve/bench_latency.py --arm full --item long_0000
  CUDA_VISIBLE_DEVICES=4 python gistkv/src/serve/bench_latency.py --arm sink_window --window 512 --item long_0000
"""
import os, sys, json, time, argparse
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import numpy as np
sys.path.insert(0, "/root/gistKV")
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.eval.data import seed_for

DATA = "/root/gistKV/gistkv/data"
SR = 16000
SEC_PER_PATCH = 0.08


def find_item(item_id):
    for s in ("short", "mid", "long"):
        for l in open(f"{DATA}/{s}_set.jsonl"):
            r = json.loads(l)
            if r["item_id"] == item_id:
                return r
    raise KeyError(item_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="full")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--item", default="long_0000")
    ap.add_argument("--out", default="results/p1_pilot")
    ap.add_argument("--max_len", type=int, default=5200)
    args = ap.parse_args()

    item = find_item(args.item)
    ref_texts = json.load(open(f"{DATA}/ref_texts.json"))
    tag = args.arm if args.arm == "full" else f"{args.arm}_W{args.window}"

    m = GistKVModel(arm=args.arm, window=args.window, device="cuda", max_length=7168)
    import torch
    torch.cuda.synchronize()
    stream = m.generate_streaming(text=item["text"], prompt_wav=f"{DATA}/{item['ref_clip']}",
                                  prompt_text=ref_texts[item["speaker_id"]], seed=seed_for(item["item_id"]),
                                  max_len=args.max_len)
    gaps, tprev = [], time.time()
    for _ in stream:
        torch.cuda.synchronize()
        now = time.time(); gaps.append(now - tprev); tprev = now
    gaps = np.array(gaps[1:])  # drop first (includes prefill)
    n = len(gaps)
    pos_s = np.arange(n) * SEC_PER_PATCH

    # 10s buckets of position
    buckets = {}
    for i, g in enumerate(gaps):
        b = int(pos_s[i] // 10)
        buckets.setdefault(b, []).append(g * 1000)  # ms
    rows = []
    for b in sorted(buckets):
        v = np.array(buckets[b])
        rows.append({"bucket_s": b * 10, "n": len(v), "p50_ms": round(float(np.percentile(v, 50)), 2),
                     "p95_ms": round(float(np.percentile(v, 95)), 2)})
    warm = rows[1] if len(rows) > 1 else rows[0]
    flat = round(rows[-1]["p95_ms"] / warm["p95_ms"], 3) if warm["p95_ms"] else None

    out = {"arm": tag, "item": args.item, "n_patches": n, "total_audio_s": round(n * SEC_PER_PATCH, 1),
           "buckets": rows, "flatness_ratio_p95_last_over_first": flat,
           "mean_step_ms": round(float(gaps.mean() * 1000), 2)}
    os.makedirs(f"/root/gistKV/{args.out}", exist_ok=True)
    p = f"/root/gistKV/{args.out}/latency_{tag}_{args.item}.json"
    json.dump(out, open(p, "w"), indent=2)
    print(f"[{tag}] {args.item}: {n} patches, mean {out['mean_step_ms']}ms/step, "
          f"flatness p95 last/first = {flat}")
    for r in rows[:3] + (["..."] if len(rows) > 6 else []) + rows[-3:]:
        print("  ", r)
    print("WROTE", p)


if __name__ == "__main__":
    main()
