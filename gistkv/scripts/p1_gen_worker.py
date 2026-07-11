"""One arm on one GPU: generate audio for the pilot eval items (voice-cloned),
save wavs + per-item stats (duration, occupancy, gen time, eviction). Used by the
parallel P1 sweep. Metrics are computed in a separate pass (p1_metrics.py).

  python p1_gen_worker.py --gpu 4 --arm full --out results/p1_pilot \
      --n_short 8 --n_mid 4 --n_long 2
  python p1_gen_worker.py --gpu 5 --arm sink_window --window 256 ...
"""
import os, sys, json, time, argparse

p = argparse.ArgumentParser()
p.add_argument("--gpu", required=True)
p.add_argument("--arm", required=True, choices=["full", "sink_window", "gist"])
p.add_argument("--window", type=int, default=512)
p.add_argument("--position_mode", default="compact", choices=["compact", "absolute"])
p.add_argument("--out", default="results/p1_pilot")
p.add_argument("--n_short", type=int, default=8)
p.add_argument("--n_mid", type=int, default=4)
p.add_argument("--n_long", type=int, default=2)
p.add_argument("--seed_offset", type=int, default=0, help="seed = seed_for(item)+offset (for repeats)")
args = p.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import soundfile as sf, torch
sys.path.insert(0, "/root/gistKV")
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.eval.data import seed_for

DATA = "/root/gistKV/gistkv/data"
SR = 16000
SEC_PER_PATCH = 0.08
# generation caps + per-set model max_length (patches). Full arm preallocates.
SET_CFG = {"short": {"max_len": 400}, "mid": {"max_len": 1300}, "long": {"max_len": 5200}}

_pm = "" if args.position_mode == "compact" else f"_{args.position_mode}"
_sd = "" if args.seed_offset == 0 else f"_s{args.seed_offset}"
arm_tag = (args.arm if args.arm == "full" else f"{args.arm}_W{args.window}{_pm}") + _sd
outdir = f"/root/gistKV/{args.out}/{arm_tag}"
os.makedirs(f"{outdir}/samples", exist_ok=True)
ref_texts = json.load(open(f"{DATA}/ref_texts.json"))


def load_set(name, n):
    items = [json.loads(l) for l in open(f"{DATA}/{name}_set.jsonl")][:n]
    for it in items:
        it["_set"] = name
    return items


items = load_set("short", args.n_short) + load_set("mid", args.n_mid) + load_set("long", args.n_long)
print(f"[{arm_tag} gpu{args.gpu}] {len(items)} items", flush=True)

model = GistKVModel(arm=args.arm, window=args.window, position_mode=args.position_mode,
                    device="cuda", max_length=7168)

meta_path = f"{outdir}/gen_meta.jsonl"
with open(meta_path, "w") as mf:
    for it in items:
        max_len = SET_CFG[it["_set"]]["max_len"]
        seed = seed_for(it["item_id"]) + args.seed_offset
        t0 = time.time()
        wav = model.generate(text=it["text"], prompt_wav=f"{DATA}/{it['ref_clip']}",
                             prompt_text=ref_texts[it["speaker_id"]], seed=seed, max_len=max_len)
        dt = time.time() - t0
        dur = len(wav) / SR
        wav_path = f"{outdir}/samples/{it['item_id']}.wav"
        sf.write(wav_path, wav, SR)
        c0 = None if args.arm == "full" else model.tts.base_lm.layers[0].self_attn._region_cache
        rec = {
            "item_id": it["item_id"], "set": it["_set"], "speaker_id": it["speaker_id"],
            "arm": arm_tag, "window": None if args.arm == "full" else args.window,
            "dur_s": round(dur, 2), "gen_s": round(dt, 2), "rtf": round(dt / max(dur, 1e-6), 3),
            "occ_patches": model.occupied_patches(), "occ_kv_MB": round(model.occupied_kv_bytes() / 1e6, 3),
            "n_evicted": (0 if c0 is None else c0.n_evicted),
            "window_fill_s": (None if (c0 is None or c0.n_evicted == 0) else round(args.window * SEC_PER_PATCH, 2)),
            "wav": wav_path,
            "reference_text": it["text"], "ref_wav": f"{DATA}/{it['ref_clip']}",
        }
        mf.write(json.dumps(rec) + "\n"); mf.flush()
        print(f"[{arm_tag}] {it['item_id']}({it['_set']}) dur={dur:.1f}s rtf={rec['rtf']} "
              f"occP={rec['occ_patches']} evict={rec['n_evicted']}", flush=True)

print(f"[{arm_tag} gpu{args.gpu}] DONE -> {meta_path}", flush=True)
