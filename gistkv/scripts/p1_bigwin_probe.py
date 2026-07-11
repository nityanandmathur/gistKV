"""Does a LARGER absolute window close the 5-min gap, or does even a big window
fail (motivating P2)? Generate long_0000 with absolute W in {1536, 2048} and
report duration (vs full's ~336s) + WER."""
import os, sys, json, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import soundfile as sf
sys.path.insert(0, "/root/gistKV")
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.model.hybrid_attn import install_on_voxcpm
from gistkv.src.eval.data import seed_for
from gistkv.src.eval.wer import compute_wer

DATA = "/root/gistKV/gistkv/data"; OUT = "/root/gistKV/results/p1_bigwin"; os.makedirs(OUT, exist_ok=True)
SR = 16000
item = next(json.loads(l) for l in open(f"{DATA}/long_set.jsonl"))
ref_texts = json.load(open(f"{DATA}/ref_texts.json"))
ref_wav = f"{DATA}/{item['ref_clip']}"; ref_text = ref_texts[item["speaker_id"]]
seed = seed_for(item["item_id"])
print(f"{item['item_id']}: {len(item['text'].split())} words; full baseline ~336s", flush=True)

m = GistKVModel(arm="sink_window", window=2048, position_mode="absolute", device="cuda", max_length=7168)
rows = []
for W in [1536, 2048]:
    install_on_voxcpm(m.tts, window=W, mode="sink_window", position_mode="absolute")
    m.window = W
    t0 = time.time()
    wav = m.generate(text=item["text"], prompt_wav=ref_wav, prompt_text=ref_text, seed=seed, max_len=5200)
    dur = len(wav) / SR
    sf.write(f"{OUT}/absolute_W{W}.wav", wav, SR)
    wer = compute_wer(wav, SR, item["text"])["wer_pooled"]
    c0 = m.tts.base_lm.layers[0].self_attn._region_cache
    rec = {"W": W, "dur_s": round(dur, 1), "gen_s": round(time.time() - t0, 1),
           "occ_patches": m.occupied_patches(), "n_evicted": c0.n_evicted, "wer": round(wer, 4),
           "capped": dur >= 5200 * 0.08 - 1}
    rows.append(rec)
    print(f"  absolute_W{W}: dur={rec['dur_s']}s evict={rec['n_evicted']} WER={rec['wer']} capped={rec['capped']}", flush=True)

json.dump({"item": item["item_id"], "full_ref_dur_s": 336.0, "rows": rows}, open(f"{OUT}/bigwin.json", "w"), indent=2)
print("WROTE", f"{OUT}/bigwin.json")
