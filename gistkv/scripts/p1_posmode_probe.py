"""Decisive probe: does absolute-position windowing fix the long-form runaway?

Compact-mode sink+window runs a 5-min item to the max_len cap (416s) for all W.
Hypothesis: compaction corrupts VoxCPM's text->audio RoPE alignment. Absolute
positions (retained keys keep true positions) should let the model finish the
text and stop near the full-attention duration (~289s).
"""
import os, sys, json, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import soundfile as sf
sys.path.insert(0, "/root/gistKV")
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.model.hybrid_attn import install_on_voxcpm
from gistkv.src.eval.data import seed_for
from gistkv.src.eval.wer import compute_wer

DATA = "/root/gistKV/gistkv/data"
OUT = "/root/gistKV/results/p1_posmode"; os.makedirs(OUT, exist_ok=True)
SR = 16000
item = next(json.loads(l) for l in open(f"{DATA}/long_set.jsonl"))  # long_0000
ref_texts = json.load(open(f"{DATA}/ref_texts.json"))
ref_wav = f"{DATA}/{item['ref_clip']}"; ref_text = ref_texts[item["speaker_id"]]
seed = seed_for(item["item_id"])
print(f"item={item['item_id']} words={len(item['text'].split())} seed={seed}", flush=True)

m = GistKVModel(arm="sink_window", window=512, position_mode="compact", device="cuda", max_length=7168)
rows = []
for pmode in ["compact", "absolute"]:
    for W in [512, 1024]:
        install_on_voxcpm(m.tts, window=W, mode="sink_window", position_mode=pmode)
        m.window = W
        t0 = time.time()
        wav = m.generate(text=item["text"], prompt_wav=ref_wav, prompt_text=ref_text, seed=seed, max_len=5200)
        dt = time.time() - t0
        dur = len(wav) / SR
        tag = f"{pmode}_W{W}"
        sf.write(f"{OUT}/{tag}.wav", wav, SR)
        wer = compute_wer(wav, SR, item["text"])["wer_pooled"]
        c0 = m.tts.base_lm.layers[0].self_attn._region_cache
        rec = {"tag": tag, "pmode": pmode, "W": W, "dur_s": round(dur, 1), "gen_s": round(dt, 1),
               "occ_patches": m.occupied_patches(), "n_evicted": c0.n_evicted, "wer": round(wer, 4),
               "capped": dur >= 5200 * 0.08 - 1}
        rows.append(rec)
        print(f"  {tag}: dur={rec['dur_s']}s occ={rec['occ_patches']} evict={rec['n_evicted']} "
              f"WER={rec['wer']} capped={rec['capped']}", flush=True)

json.dump({"item": item["item_id"], "full_ref_dur_s": 289.0, "rows": rows},
          open(f"{OUT}/posmode.json", "w"), indent=2)
print("\nfull baseline dur ~289s. If absolute stops well below the 416s cap with low WER, the fix holds.")
print(f"WROTE {OUT}/posmode.json")
