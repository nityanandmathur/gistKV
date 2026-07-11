"""P1 end-to-end smoke: baseline vs sink+window on one short item, voice-cloned.
Validates GistKVModel generation + eviction + the metric harness in one shot.
Exercises W=512 (no eviction on a ~16s clip) and W=128 (forced eviction)."""
import os, sys, json, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import numpy as np, soundfile as sf, torch
sys.path.insert(0, "/root/gistKV")
from gistkv.src.serve.generate import GistKVModel
from gistkv.src.model.hybrid_attn import install_on_voxcpm
from gistkv.src.eval.data import seed_for
from gistkv.src.eval.wer import compute_wer
from gistkv.src.eval.spksim import compute_spksim

DATA = "/root/gistKV/gistkv/data"
OUT = "/root/gistKV/results/p1_smoke"; os.makedirs(OUT, exist_ok=True)
SR = 16000

item = json.loads(open(f"{DATA}/short_set.jsonl").readline())
ref_texts = json.load(open(f"{DATA}/ref_texts.json"))
ref_wav = f"{DATA}/{item['ref_clip']}"
ref_text = ref_texts[item["speaker_id"]]
seed = seed_for(item["item_id"])
print(f"item={item['item_id']} spk={item['speaker_id']} seed={seed}\n text: {item['text'][:90]}...\n ref_text: {ref_text[:70]}...\n", flush=True)


def gen_and_save(m, tag):
    t0 = time.time()
    wav = m.generate(text=item["text"], prompt_wav=ref_wav, prompt_text=ref_text, seed=seed, max_len=1024)
    dt = time.time() - t0
    dur = len(wav) / SR
    path = f"{OUT}/{tag}.wav"; sf.write(path, wav, SR)
    return {"tag": tag, "dur_s": round(dur, 2), "gen_s": round(dt, 2), "rtf": round(dt / max(dur, 1e-6), 3),
            "occ_patches": m.occupied_patches(), "occ_kv_MB": round(m.occupied_kv_bytes() / 1e6, 2), "wav": path}


rows = []
m_full = GistKVModel(arm="full", device="cuda", max_length=2048)
rows.append(gen_and_save(m_full, "full"))
del m_full; torch.cuda.empty_cache()

m_hyb = GistKVModel(arm="sink_window", window=512, device="cuda")
for W in [512, 128]:
    install_on_voxcpm(m_hyb.tts, window=W, mode="sink_window")
    m_hyb.window = W
    rows.append(gen_and_save(m_hyb, f"sink_window_W{W}"))

# metrics
print("\n=== quality (vs reference clip / input text) ===", flush=True)
print(f"{'arm':<18}{'dur':>6}{'rtf':>7}{'occP':>7}{'occMB':>8}{'WER':>8}{'spk_avg':>9}", flush=True)
for r in rows:
    wav, _ = sf.read(r["wav"])
    wer = compute_wer(wav, SR, item["text"])["wer_pooled"]
    spk = compute_spksim(wav, sf.read(ref_wav)[0], SR)["spksim_avg"]
    r["wer"] = round(wer, 4); r["spksim_avg"] = round(spk, 4)
    print(f"{r['tag']:<18}{r['dur_s']:>6}{r['rtf']:>7}{r['occ_patches']:>7}{r['occ_kv_MB']:>8}{r['wer']:>8}{r['spksim_avg']:>9}", flush=True)

json.dump(rows, open(f"{OUT}/p1_smoke.json", "w"), indent=2)
print(f"\nWROTE {OUT}/p1_smoke.json")
