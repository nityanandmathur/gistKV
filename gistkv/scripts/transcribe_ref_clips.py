"""Transcribe the 20 reference clips with the pinned Whisper (for VoxCPM v1 voice
cloning prompt_text). Writes gistkv/data/ref_texts.json = {speaker_id: transcript}."""
import os, sys, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import soundfile as sf
sys.path.insert(0, "/root/gistKV")
from gistkv.src.eval.wer import _load, _transcribe, _to_16k_mono

DATA = "/root/gistKV/gistkv/data"
_load()
manifest = json.load(open(f"{DATA}/manifest.json"))
ref_texts = {}
for spk, info in manifest["reference_clips"].items():
    wav, sr = sf.read(f"{DATA}/{info['file']}")
    txt = _transcribe(_to_16k_mono(wav, sr)).strip()
    ref_texts[spk] = txt
    print(f"spk {spk} ({info['gender']}, {info['dur_s']}s): {txt[:80]}", flush=True)
json.dump(ref_texts, open(f"{DATA}/ref_texts.json", "w"), indent=2)
print(f"\nWROTE {DATA}/ref_texts.json ({len(ref_texts)} speakers)")
