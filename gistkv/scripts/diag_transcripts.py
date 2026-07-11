"""Coherence diagnostic: transcribe the long-form generations and show where the
runaway breaks down — head + tail of each transcript vs the reference text, plus
WER on the first 289s (full's duration) to see if early audio is coherent."""
import os, sys, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import soundfile as sf, numpy as np
sys.path.insert(0, "/root/gistKV")
from gistkv.src.eval.wer import _load, _transcribe, _to_16k_mono, _NORM, compute_wer
import gistkv.src.eval.wer as wermod

DATA = "/root/gistKV/gistkv/data"
ref = next(json.loads(l) for l in open(f"{DATA}/long_set.jsonl"))["text"]
_load()
norm = wermod._NORM

WAVS = {
    "full (289-336s)": "/root/gistKV/results/p1_pilot/full/samples/long_0000.wav",
    "compact_W512": "/root/gistKV/results/p1_posmode/compact_W512.wav",
    "absolute_W512": "/root/gistKV/results/p1_posmode/absolute_W512.wav",
}
print("REFERENCE (head):", norm(ref)[:220], "\n")
for tag, path in WAVS.items():
    if not os.path.exists(path):
        print(f"[{tag}] missing"); continue
    wav, sr = sf.read(path); wav = _to_16k_mono(wav, sr); dur = len(wav) / 16000
    # transcribe in 30s chunks
    step = 30 * 16000
    hyp = " ".join(_transcribe(wav[s:s + step]) for s in range(0, len(wav), step))
    hn = norm(hyp)
    wer_first289 = compute_wer(wav[: int(289 * 16000)], 16000, ref)["wer_pooled"]
    print(f"=== {tag}  dur={dur:.0f}s  WER(first289s vs full text)={wer_first289:.3f} ===")
    print("  HEAD:", hn[:220])
    print("  TAIL:", hn[-220:], "\n")
