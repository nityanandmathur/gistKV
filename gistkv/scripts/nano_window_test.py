"""Correctness test for GistKV sink+window KV eviction in nanovllm: generate a long
(eviction-triggering) utterance with GISTKV_WINDOW set, transcribe it, and report
WER + duration. Coherent low-WER audio => the compacted paged attention is correct.
Compare to full (GISTKV_WINDOW unset)."""
import asyncio, time, os, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import numpy as np, soundfile as sf
from nanovllm_voxcpm import VoxCPM

DATA = "/root/gistKV/gistkv/data"
_SET = os.environ.get("GISTKV_SET", "long_set")
item = next(json.loads(l) for l in open(f"{DATA}/{_SET}.jsonl"))
_rep = int(os.environ.get("GISTKV_REPEAT", "1"))
TEXT = " ".join([item["text"]] * _rep)
W = os.environ.get("GISTKV_WINDOW", "0")
_MML = int(os.environ.get("MAX_MODEL_LEN", "8192"))
_MG = int(os.environ.get("MAX_GEN", "5000"))


async def main():
    server = VoxCPM.from_pretrained(
        model="openbmb/VoxCPM-0.5B", max_num_batched_tokens=max(8192, _MML), max_num_seqs=8,
        max_model_len=_MML, gpu_memory_utilization=0.35, enforce_eager=False, devices=[0])
    await server.wait_for_ready()
    sr = int((await server.get_model_info())["sample_rate"])
    tag = f"W{W}_r{_rep}" if W != "0" else f"full_r{_rep}"
    buf = []; t0 = time.time()
    async for d in server.generate(target_text=TEXT, cfg_value=2, max_generate_length=_MG):
        buf.append(d)
    wav = np.concatenate(buf); dt = time.time() - t0; dur = len(wav) / sr
    path = f"/root/gistKV/results/serving/nanowin_{tag}.wav"
    sf.write(path, wav, sr)
    print(f"[{tag}] dur={dur:.1f}s wall={dt:.1f}s RTF={dt/dur:.3f} patches~{int(dur*12.5)}", flush=True)
    await server.stop()
    # coherence via WER
    from gistkv.src.eval.wer import compute_wer
    wer = compute_wer(wav, sr, TEXT)["wer_pooled"]
    print(f"[{tag}] WER={wer:.3f}  (coherent if low; garbage if ~1+)", flush=True)


if __name__ == "__main__":
    import sys; sys.path.insert(0, "/root/gistKV")
    asyncio.run(main())
