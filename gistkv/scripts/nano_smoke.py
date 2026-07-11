"""nanovllm-voxcpm baseline smoke: load VoxCPM-0.5B (v1), generate one English
utterance, report RTF. Confirms the paged flash-attn + continuous-batching stack
runs on the B200."""
import asyncio, time, os
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
import numpy as np, soundfile as sf
from nanovllm_voxcpm import VoxCPM

TEXT = ("The quick brown fox jumps over the lazy dog and keeps running through the countryside "
        "past the river and over the hills under a bright and quiet morning sky.")


async def main():
    server = VoxCPM.from_pretrained(
        model="openbmb/VoxCPM-0.5B",
        max_num_batched_tokens=8192, max_num_seqs=32, max_model_len=4096,
        gpu_memory_utilization=0.5, enforce_eager=False, devices=[0],
    )
    await server.wait_for_ready()
    info = await server.get_model_info()
    sr = int(info["sample_rate"])
    print("model ready, sample_rate", sr, flush=True)
    buf = []
    t0 = time.time()
    async for data in server.generate(target_text=TEXT, cfg_value=2):
        buf.append(data)
    wav = np.concatenate(buf, axis=0)
    dt = time.time() - t0
    dur = len(wav) / sr
    print(f"nanovllm v1 single-stream: dur={dur:.1f}s wall={dt:.2f}s RTF={dt/dur:.3f}", flush=True)
    os.makedirs("/root/gistKV/results/serving", exist_ok=True)
    sf.write("/root/gistKV/results/serving/nano_test.wav", wav, sr)
    await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
