"""P4 real-server correctness: does the nanovllm bounded-KV (block eviction) path produce VALID
speech on VoxCPM2? Generate the long benchmark through the real paged-KV server at full vs
GISTKV_WINDOW=W, compute WER. This is a DIFFERENT code path from the serve/ region-cache WER
frontier — it validates the ported engine.py eviction before trusting the concurrency numbers.

Usage: GISTKV_WINDOW=512 CUDA_VISIBLE_DEVICES=4 python gistkv/scripts/p4_v2_nano_wer.py --reps 3
"""
import os, sys, json, argparse
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np
from nanovllm_voxcpm import VoxCPM
from gistkv.src.eval.wer import compute_wer

TEXT = next(json.loads(l) for l in open("/root/gistKV/gistkv/data/long_set.jsonl"))["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gpu_mem", type=float, default=0.5)
    ap.add_argument("--max_gen", type=int, default=4096)
    args = ap.parse_args()
    win = os.environ.get("GISTKV_WINDOW", "0")
    arm = f"nanoW{win}" if win != "0" else "nanofull"

    server = VoxCPM.from_pretrained("openbmb/VoxCPM2", max_num_batched_tokens=16384, max_num_seqs=8,
                                    max_model_len=6144, gpu_memory_utilization=args.gpu_mem,
                                    enforce_eager=False, devices=[0])
    sr = int(server.get_model_info()["sample_rate"])
    print(f"[nanower] v2 arm={arm} (GISTKV_WINDOW={win}) sr={sr}", flush=True)
    wers = []
    for r in range(args.reps):
        buf = []
        for d in server.generate(target_text=TEXT, cfg_value=2.0, max_generate_length=args.max_gen):
            buf.append(d)
        wav = np.concatenate(buf, axis=0).astype(np.float32).reshape(-1)
        dur = len(wav) / sr
        finite = bool(np.isfinite(wav).all())
        wer = compute_wer(wav, sr, TEXT)["wer_pooled"] if finite and dur > 1 else 9.99
        wers.append(wer)
        print(f"[nanower] {arm} rep{r} dur={dur:.0f}s finite={finite} WER={wer:.3f}", flush=True)
    w = np.array(wers)
    print(f"[nanower] {arm} SUMMARY n={len(w)} WER mean={w.mean():.3f} med={np.median(w):.3f} "
          f"vals={[round(x,3) for x in wers]}", flush=True)
    os.makedirs("/root/gistKV/results/serving", exist_ok=True)
    json.dump({"arm": arm, "window": win, "wers": wers}, open(f"/root/gistKV/results/serving/nanower_{arm}.json", "w"))


if __name__ == "__main__":
    main()
