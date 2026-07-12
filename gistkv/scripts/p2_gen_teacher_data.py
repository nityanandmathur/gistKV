"""P2 rung1 data-gen: the full-attention teacher generates audio for each training
text (self-distillation — no ground-truth audio needed). Saves wav + a manifest
shard {"text","audio"} that VoxCPM's own packer will VAE-encode into audio_feats.
inference_timesteps fixed at 10 (project directive). Shardable across GPUs.

Usage: python p2_gen_teacher_data.py --shard K --nshards N   (CUDA_VISIBLE_DEVICES=g)
"""
import os, sys, json, argparse
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import numpy as np, soundfile as sf

DATA = "/root/gistKV/gistkv/data/p2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--texts", default="train_texts")
    ap.add_argument("--max_len", type=int, default=4096)
    args = ap.parse_args()

    from voxcpm import VoxCPM
    vox = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device="cuda")
    sr = vox.tts_model.audio_vae.sample_rate
    _dt = next(vox.tts_model.base_lm.parameters()).dtype
    vox.tts_model.base_lm.setup_cache(1, 4300, "cuda", _dt); vox.tts_model.residual_lm.setup_cache(1, 4300, "cuda", _dt)

    os.makedirs(f"{DATA}/wavs", exist_ok=True)
    texts = [json.loads(l) for l in open(f"{DATA}/{args.texts}.jsonl")]
    mine = [t for i, t in enumerate(texts) if i % args.nshards == args.shard]
    out = open(f"{DATA}/manifest_shard{args.shard}.jsonl", "w")
    ok = 0
    for j, item in enumerate(mine):
        wpath = f"{DATA}/wavs/{item['id']}.wav"
        try:
            if not os.path.exists(wpath):
                wav = vox.generate(text=item["text"], cfg_value=2.0, inference_timesteps=10,
                                   normalize=True, retry_badcase=True, max_len=args.max_len, seed=1234 + j)
                wav = np.asarray(wav, dtype=np.float32)
                if wav.size < sr:            # <1s => generation failed; skip
                    print(f"[shard{args.shard}] SKIP short {item['id']}", flush=True); continue
                sf.write(wpath, wav, sr)
            out.write(json.dumps({"text": item["text"], "audio": wpath}) + "\n"); out.flush()
            ok += 1
            if j % 10 == 0:
                print(f"[shard{args.shard}] {j+1}/{len(mine)} ok={ok}", flush=True)
        except Exception as e:
            print(f"[shard{args.shard}] ERR {item['id']}: {e}", flush=True)
    out.close()
    print(f"[shard{args.shard}] DONE ok={ok}/{len(mine)}", flush=True)


if __name__ == "__main__":
    main()
