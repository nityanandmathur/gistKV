"""P4 (contextual) — the short-utterance MEMORY moat: quantify the O(n) cost of a growing
conversation context, which the gist-append replaces with O(1).

A voice agent emits SHORT utterances but conditions on the whole conversation so far. v2's
merge_prompt_cache CONCATENATES every prior turn's text+audio into the prompt, and each turn
re-prefills that growing prompt: per-turn prefill compute AND per-stream context memory grow O(n)
with the call. This measures that growth (the baseline problem). The gist-append (next) folds the
history into a fixed state -> constant per-turn latency + memory.

Usage: CUDA_VISIBLE_DEVICES=1 python gistkv/scripts/p4_v2_multiturn.py --turns 16
"""
import os, sys, time, argparse, json
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
sys.path.insert(0, "/root/gistKV/vendor/VoxCPM/src")
import numpy as np, torch
from voxcpm import VoxCPM

# a short voice-agent reply per turn (~2-4 s each)
TURNS = [
    "Sure, I can help with that.",
    "Your appointment is confirmed for Tuesday at three.",
    "Would you prefer email or a text reminder?",
    "Got it, I've sent the confirmation to your inbox.",
    "Is there anything else I can do for you today?",
    "No problem, let me look that up for you.",
    "The total comes to forty two dollars and fifty cents.",
    "I've applied the discount to your order.",
]
REF = "reference_clips/spk_121_female.wav"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=220)
    args = ap.parse_args()
    device = "cuda"

    vox = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device=device)
    tts = vox.tts_model
    dtype = next(tts.base_lm.parameters()).dtype
    bpp = 0
    for lm in (tts.base_lm, tts.residual_lm):
        a = lm.layers[0].self_attn
        bpp += 2 * len(lm.layers) * a.num_key_value_heads * a.head_dim * (torch.finfo(dtype).bits // 8)

    ref_path = REF if os.path.exists(REF) else None
    cache = tts.build_prompt_cache(reference_wav_path=ref_path) if ref_path else None
    print(f"[multiturn] reference={'yes' if ref_path else 'zero-shot'} · bytes/patch={bpp}", flush=True)
    print(f"[multiturn] simulating a {args.turns}-turn voice-agent call (full-context, O(n) re-prefill):", flush=True)

    rows = []
    for t in range(args.turns):
        txt = TURNS[t % len(TURNS)]
        torch.cuda.synchronize(); t0 = time.time()
        audio, ntoks, nfeat = tts.generate_with_prompt_cache(txt, prompt_cache=cache, max_len=args.max_len,
                                                             inference_timesteps=10, cfg_value=2.0, seed=t)
        torch.cuda.synchronize(); wall = time.time() - t0
        cache = tts.merge_prompt_cache(cache, txt, nfeat)
        ctx_patches = int(cache.get("audio_feat").shape[0]) if cache.get("audio_feat") is not None else 0
        ctx_mb = ctx_patches * bpp / 1e6
        utt_s = (np.asarray(audio, np.float32).reshape(-1).shape[0]) / tts.sample_rate
        rows.append({"turn": t + 1, "wall_s": round(wall, 2), "utt_s": round(utt_s, 1),
                     "ctx_patches": ctx_patches, "ctx_kv_mb": round(ctx_mb, 1)})
        print(f"  turn {t+1:>2}: gen {wall:5.2f}s (utt {utt_s:.1f}s) · accumulated context "
              f"{ctx_patches:>4} patches = {ctx_mb:5.1f} MB KV/stream", flush=True)

    os.makedirs("/root/gistKV/results/serving", exist_ok=True)
    json.dump({"bytes_per_patch": bpp, "rows": rows},
              open("/root/gistKV/results/serving/v2_multiturn_full.json", "w"), indent=2)
    first, last = rows[0], rows[-1]
    print(f"\n[multiturn] FULL-CONTEXT growth over {args.turns} turns:", flush=True)
    print(f"  per-turn latency: {first['wall_s']:.2f}s -> {last['wall_s']:.2f}s "
          f"({last['wall_s']/max(first['wall_s'],1e-3):.1f}x)", flush=True)
    print(f"  per-stream context KV: {first['ctx_kv_mb']:.1f} -> {last['ctx_kv_mb']:.1f} MB "
          f"({last['ctx_kv_mb']/max(first['ctx_kv_mb'],1e-3):.1f}x) — this is the O(n) the gist-append removes", flush=True)


if __name__ == "__main__":
    main()
