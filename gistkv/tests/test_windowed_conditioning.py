"""Unit test for the parallel sink+window training path (gistkv/src/train/windowed_mask.py).

Correctness anchor (same idea as the P1 decode test): with a window >= sequence
length, the sink+window mask reduces to plain causal, so the student's dit_hidden
must equal the teacher's (full causal) up to SDPA numerics. And a SMALL window must
actually change late-position conditioning (proves the mask restricts, not a no-op).

Run: python gistkv/tests/test_windowed_conditioning.py
"""
import os, sys
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
sys.path.insert(0, "/root/gistKV")
import torch
from voxcpm import VoxCPM
from gistkv.src.train.windowed_mask import (
    install_windowed_attn, set_window_mask, clear_window_mask,
    build_sink_window_mask, conditioning_forward,
)


def main():
    dev = "cuda"
    vox = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B", load_denoiser=False, optimize=False, device=dev)
    m = vox.tts_model
    m.eval()
    install_windowed_attn(m.base_lm, m.residual_lm)

    B, n_text, n_audio = 1, 12, 60          # 60 audio patches; window 10000 >> 72 total
    P = m.patch_size
    D = m.config.feat_dim
    T = n_text + n_audio
    g = torch.Generator(device=dev).manual_seed(0)
    text_tokens = torch.randint(1, 100, (B, T), device=dev)
    audio_feats = torch.randn(B, T, P, D, generator=g, device=dev)
    text_mask = torch.zeros(B, T, device=dev); text_mask[:, :n_text] = 1
    audio_mask = torch.zeros(B, T, device=dev); audio_mask[:, n_text:] = 1

    with torch.no_grad():
        clear_window_mask(m.base_lm, m.residual_lm)
        dit_full = conditioning_forward(m, text_tokens, text_mask, audio_feats, audio_mask).float()

        big = build_sink_window_mask(text_mask, window=10000)
        set_window_mask(big, m.base_lm, m.residual_lm)
        dit_bigW = conditioning_forward(m, text_tokens, text_mask, audio_feats, audio_mask).float()

        small = build_sink_window_mask(text_mask, window=8)   # 8-patch window: restricts late positions
        set_window_mask(small, m.base_lm, m.residual_lm)
        dit_smallW = conditioning_forward(m, text_tokens, text_mask, audio_feats, audio_mask).float()
        clear_window_mask(m.base_lm, m.residual_lm)

    err_big = (dit_full - dit_bigW).abs().max().item()
    # only the late audio positions (beyond sink+window) should diverge for small W
    diff_small = (dit_full - dit_smallW).abs().max().item()
    print(f"[test] dit_hidden shape={tuple(dit_full.shape)}")
    print(f"[test] max|full - windowed(W>=L)| = {err_big:.2e}   (want ~0: windowed with huge W == causal)")
    print(f"[test] max|full - windowed(W=8)|  = {diff_small:.2e}   (want >>0: small window restricts context)")

    ok1 = err_big < 1e-3
    ok2 = diff_small > 1e-2
    print(f"[test] {'PASS' if ok1 and ok2 else 'FAIL'}  (W>=L equals full: {ok1}; small W differs: {ok2})")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
