"""GistKVModel — one inference object for every arm.

arm="full"         : stock VoxCPM (unbounded StaticKVCache) — the baseline.
arm="sink_window"  : P1 three-region cache, window W (training-free).
arm="gist"         : P2 (sink+window+gist); requires gist_state attached.

All arms share generation defaults from configs/p0_baseline.yaml so nothing but
the cache differs (global engineering rule #1). Voice cloning uses VoxCPM v1's
prompt path (prompt_wav + prompt_text).
"""
import numpy as np
import torch
from voxcpm import VoxCPM

from ..model.hybrid_attn import install_on_voxcpm, reset_on_voxcpm, cache_occupancy_bytes

BYTES_PER_PATCH = 15360  # both backbones, bf16 (results/p0_audit.md)


class GistKVModel:
    def __init__(
        self,
        hf_id="openbmb/VoxCPM-0.5B",
        device="cuda",
        arm="full",
        window=512,
        window_residual=None,
        position_mode="compact",
        optimize=False,
        max_length=6144,   # preallocated stock cache size for long (5-min) baseline
    ):
        self.vox = VoxCPM.from_pretrained(hf_id, load_denoiser=False, optimize=optimize, device=device)
        self.tts = self.vox.tts_model
        self.device = device
        self.arm = arm
        self.window = window
        self.position_mode = position_mode
        self._dtype = next(self.tts.base_lm.parameters()).dtype

        if arm == "full":
            # bump preallocated caches so a full 5-min baseline fits (prompt + gen).
            if max_length is not None:
                self.tts.base_lm.setup_cache(1, max_length, device, self._dtype)
                self.tts.residual_lm.setup_cache(1, max_length, device, self._dtype)
        elif arm in ("sink_window", "gist"):
            install_on_voxcpm(self.tts, window=window, mode=arm, position_mode=position_mode,
                             window_residual=window_residual)
        else:
            raise ValueError(f"unknown arm {arm}")

    # -- generation ----------------------------------------------------------
    def _reset(self, seed=None):
        if self.arm in ("sink_window", "gist"):
            reset_on_voxcpm(self.tts)
        if seed is not None:
            torch.manual_seed(int(seed) % (2**31 - 1))

    def generate(self, text, prompt_wav=None, prompt_text=None, cfg_value=2.0,
                 inference_timesteps=10, min_len=2, max_len=4096, seed=None):
        self._reset(seed)
        return self.vox.generate(
            text=text, prompt_wav_path=prompt_wav, prompt_text=prompt_text,
            cfg_value=cfg_value, inference_timesteps=inference_timesteps,
            min_len=min_len, max_len=max_len, retry_badcase=False,
        )

    def generate_streaming(self, text, prompt_wav=None, prompt_text=None, cfg_value=2.0,
                           inference_timesteps=10, min_len=2, max_len=4096, seed=None):
        self._reset(seed)
        return self.vox.generate_streaming(
            text=text, prompt_wav_path=prompt_wav, prompt_text=prompt_text,
            cfg_value=cfg_value, inference_timesteps=inference_timesteps,
            min_len=min_len, max_len=max_len,
        )

    # -- introspection -------------------------------------------------------
    def occupied_patches(self) -> int:
        if self.arm == "full":
            return int(self.tts.base_lm.kv_cache.current_length)
        return int(self.tts.base_lm.layers[0].self_attn._region_cache.occupied)

    def occupied_kv_bytes(self) -> int:
        """Logically-occupied KV bytes across both backbones (the honest memory number)."""
        if self.arm == "full":
            return int(self.tts.base_lm.kv_cache.current_length) * BYTES_PER_PATCH
        return cache_occupancy_bytes(self.tts)

    @property
    def sample_rate(self) -> int:
        return self.tts.sample_rate
