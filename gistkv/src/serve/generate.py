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
        lora_path=None,    # P2: load a trained windowed-adaptation LoRA on the backbones
        lora_r=16,
        lora_alpha=32,
        gist_ckpt=None,    # P2 rung2: {"lora":..., "gate":[...]} — enables the gist arm
    ):
        lora_config = None
        if lora_path is not None or gist_ckpt is not None:
            from voxcpm.model.voxcpm import LoRAConfig
            lora_config = LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False,
                                     target_modules_lm=["q_proj", "k_proj", "v_proj", "o_proj"],
                                     r=lora_r, alpha=lora_alpha, dropout=0.0)
        self.vox = VoxCPM.from_pretrained(hf_id, load_denoiser=False, optimize=optimize,
                                          device=device, lora_config=lora_config)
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

        if lora_path is not None:
            sd = torch.load(lora_path, map_location=device)
            sd = {k: v.to(self._dtype) for k, v in sd.items()}
            missing, unexpected = self.tts.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected LoRA keys: {unexpected[:3]}"
            assert any("lora_" in k for k in sd), "no lora_ keys in checkpoint"
            self.tts.set_lora_enabled(True)

        if gist_ckpt is not None:
            from ..model.hybrid_attn import attach_gist_on_voxcpm
            ck = torch.load(gist_ckpt, map_location=device)
            sd = ck["model"] if "model" in ck else ck["lora"]   # full-ft or LoRA checkpoint
            sd = {k: v.to(self._dtype) for k, v in sd.items()}
            self.tts.load_state_dict(sd, strict=False)
            if "lora" in ck:
                self.tts.set_lora_enabled(True)
            attach_gist_on_voxcpm(self.tts, ck["gate"], window, gamma=1.0)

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

    def bytes_per_patch(self) -> int:
        """Per-patch KV bytes across both backbones, computed from the model (v1: 15360,
        VoxCPM2: 36864). k+v * num_layers * num_kv_heads * head_dim * dtype_size, summed."""
        dsz = torch.finfo(self._dtype).bits // 8
        total = 0
        for lm in (self.tts.base_lm, self.tts.residual_lm):
            a = lm.layers[0].self_attn
            total += 2 * len(lm.layers) * a.num_key_value_heads * a.head_dim * dsz
        return total

    def occupied_kv_bytes(self) -> int:
        """Logically-occupied KV bytes across both backbones (the honest memory number)."""
        if self.arm == "full":
            return int(self.tts.base_lm.kv_cache.current_length) * self.bytes_per_patch()
        return cache_occupancy_bytes(self.tts)

    @property
    def sample_rate(self) -> int:
        return self.tts.sample_rate
